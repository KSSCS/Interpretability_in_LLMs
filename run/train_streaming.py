import argparse
import os
import queue
import sys
import threading
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import torch

from manifolds.config import (
    activation_dir,
    load_config,
    peak_memory,
    read_json,
    resolve_path,
    set_seed,
    store_dtype,
    study_layer,
)
from manifolds.model import ResidualRecorder, load_model
from manifolds.text import END_OF_STREAM, put_until_stopped, text_stream
from manifolds.trainer import (
    TrainingRun,
    amp_context,
    apply_size_overrides,
    parse_spec,
    run_name,
)

SPEC_DEFAULTS = dict(mode=None, b=2, sizes="1,2,3", select=None, antilock=0, seed=0, name=None)


def token_tag(tokens, name_tag=""):
    if tokens >= 1e6:
        base = f"t{int(round(tokens / 1e6))}m"
    else:
        base = f"t{int(round(tokens / 1e3))}k"
    return base + (f"_{name_tag}" if name_tag else "")


def save_snapshot(run, run_tag, snap_tag, step, tokens):
    name = run.name.replace(f"_{run_tag}_", f"_{snap_tag}_")
    directory = run.dir.parent / name
    directory.mkdir(parents=True, exist_ok=True)
    extra = {"tokens": tokens, "snapshot_of": run.name}
    run.checkpoint(step, extra_meta=extra, directory=directory, name=name)


def produce_batches(tok, cfg, out_queue, stop, ctx_len, batch_size, docs_per_call=256):
    bos, eos = tok.bos_token_id, tok.eos_token_id
    buf, batch, docs = [], [], []

    def put(item):
        return put_until_stopped(out_queue, item, stop)

    try:
        for text in text_stream(cfg, "train"):
            if stop.is_set():
                return
            docs.append(text)
            if len(docs) < docs_per_call:
                continue
            for ids in tok(docs, add_special_tokens=False)["input_ids"]:
                buf.extend(ids + [eos])
                while len(buf) >= ctx_len - 1:
                    batch.append([bos] + buf[: ctx_len - 1])
                    buf = buf[ctx_len - 1 :]
                    if len(batch) == batch_size:
                        ids_tensor = torch.tensor(batch, dtype=torch.long)
                        if torch.cuda.is_available():
                            ids_tensor = ids_tensor.pin_memory()
                        if not put(ids_tensor):
                            return
                        batch = []
            docs = []
    except Exception as e:
        put(e)
    finally:
        put(END_OF_STREAM)


class StreamingActivations:
    def __init__(self, model, tok, cfg, layer, d, scale, buffer_tokens, device, seed, gen_batch):
        self.recorder = ResidualRecorder(model, [layer], stop_after=True)
        self.layer, self.d, self.scale, self.device = layer, d, scale, device
        self.outlier_ratio = cfg["cache"]["outlier_ratio"]
        self.buf = torch.empty(buffer_tokens, d, dtype=store_dtype(cfg, gpu=True), device=device)
        self.n, self.ptr, self.generated = 0, 0, 0
        self.wait_s, self.forward_s = 0.0, 0.0
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.queue, self.stop = queue.Queue(maxsize=16), threading.Event()
        self.thread = threading.Thread(
            target=produce_batches,
            args=(tok, cfg, self.queue, self.stop, cfg["cache"]["ctx_len"], gen_batch),
            daemon=True,
        )
        self.thread.start()

    @torch.no_grad()
    def generate(self):
        start = time.time()
        ids = self.queue.get()
        self.wait_s += time.time() - start
        if isinstance(ids, Exception):
            raise RuntimeError(f"text stream failed: {ids}") from ids
        if ids is END_OF_STREAM:
            raise RuntimeError("text stream ended")
        start = time.time()
        h = self.recorder.run(ids.to(self.device, non_blocking=True))[self.layer]
        h = h[:, 1:].reshape(-1, self.d)
        norms = h.float().norm(dim=-1)
        h = h[norms < self.outlier_ratio * norms.median()].to(self.buf.dtype)
        k, capacity = h.shape[0], self.buf.shape[0]
        first = min(k, capacity - self.ptr)
        self.buf[self.ptr : self.ptr + first] = h[:first]
        if k > first:
            self.buf[: k - first] = h[first:]
        self.ptr = (self.ptr + k) % capacity
        self.n = min(capacity, self.n + k)
        self.generated += k
        self.forward_s += time.time() - start

    def fill(self):
        while self.n < self.buf.shape[0]:
            self.generate()

    def sample(self, batch_size):
        idx = torch.randint(0, self.n, (batch_size,), device=self.device, generator=self.gen)
        return self.buf[idx].float() * self.scale

    def close(self):
        self.stop.set()
        self.recorder.remove()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--spec", action="append", required=True)
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--tokens", type=float, default=3e8)
    parser.add_argument("--total_dims", type=int, default=None)
    parser.add_argument("--active_dims", type=int, default=None)
    parser.add_argument("--buffer_tokens", type=float, default=4e6)
    parser.add_argument("--gen_batch", type=int, default=64)
    parser.add_argument("--reuse", type=float, default=1.0)
    parser.add_argument("--ckpt_every", type=int, default=5000)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--snapshot_tokens", type=float, nargs="*", default=[])
    parser.add_argument("--name_tag", default="")
    return parser.parse_args()


def train(args, runs, store, total, batch_size, amp_ctx, device, run_tag):
    snapshots = sorted(t for t in args.snapshot_tokens if t < args.tokens)
    generated_at_start, t0 = store.generated, time.time()
    for step in range(total):
        target = generated_at_start + (step + 1) * batch_size / args.reuse
        while store.generated < target:
            store.generate()
        x = store.sample(batch_size)
        messages = [run.step(x, step, amp_ctx, t0) for run in runs]
        if messages[0] is not None:
            elapsed = time.time() - t0
            eta = (total - step - 1) * elapsed / (step + 1)
            fresh = (store.generated - generated_at_start) / max(elapsed, 1e-6)
            print(
                f"step {step:6d}/{total} | {elapsed / (step + 1):.3f} s/step | ETA {eta / 3600:.1f} h"
                f" | gen {fresh / 1e3:.1f}k tok/s (waiting on text {store.wait_s:.0f}s,"
                f" gemma {store.forward_s:.0f}s) | {peak_memory(device)} | {round(elapsed)}s"
            )
            for message in messages:
                print("   " + message)
        seen = (step + 1) * batch_size
        while snapshots and seen >= snapshots[0]:
            snap_tag = token_tag(snapshots[0], args.name_tag)
            for run in runs:
                save_snapshot(run, run_tag, snap_tag, step + 1, seen)
            print(f"[stream] snapshot at {seen / 1e6:.0f}M tokens -> *_{snap_tag}_*")
            snapshots.pop(0)
        if step and step % args.ckpt_every == 0:
            for run in runs:
                run.checkpoint(step)
            print(f"[stream] checkpoint at step {step}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg, device = cfg["train"], cfg["device"]
    apply_size_overrides(train_cfg, args.total_dims, args.active_dims)
    layer = study_layer(args, cfg)
    meta_path = activation_dir(cfg, layer) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} missing: cache this layer first (its scale is reused)"
        )
    meta = read_json(meta_path)
    d, scale = meta["d"], meta["scale"]
    set_seed(args.data_seed)

    model, tok = load_model(cfg)
    batch_size = train_cfg["batch_size"]
    total = int(args.tokens) // batch_size
    run_tag = token_tag(args.tokens, args.name_tag)
    specs = []
    for text in args.spec:
        spec = parse_spec(text, SPEC_DEFAULTS)
        if not spec.get("name"):
            base = run_name(layer, spec, train_cfg.get("_width_tag"))
            spec["name"] = base.replace(f"_s{spec['seed']}", f"_{run_tag}_s{spec['seed']}")
        specs.append(spec)

    store = StreamingActivations(
        model,
        tok,
        cfg,
        layer,
        d,
        scale,
        int(args.buffer_tokens),
        device,
        args.data_seed,
        args.gen_batch,
    )
    t0 = time.time()
    store.fill()
    print(
        f"[stream] buffer filled: {store.n:,} tokens in {time.time() - t0:.0f}s "
        f"({store.buf.numel() * 2 / 2**30:.1f} GB) | {peak_memory(device)}"
    )
    print(
        f"training {len(specs)} featurizer(s) on streamed activations: steps={total} batch={batch_size} "
        f"tokens={args.tokens:.2g} reuse={args.reuse} amp={train_cfg.get('amp', 'none')}"
    )
    run_root = resolve_path(cfg, "runs")
    runs = [TrainingRun(s, cfg, layer, d, scale, device, total, run_root, meta) for s in specs]
    x0 = store.sample(batch_size)
    for run in runs:
        run.init_from_batch(x0)

    try:
        train(args, runs, store, total, batch_size, amp_context(train_cfg, device), device, run_tag)
    finally:
        store.close()
    for run in runs:
        run.save()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

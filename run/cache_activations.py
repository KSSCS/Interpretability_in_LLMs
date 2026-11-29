import argparse
import math
import os
import queue
import shutil
import sys
import threading

import numpy as np
import torch
from tqdm import tqdm

from manifolds.config import (
    load_config,
    peak_memory,
    resolve_path,
    save_json,
    set_seed,
    store_dtype,
)
from manifolds.model import ResidualRecorder, load_model
from manifolds.text import END_OF_STREAM, put_until_stopped, text_stream, token_chunks


def produce_batches(tok, cfg, split, out_queue, save_seqs, seqs, stop, errors=None):
    cache_cfg = cfg["cache"]
    batch = []
    try:
        for chunk in token_chunks(tok, text_stream(cfg, split), cache_cfg["ctx_len"]):
            if stop.is_set():
                return
            if len(seqs) < save_seqs:
                seqs.append(chunk)
            batch.append(chunk)
            if len(batch) == cache_cfg["batch_size"]:
                ids = torch.tensor(batch, dtype=torch.long)
                if torch.cuda.is_available():
                    ids = ids.pin_memory()
                if not put_until_stopped(out_queue, ids, stop):
                    return
                batch = []
    except Exception as e:
        if errors is not None:
            errors.append(e)
        raise
    finally:
        put_until_stopped(out_queue, END_OF_STREAM, stop)


def write_shards(write_queue, errors):
    while True:
        item = write_queue.get()
        if item is END_OF_STREAM:
            return
        path, array = item
        try:
            np.save(path, array)
        except Exception as e:
            errors.append(e)
            return


def check_space(path, n_bytes, margin=1.05):
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    need = int(n_bytes * margin)
    print(f"[disk] {path}: need ~{need / 1e9:.0f} GB, free {free / 1e9:.0f} GB")
    if free < need:
        raise SystemExit(
            f"not enough disk space in {path} (need ~{need / 1e9:.0f} GB, "
            f"free {free / 1e9:.0f} GB); move paths.data or lower cache.n_tokens"
        )


class ShardSink:
    def __init__(self, out_dir, shard_tokens, d, dtype, device):
        self.out_dir = out_dir
        self.shard_tokens = shard_tokens
        self.buf = torch.empty(shard_tokens, d, dtype=dtype, device=device)
        self.fill, self.shard, self.written = 0, 0, 0
        self.queue, self.errors = queue.Queue(maxsize=2), []
        self.writer = threading.Thread(
            target=write_shards, args=(self.queue, self.errors), daemon=True
        )
        self.writer.start()

    def check(self):
        if self.errors:
            raise RuntimeError(f"shard writer failed: {self.errors[0]}")

    def add(self, h):
        i = 0
        while i < h.shape[0]:
            take = min(self.shard_tokens - self.fill, h.shape[0] - i)
            self.buf[self.fill : self.fill + take] = h[i : i + take].to(self.buf.dtype)
            self.fill += take
            i += take
            if self.fill == self.shard_tokens:
                self.flush()

    def flush(self):
        n = self.fill
        item = (self.out_dir / f"acts_{self.shard:05d}.npy", self.buf[:n].cpu().numpy())
        while True:
            if self.errors or not self.writer.is_alive():
                reason = self.errors[0] if self.errors else "died"
                raise RuntimeError(f"shard writer failed: {reason}")
            try:
                self.queue.put(item, timeout=5)
                break
            except queue.Full:
                pass
        self.shard += 1
        self.written += n
        self.fill = 0

    def close(self):
        if self.fill:
            self.flush()

    def join(self):
        self.queue.put(END_OF_STREAM)
        self.writer.join()
        self.check()


@torch.no_grad()
def write_split(recorder, tok, cfg, layer, d, split, n_tokens, out_dir, save_seqs=0):
    cache_cfg, device = cfg["cache"], cfg["device"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("acts_*.npy"):
        f.unlink()

    batches, seqs, stop, producer_errors = queue.Queue(maxsize=8), [], threading.Event(), []
    producer = threading.Thread(
        target=produce_batches,
        args=(tok, cfg, split, batches, save_seqs, seqs, stop, producer_errors),
        daemon=True,
    )
    producer.start()
    sink = ShardSink(out_dir, int(cache_cfg["shard_tokens"]), d, store_dtype(cfg), device)

    norm_sum = torch.zeros((), device=device, dtype=torch.float64)
    dropped = torch.zeros((), device=device, dtype=torch.long)
    seen = 0
    progress = tqdm(total=n_tokens, desc=f"{split} L{layer}")
    while sink.written + sink.fill < n_tokens:
        sink.check()
        ids = batches.get()
        if ids is END_OF_STREAM:
            break
        ids = ids.to(device, non_blocking=True)
        h = recorder.run(ids)[layer][:, 1:].reshape(-1, d)
        norms = h.float().norm(dim=-1)
        keep = norms < cache_cfg["outlier_ratio"] * norms.median()
        dropped += (~keep).sum()
        seen += norms.numel()
        h = h[keep][: n_tokens - sink.written - sink.fill]
        norm_sum += norms[keep][: h.shape[0]].double().sum()
        sink.add(h)
        progress.update(h.shape[0])
    sink.close()
    stop.set()
    producer.join(timeout=30)
    sink.join()
    progress.close()
    written = sink.written
    if producer_errors and written < n_tokens:
        raise RuntimeError(
            f"{split}: text stream failed after {written} tokens: {producer_errors[0]}"
        )
    if written == 0:
        raise RuntimeError(f"{split}: no text was read (check cfg['data'])")
    if written < n_tokens:
        print(f"[warn] {split}: only {written} tokens available (asked {n_tokens})")
    print(f"  {split}: {peak_memory(device)}")
    stats = dict(
        tokens=written,
        shards=sink.shard,
        mean_norm=float(norm_sum) / max(written, 1),
        dropped_outliers=int(dropped),
        dropped_frac=int(dropped) / max(seen, 1),
    )
    return stats, seqs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--layer", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    layer = args.layer if args.layer is not None else cfg["layer"]
    model, tok = load_model(cfg)
    d = model.config.hidden_size
    recorder = ResidualRecorder(model, [layer], stop_after=True)
    root = resolve_path(cfg, "data") / f"acts_L{layer}"
    cache_cfg = cfg["cache"]
    n_train, n_eval = int(cache_cfg["n_tokens"]), int(cache_cfg["eval_tokens"])
    check_space(root, (n_train + n_eval) * d * store_dtype(cfg).itemsize)

    train, _ = write_split(recorder, tok, cfg, layer, d, "train", n_train, root / "train")
    held_out, seqs = write_split(
        recorder,
        tok,
        cfg,
        layer,
        d,
        "eval",
        n_eval,
        root / "eval",
        save_seqs=cache_cfg["eval_seqs"],
    )
    eval_ids = torch.tensor(seqs[: cache_cfg["eval_seqs"]], dtype=torch.long)
    torch.save(eval_ids, root / "eval_tokens.pt")

    meta = dict(
        layer=layer,
        d=d,
        ctx_len=cache_cfg["ctx_len"],
        train=train,
        eval=held_out,
        outlier_ratio=cache_cfg["outlier_ratio"],
        mean_norm=train["mean_norm"],
        scale=math.sqrt(d) / train["mean_norm"],
    )
    save_json(meta, root / "meta.json")
    print(meta)
    print(f"done: {root}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

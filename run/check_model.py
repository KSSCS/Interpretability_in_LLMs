import argparse
import time

import torch

from manifolds.config import load_config
from manifolds.model import ResidualRecorder, encode_with_spans, load_model, n_layers
from manifolds.tasks import TASKS, answer_token_ids


def report_gpu(device):
    props = torch.cuda.get_device_properties(device)
    print(
        f"[1] GPU {props.name} | {props.total_memory / 2**30:.0f} GB | "
        f"bf16 {torch.cuda.is_bf16_supported()} | TF32 {torch.backends.cuda.matmul.allow_tf32}"
        f" | torch CUDA {torch.version.cuda}"
    )
    for dtype, name in [(torch.bfloat16, "bf16"), (torch.float32, "tf32")]:
        a = torch.randn(8192, 8192, device=device, dtype=dtype)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()
        elapsed = time.time() - start
        print(f"    matmul {name}: {20 * 2 * 8192**3 / elapsed / 1e12:.0f} TFLOP/s")
    del a
    torch.cuda.empty_cache()


def batching_error(model, tok, device, layer):
    texts = [
        "Let's meet on Monday.",
        "The shop is closed every Friday afternoon, as usual.",
        "My favorite month is May.",
    ]
    words = ["Monday", "Friday", "May"]
    starts = [t.index(w) for t, w in zip(texts, words)]
    ends = [s + len(w) for s, w in zip(starts, words)]
    recorder = ResidualRecorder(model, [layer], stop_after=True)
    enc, idx = encode_with_spans(tok, texts, starts, ends, device)
    batched = recorder.run(enc["input_ids"], enc["attention_mask"])[layer]
    batched = batched[torch.arange(3, device=device), idx].float()
    err = 0.0
    for i in range(3):
        one, one_idx = encode_with_spans(
            tok, texts[i : i + 1], starts[i : i + 1], ends[i : i + 1], device
        )
        h = recorder.run(one["input_ids"], one["attention_mask"])[layer][0, one_idx[0]].float()
        err = max(err, float((h - batched[i]).norm() / h.norm()))
    recorder.remove()
    return err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    import transformers

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    print(
        f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"cuda {torch.cuda.is_available()} {gpu_name}"
    )
    print(f"model_path = {cfg['model_path']}")
    device = cfg["device"]
    if device.startswith("cuda"):
        report_gpu(device)

    model, tok = load_model(cfg)
    depth, d = n_layers(model), model.config.hidden_size
    print(
        f"[2] layers={depth} d={d} dtype={next(model.parameters()).dtype} "
        f"device={next(model.parameters()).device}"
    )

    enc = tok("If today is Monday, then tomorrow is", return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    top = logits.softmax(-1).topk(5)
    print(
        "[3] top-5 next tokens:",
        [(tok.decode([i]), round(float(v), 3)) for v, i in zip(top.values, top.indices)],
    )

    layer = depth // 2
    err = batching_error(model, tok, device, layer)
    verdict = "OK" if err < 2e-2 else "CHECK PADDING / ATTENTION"
    print(f"[4] batched vs single relative error at L{layer}: {err:.2e} ({verdict})")

    for concept in TASKS:
        try:
            ids = answer_token_ids(tok, concept)
            print(f"[5] {concept}: answer tokens unique ({len(ids)})")
        except ValueError as e:
            print(f"[5] {concept}: PROBLEM: {e}")
    if device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"[6] GPU memory after model load: {peak:.1f} GB")
    print("\nmodel check done")


if __name__ == "__main__":
    main()

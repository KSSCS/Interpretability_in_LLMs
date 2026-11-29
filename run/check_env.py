import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from manifolds.config import ROOT

REQUIRED = [
    ("torch", "torch", "2.2", "everything (must be a CUDA build)"),
    ("transformers", "transformers", "4.42", "loading Gemma"),
    ("tokenizers", "tokenizers", "0.19", "fast tokenizer offsets"),
    ("safetensors", "safetensors", "0.4", "model weights"),
    ("numpy", "numpy", "1.24", "activation shards"),
    ("yaml", "pyyaml", "5.4", "configs"),
    ("tqdm", "tqdm", "4.0", "progress bars"),
    ("matplotlib", "matplotlib", "3.5", "plots"),
]
OPTIONAL = [
    ("datasets", "datasets", "2.14", "streaming FineWeb-Edu"),
    ("huggingface_hub", "huggingface-hub", "0.20", "Gemma Scope SAEs"),
]
MODEL_FILES = ["config.json", "tokenizer.json", "model.safetensors.index.json"]


def version_tuple(version):
    out = []
    for part in version.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def check_packages(packages, label):
    missing, old = [], []
    print(f"\n== {label} packages")
    for module, pip_name, min_version, purpose in packages:
        try:
            version = getattr(importlib.import_module(module), "__version__", "?")
            ok = version == "?" or version_tuple(version) >= version_tuple(min_version)
            status = "OK " if ok else "OLD"
            print(f"  {status}  {pip_name:13s} {version:14s} (need >= {min_version}; {purpose})")
            if not ok:
                old.append(f"{pip_name}>={min_version}")
        except Exception as e:
            print(f"  MISSING {pip_name:10s} ({purpose})  [{type(e).__name__}: {str(e)[:80]}]")
            missing.append(f"{pip_name}>={min_version}")
    return missing, old


def check_gpu(problems):
    print("\n== GPU")
    try:
        import torch

        print(
            f"  torch CUDA build: {torch.version.cuda}   cuda available: {torch.cuda.is_available()}"
        )
        if torch.version.cuda is None:
            problems.append("torch is a CPU-only build -> needs a CUDA build of torch")
        elif not torch.cuda.is_available():
            problems.append(
                "torch has CUDA but cannot see the GPU (driver / CUDA_VISIBLE_DEVICES?)"
            )
        else:
            props = torch.cuda.get_device_properties(0)
            print(
                f"  device 0: {props.name}, {props.total_memory / 2**30:.0f} GB, "
                f"capability {props.major}.{props.minor}, bf16 {torch.cuda.is_bf16_supported()}"
            )
            a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            print(f"  bf16 matmul on GPU: OK ({float((a @ a).float().abs().mean()):.2f})")
            w = torch.nn.Parameter(torch.randn(10, device="cuda"))
            w.sum().backward()
            torch.optim.Adam([w], fused=True).step()
            print("  fused Adam: OK")
    except Exception as e:
        problems.append(f"GPU test failed: {type(e).__name__}: {e}")
        print(f"  FAILED: {e}")


def check_model(config_path, problems):
    print("\n== Model")
    try:
        import yaml

        cfg = yaml.safe_load((ROOT / config_path).read_text())
        model_path = Path(os.path.expanduser(os.environ.get("MODEL_PATH", cfg["model_path"])))
        files = sorted(f.name for f in model_path.glob("*")) if model_path.exists() else []
        print(f"  model_path {model_path}: {'found' if files else 'NOT FOUND'}")
        if not files:
            problems.append(f"model not found at {model_path}")
            return
        for name in MODEL_FILES:
            print(f"    {'OK ' if name in files else 'MISSING'} {name}")
        from transformers import AutoConfig, AutoTokenizer

        config = AutoConfig.from_pretrained(model_path)
        print(
            f"  config: {config.model_type}, layers={config.num_hidden_layers}, "
            f"d={config.hidden_size}"
        )
        tok = AutoTokenizer.from_pretrained(model_path)
        enc = tok("Monday", return_offsets_mapping=True)
        print(f"  tokenizer: fast={tok.is_fast}, offsets OK={'offset_mapping' in enc}")
        if not tok.is_fast:
            problems.append("tokenizer is not a fast tokenizer (offset mapping needed)")
    except Exception as e:
        problems.append(f"model check failed: {type(e).__name__}: {e}")
        print(f"  FAILED: {e}")


def check_network():
    print("\n== Network (FineWeb-Edu streaming)")
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        first = next(iter(ds))
        print(f"  FineWeb-Edu streaming: OK ({len(first['text'])} chars in first doc)")
    except Exception as e:
        print(f"  FineWeb-Edu streaming FAILED: {type(e).__name__}: {str(e)[:200]}")
        print("  -> either fix proxy / HF access, or use data.type: local with your own text")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--no-network", action="store_true")
    args = parser.parse_args()

    http = os.environ.get("http_proxy") or os.environ.get("HTTP_PROXY") or "-"
    https = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "-"
    print(f"python {sys.version.split()[0]}  at {sys.executable}")
    print(f"conda env: {os.environ.get('CONDA_DEFAULT_ENV', '(none active)')}")
    print(f"proxy: http_proxy={http} https_proxy={https}")
    if shutil.which("nvidia-smi"):
        query = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
        result = subprocess.run(query, capture_output=True, text=True)
        print(f"nvidia-smi: {result.stdout.strip()}")

    req_missing, req_old = check_packages(REQUIRED, "Required")
    opt_missing, opt_old = check_packages(OPTIONAL, "Optional")
    problems = []
    check_gpu(problems)
    check_model(args.config, problems)
    if not args.no_network and not any("datasets" in m for m in opt_missing):
        check_network()

    print("\n================ SUMMARY (nothing was installed)")
    if req_missing or req_old:
        print("  Required, missing/too old:", " ".join(req_missing + req_old))
    if opt_missing or opt_old:
        print("  Optional, missing/too old:", " ".join(opt_missing + opt_old))
    for problem in problems:
        print("  PROBLEM:", problem)
    if not (req_missing or req_old or problems):
        print("  Environment is ready.")


if __name__ == "__main__":
    main()

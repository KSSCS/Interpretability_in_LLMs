import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def enable_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["model_path"] = os.path.expanduser(os.environ.get("MODEL_PATH", cfg["model_path"]))
    if os.environ.get("DEVICE"):
        cfg["device"] = os.environ["DEVICE"]
    if cfg["device"].startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "config wants CUDA but torch.cuda.is_available() is False "
                "(use a CUDA build of torch, or DEVICE=cpu for the smoke test)"
            )
        enable_tf32()
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_path(cfg, key):
    path = Path(cfg["paths"][key])
    path = path if path.is_absolute() else ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_jsonable(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(type(value))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=to_jsonable)


def peak_memory(device):
    if str(device).startswith("cuda"):
        return f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB peak"
    return "cpu"


def store_dtype(cfg, gpu=False):
    kind = cfg.get("cache", {}).get("store_dtype", "float16")
    if kind == "float32":
        return torch.bfloat16 if gpu else torch.float32
    return torch.float16


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def study_layer(args, cfg):
    return args.layer if args.layer is not None else cfg["layer"]


def activation_dir(cfg, layer):
    return resolve_path(cfg, "data") / f"acts_L{layer}"

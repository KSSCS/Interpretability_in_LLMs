import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="configs/pilot.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--store_dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--cache_tokens", type=float, default=None)
    parser.add_argument("--eval_tokens", type=float, default=None)
    parser.add_argument("--shard_tokens", type=float, default=None)
    parser.add_argument("--total_dims", type=int, default=None)
    parser.add_argument("--active_dims", type=int, default=None)
    parser.add_argument("--text_dir", default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.base).read_text())
    cfg["model_path"] = args.model
    cfg["layer"] = args.layer
    for key, value in list(cfg.get("paths", {}).items()):
        path = Path(str(value))
        cfg["paths"][key] = str(path.with_name(path.name + args.suffix))
    cache = cfg.setdefault("cache", {})
    cache["store_dtype"] = args.store_dtype
    if args.cache_tokens:
        cache["n_tokens"] = int(args.cache_tokens)
    if args.eval_tokens:
        cache["eval_tokens"] = int(args.eval_tokens)
    if args.shard_tokens:
        cache["shard_tokens"] = int(args.shard_tokens)
    if args.total_dims:
        cfg["train"]["total_dims"] = args.total_dims
    if args.active_dims:
        cfg["train"]["active_dims"] = args.active_dims
    if args.text_dir:
        cfg["data"]["type"] = "local"
        cfg["data"]["path"] = args.text_dir
    Path(args.out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(
        f"wrote {args.out}: model {args.model}, layer {args.layer}, paths {cfg.get('paths')}, "
        f"store {args.store_dtype}, text {cfg['data']['type']}:"
        f"{cfg['data'].get('path') if cfg['data']['type'] == 'local' else cfg['data']['name']}"
    )


if __name__ == "__main__":
    main()

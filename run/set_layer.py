import argparse
import re
from pathlib import Path

from manifolds.config import load_config, read_json, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--layer", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    layer = args.layer
    if layer is None:
        summary = resolve_path(cfg, "results") / "groundtruth.json"
        layer = read_json(summary)["best_layer"]
    path = Path(args.config)
    text, n = re.subn(r"(?m)^layer:\s*\d+", f"layer: {layer}", path.read_text())
    assert n == 1, "could not find a top-level `layer:` line"
    path.write_text(text)
    print(f"set layer: {layer} in {path}")


if __name__ == "__main__":
    main()

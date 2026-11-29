import argparse
import random

from manifolds.concepts import CONCEPTS, build_rows, write_benchmark
from manifolds.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = random.Random(cfg["seed"])
    bench_cfg = cfg["benchmark"]
    concepts = bench_cfg.get("concepts") or list(CONCEPTS)
    rows = build_rows(bench_cfg, concepts, rng)
    write_benchmark(rows, resolve_path(cfg, "data") / "benchmark.jsonl", concepts)


if __name__ == "__main__":
    main()

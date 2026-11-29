import argparse

import torch

from manifolds.block_sae import make_featurizer
from manifolds.config import ROOT, write_csv
from manifolds.toy import ToyWorld, assess, train_toy

SETUPS = [
    ("raw", 0),
    ("sqrt", 0),
    ("calib_z", 0),
    ("calib_chi", 0),
    ("calib_chi", 200),
    ("raw", 200),
]
N_LINE, N_CIRC = 24, 12


def run_setup(args, sizes, select, antilock, total, active):
    results = []
    for seed in range(args.seeds):
        world = ToyWorld(
            d=64,
            n_line=N_LINE,
            n_circ=N_CIRC,
            k_active=3,
            line_freq_ratio=args.line_freq_ratio,
            seed=seed,
            device=args.device,
        )
        torch.manual_seed(seed)
        model = make_featurizer(
            world.d, "mixed", total, active, sizes=sizes, select=select, dead_steps=300
        ).to(args.device)
        model.calib_warmup = 300
        fvu, moves = train_toy(model, world, args.steps, antilock_every=antilock)
        results.append(dict(fvu=fvu, moves=moves, **assess(model, world)))
    return {k: sum(r[k] for r in results) / len(results) for k in results[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--line_freq_ratio", type=float, default=3.0)
    parser.add_argument("--sizes", default="1,2")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]

    total, active = 2 * (N_LINE + 2 * N_CIRC), 8
    header = (
        f"{'select':>10} {'antilock':>8} | {'FVU':>6} | {'circ R2':>7} | {'line R2':>7} | "
        f"{'line>1D':>7} | {'circ=1D':>7} | {'merge':>5} | moves"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for select, antilock in SETUPS:
        mean = run_setup(args, sizes, select, antilock, total, active)
        rows.append(dict(select=select, antilock=antilock, **mean))
        print(
            f"{select:>10} {antilock:>8} | {mean['fvu']:6.3f} | {mean['circle_r2']:7.3f} | "
            f"{mean['line_r2']:7.3f} | {mean['line_in_big']:7.2f} | {mean['circle_in_1d']:7.2f} |"
            f" {mean['line_merge']:5.2f} | {mean['moves']:.0f}"
        )

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    write_csv(out / "toy_sizebias.csv", rows)


if __name__ == "__main__":
    main()

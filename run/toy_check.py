import argparse

import torch

from manifolds.block_sae import make_featurizer
from manifolds.toy import ToyWorld, assess, train_toy

SETUPS = [("topk_sae", 1), ("vanilla", 2), ("grassmann", 2), ("grouplasso", 2)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    world = ToyWorld(d=64, n_line=0, n_circ=24, k_active=3, seed=0, device=args.device)
    total, active = 96, 8
    print(f"{'mode':>10} {'b':>2} | {'FVU':>6} | {'circle R2':>9}")
    for mode, b in SETUPS:
        torch.manual_seed(0)
        model = make_featurizer(world.d, mode, total, active, b=b, dead_steps=300)
        model = model.to(args.device)
        fvu, _ = train_toy(model, world, args.steps)
        scores = assess(model, world)
        print(f"{mode:>10} {b:>2} | {fvu:6.3f} | {scores['circle_r2']:9.3f}")


if __name__ == "__main__":
    main()

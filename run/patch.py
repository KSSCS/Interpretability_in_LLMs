import argparse

import torch

from manifolds.block_ops import block_codes, concept_block_setup
from manifolds.block_sae import load_featurizer
from manifolds.concepts import concept_ids, load_bench
from manifolds.config import (
    activation_dir,
    load_config,
    peak_memory,
    resolve_path,
    set_seed,
    study_layer,
    write_csv,
)
from manifolds.geometry import centroid_subspace, concept_centroids
from manifolds.model import load_model
from manifolds.patch_ops import PairPatcher, activation_cov_eig, train_das
from manifolds.tasks import TASKS, answer_token_ids, build_prompts
from manifolds.torch_fit import knn_mean

PROJECTIONS = ("none", "support", "dict")


class DormantSubspace:
    def __init__(self, act_dir, device, frac):
        evals, evecs = activation_cov_eig(act_dir, device)
        n_low = int(frac * evals.numel())
        self.basis = evecs[:, :n_low].t().to(device)
        share = float(evals[:n_low].sum() / evals.sum())
        print(f"dormant subspace: bottom {n_low} dirs hold {share:.4f} of activation variance")

    def remove(self, h_new, h_ref):
        delta = h_new - h_ref
        return h_ref + delta - (delta @ self.basis.t()) @ self.basis

    def energy(self, h_new, h_ref):
        delta = h_new - h_ref
        dormant = (delta @ self.basis.t()).pow(2).sum(-1)
        return float((dormant / delta.pow(2).sum(-1).clamp_min(1e-12)).mean())


def block_patch(feat, block, cloud, base_h, source_h, device, snap_codes):
    size = int(feat.sizes[block])
    base_z, _ = block_codes(feat, base_h, block, device)
    source_z, _ = block_codes(feat, source_h, block, device)
    target = knn_mean(cloud, source_z.float()) if snap_codes else source_z
    dz = torch.zeros(base_h.shape[0], feat.bmax, device=device)
    dz[:, :size] = target - base_z
    return base_h + feat.block_delta(block, dz)


def along(direction, base_h, source_h):
    return base_h + ((source_h - base_h) @ direction)[:, None] * direction[None]


def learn_das(model, tok, train, layer, answer_ids, device, das_steps, seed, **basis):
    return train_das(
        model,
        tok,
        train.prompts,
        train.pairs,
        train.base_h,
        train.source_h,
        layer,
        answer_ids,
        device,
        steps=das_steps,
        seed=seed,
        **basis,
    )


def projected(projection, h_new, base_h, feat, dormant):
    if projection == "support":
        return dormant.remove(h_new, base_h)
    if projection == "dict":
        return feat.dict_project(h_new, base_h)
    return h_new


def run_concept(model, tok, feat, rows, acts, dormant, concept, layer, act_dir, args, device):
    ids = concept_ids(rows, concept, "train")
    X = acts[ids].float()
    y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
    V = int(y.max()) + 1
    C = concept_centroids(X, y, V)
    U = centroid_subspace(C, V - 1)
    answer_ids = answer_token_ids(tok, concept)

    block, info, size, _, cloud = concept_block_setup(feat, X, y, act_dir, device)
    block_span = feat.unit_bases()[block, :size].to(device)
    outside, _ = torch.linalg.qr(torch.cat([U, block_span]).t())
    outside = outside.t()
    print(
        f"[{concept}] block {block} (size {size}, capture {info['capture']:.3f}), U dim {U.shape[0]}"
    )

    train = PairPatcher(model, tok, build_prompts(concept, "train"), layer, answer_ids, device)
    test = PairPatcher(model, tok, build_prompts(concept, "test"), layer, answer_ids, device)
    das_in = learn_das(
        model, tok, train, layer, answer_ids, device, args.das_steps, args.seed, basis_in=U
    )
    das_out = learn_das(
        model, tok, train, layer, answer_ids, device, args.das_steps, args.seed, basis_out=outside
    )

    base_h, source_h = test.base_h, test.source_h
    gen = torch.Generator().manual_seed(args.seed)
    R, _ = torch.linalg.qr(torch.randn(C.shape[1], U.shape[0], generator=gen).to(device))
    R = R.t()
    patches = {
        "full": source_h.clone(),
        "subspace": base_h + (source_h - base_h) @ U.t() @ U,
        "random_subspace": base_h + (source_h - base_h) @ R.t() @ R,
        "block": block_patch(feat, block, cloud, base_h, source_h, device, False),
        "block_snap": block_patch(feat, block, cloud, base_h, source_h, device, True),
        "das_in": along(das_in, base_h, source_h),
        "das_out": along(das_out, base_h, source_h),
    }

    clean, _ = test.score(base_h)
    full, full_flip = test.score(source_h)
    denom = (full - clean).mean()
    print(
        f"  clean LD {clean.mean():.3f} | full-patch LD {full.mean():.3f} "
        f"| full flip rate {full_flip.mean():.2f}"
    )
    results = []
    for name, h_new in patches.items():
        for projection in PROJECTIONS:
            h_patch = projected(projection, h_new, base_h, feat, dormant)
            diff, flip = test.score(h_patch)
            effect = (diff - clean) / denom
            row = dict(
                concept=concept,
                operator=name,
                projection=projection,
                effect=float(effect.mean()),
                effect_se=float(effect.std() / len(effect) ** 0.5),
                flip_rate=float(flip.mean()),
                offmanifold_energy=dormant.energy(h_patch, base_h),
                n_pairs=len(test.pairs),
            )
            results.append(row)
            print(
                f"  {name:16s} {projection:8s} effect {row['effect']:+.3f} ± {row['effect_se']:.3f} "
                f"| flip {row['flip_rate']:.2f} | dormant-energy {row['offmanifold_energy']:.3f}"
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--run", required=True)
    parser.add_argument("--concepts", nargs="*", default=list(TASKS))
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--dormant_frac", type=float, default=0.5)
    parser.add_argument("--das_steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = cfg["device"]
    layer = study_layer(args, cfg)
    act_dir = activation_dir(cfg, layer)
    bench = load_bench(cfg, device)
    rows, acts = bench["rows"], bench["acts"][:, layer]
    model, tok = load_model(cfg)
    feat = load_featurizer(resolve_path(cfg, "runs") / args.run, device)
    out_dir = resolve_path(cfg, "results") / f"patch_{args.run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dormant = DormantSubspace(act_dir, device, args.dormant_frac)

    summary = []
    for concept in args.concepts:
        summary += run_concept(
            model, tok, feat, rows, acts, dormant, concept, layer, act_dir, args, device
        )
    print(f"[{peak_memory(device)}]")
    write_csv(out_dir / "summary.csv", summary)


if __name__ == "__main__":
    main()

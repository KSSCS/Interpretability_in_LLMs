import argparse

import torch

from manifolds.concepts import concept_ids, load_bench
from manifolds.config import load_config, resolve_path, write_csv
from manifolds.geometry import centroid_subspace, concept_centroids
from manifolds.model import load_model, n_layers
from manifolds.patch_ops import PairPatcher, patched_logits
from manifolds.tasks import TASKS, answer_token_ids, build_prompts

DEFAULT_LAYERS = [2, 4, 6, 8, 10, 12, 13, 14, 16, 18, 19, 21, 23]


@torch.no_grad()
def base_accuracy(model, tok, prompts, layer, h, answer_ids, device, batch=256):
    hits = []
    for i in range(0, len(prompts), batch):
        logits = patched_logits(model, tok, prompts[i : i + batch], layer, h[i : i + batch], device)
        pred = logits[:, answer_ids.to(device)].argmax(-1).cpu()
        gold = torch.tensor([q["answer_idx"] for q in prompts[i : i + batch]])
        hits.append((pred == gold).float())
    return float(torch.cat(hits).mean())


def concept_setup(tok, rows, concept, split, device):
    answer_ids = answer_token_ids(tok, concept)
    prompts = build_prompts(concept, split)
    ids = concept_ids(rows, concept, "train")
    y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
    return answer_ids, prompts, ids, y, int(y.max()) + 1


def dims_sweep(cfg, model, tok, rows, acts, layers, split, device):
    out = []
    for concept in TASKS:
        answer_ids, prompts, ids, y, V = concept_setup(tok, rows, concept, split, device)
        for layer in layers:
            X = acts[ids, layer].float()
            C = concept_centroids(X, y, V)
            patcher = PairPatcher(model, tok, prompts, layer, answer_ids, device)
            clean, _ = patcher.score(patcher.base_h)
            full, _ = patcher.score(patcher.source_h)
            cells = []
            for k in range(1, V):
                diff, flip = patcher.through(centroid_subspace(C, k))
                effect = float((diff - clean).mean() / (full - clean).mean())
                out.append(
                    dict(concept=concept, layer=layer, k=k, flip=float(flip.mean()), effect=effect)
                )
                cells.append(f"k={k}: {float(flip.mean()):.2f}/{effect:.2f}")
            print(f"{concept:8s} L{layer:<3} flip/effect  " + "  ".join(cells))
    write_csv(resolve_path(cfg, "results") / "dims_sweep.csv", out)


def layer_check(cfg, model, tok, rows, acts, layers, split, device):
    out = []
    header = (
        f"{'concept':8s} {'L':>3} | {'base_acc':>8} | {'full_flip':>9} | {'subV_flip':>9} | "
        f"{'sub2_flip':>9} | {'sub2_effect':>11}"
    )
    print(header)
    print("-" * len(header))
    for concept in TASKS:
        answer_ids, prompts, ids, y, V = concept_setup(tok, rows, concept, split, device)
        for layer in layers:
            X = acts[ids, layer].float()
            C = concept_centroids(X, y, V)
            U_all, U_plane = centroid_subspace(C, V - 1), centroid_subspace(C, 2)
            patcher = PairPatcher(model, tok, prompts, layer, answer_ids, device)
            acc = base_accuracy(model, tok, prompts, layer, patcher.h, answer_ids, device)
            clean, _ = patcher.score(patcher.base_h)
            full, full_flip = patcher.score(patcher.source_h)
            _, all_flip = patcher.through(U_all)
            plane, plane_flip = patcher.through(U_plane)
            plane_effect = float((plane - clean).mean() / (full - clean).mean())
            row = dict(
                concept=concept,
                layer=layer,
                base_acc=acc,
                full_flip=float(full_flip.mean()),
                subV_flip=float(all_flip.mean()),
                sub2_flip=float(plane_flip.mean()),
                sub2_effect=plane_effect,
            )
            out.append(row)
            print(
                f"{concept:8s} {layer:>3} | {acc:8.2f} | {row['full_flip']:9.2f} | "
                f"{row['subV_flip']:9.2f} | {row['sub2_flip']:9.2f} | {plane_effect:11.2f}"
            )
        print()
    write_csv(resolve_path(cfg, "results") / "layer_causal_check.csv", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--dims_sweep", type=int, nargs="*", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = cfg["device"]
    bench = load_bench(cfg, device)
    rows, acts = bench["rows"], bench["acts"]
    model, tok = load_model(cfg)
    if args.dims_sweep:
        dims_sweep(cfg, model, tok, rows, acts, args.dims_sweep, args.split, device)
        return
    depth = n_layers(model)
    layers = args.layers or sorted({layer for layer in DEFAULT_LAYERS if layer < depth})
    layer_check(cfg, model, tok, rows, acts, layers, args.split, device)


if __name__ == "__main__":
    main()

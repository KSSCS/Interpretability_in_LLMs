import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from manifolds.config import load_config, resolve_path, save_json, set_seed, store_dtype
from manifolds.geometry import circular_score, linear_score, participation_ratio, top_var_frac
from manifolds.model import load_model
from manifolds.scoring import all_layer_states
from manifolds.torch_fit import logistic_acc, ridge_r2


def extract(cfg, rows):
    model, tok = load_model(cfg)
    acts = all_layer_states(
        model,
        tok,
        rows,
        cfg["device"],
        batch=cfg["benchmark"]["batch_size"],
        dtype=store_dtype(cfg, gpu=True),
        progress=True,
    )
    del model
    torch.cuda.empty_cache()
    return acts


def concept_metrics(X, y, numeric, is_train, geometry):
    V = int(y.max()) + 1
    C = torch.stack([X[y == v].mean(0) for v in range(V)])
    values = torch.stack([numeric[y == v][0] for v in range(V)])
    result = {
        "top2_var": top_var_frac(C, 2),
        "top3_var": top_var_frac(C, 3),
        "centroid_pr": participation_ratio(C),
    }
    if geometry == "circle":
        result["geom_score"], result["pcs"] = circular_score(C)
    elif geometry == "line":
        result["geom_score"], _ = linear_score(C, values)
        result["pcs"] = (0, 1)
    else:
        result["geom_score"], result["pcs"] = None, (0, 1)
    test = ~is_train
    if geometry == "line":
        result["probe"] = ridge_r2(
            X[is_train], numeric[is_train], X[test], numeric[test], alpha=10.0
        )
    else:
        result["probe"] = logistic_acc(X[is_train], y[is_train], X[test], y[test], C=0.1)
    return result


@torch.no_grad()
def layer_metrics(acts, rows):
    device = acts.device
    concepts = list(dict.fromkeys(r["concept"] for r in rows))
    groups = {
        c: torch.tensor([i for i, r in enumerate(rows) if r["concept"] == c], device=device)
        for c in concepts
    }
    labels = {}
    for c, ids in groups.items():
        picked = [rows[i] for i in ids.tolist()]
        labels[c] = (
            torch.tensor([r["value_idx"] for r in picked], device=device),
            torch.tensor([r["numeric"] for r in picked], device=device),
            torch.tensor([r["split"] == "train" for r in picked], device=device),
        )
    out = {c: [] for c in concepts}
    for layer in tqdm(range(acts.shape[1]), desc="layer metrics (GPU)"):
        X = acts[:, layer].float()
        for c, ids in groups.items():
            geometry = rows[int(ids[0])]["geometry"]
            out[c].append(concept_metrics(X[ids], *labels[c], geometry))
    return out, groups


def plot_scores(metrics, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for concept, per_layer in metrics.items():
        if per_layer[0]["geom_score"] is not None:
            ax.plot([m["geom_score"] for m in per_layer], marker="o", ms=3, label=concept)
    ax.set_xlabel("layer")
    ax.set_ylabel("geometry score")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_layer(acts, rows, groups, metrics, layer, path):
    concepts = list(groups)
    ncol = (len(concepts) + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(4 * ncol, 8), squeeze=False)
    for ax in axes.flat[len(concepts) :]:
        ax.axis("off")
    for ax, concept in zip(axes.flat, concepts):
        ids = groups[concept].cpu().numpy()
        X = acts[groups[concept], layer].float().cpu().numpy()
        y = np.array([rows[i]["value_idx"] for i in ids])
        V = y.max() + 1
        C = np.stack([X[y == v].mean(0) for v in range(V)])
        mu = C.mean(0)
        _, _, Vt = np.linalg.svd(C - mu, full_matrices=False)
        pair = [min(k, Vt.shape[0] - 1) for k in metrics[concept][layer]["pcs"]]
        points = (X - mu) @ Vt[pair].T
        geometry = rows[int(ids[0])]["geometry"]
        cmap = "twilight" if geometry == "circle" else "viridis"
        ax.scatter(points[:, 0], points[:, 1], c=y, cmap=cmap, s=5)
        if geometry == "circle":
            ring = (C - mu) @ Vt[pair].T
            ax.plot(np.r_[ring[:, 0], ring[:1, 0]], np.r_[ring[:, 1], ring[:1, 1]], "k-", lw=0.6)
            for v in range(V):
                ax.annotate(rows[ids[np.argmax(y == v)]]["value"][:3], ring[v], fontsize=8)
        ax.set_title(f"{concept} (L{layer}, PCs {pair})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def print_table(metrics, scored, layer_score, best):
    print(f"\n{'layer':>5} | " + " | ".join(f"{c[:7]:>7}" for c in scored) + " |   mean")
    for layer, score in enumerate(layer_score):
        cells = " | ".join(f"{metrics[c][layer]['geom_score']:7.3f}" for c in scored)
        marker = "  <- best" if layer == best else ""
        print(f"{layer:>5} | {cells} | {score:6.3f}{marker}")
    probes = {c: round(metrics[c][best]["probe"], 3) for c in metrics}
    print("\nprobe (held-out acc / R^2) at best layer:", probes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--plot_layer", type=int, nargs="*", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    data, results = resolve_path(cfg, "data"), resolve_path(cfg, "results")
    with open(data / "benchmark.jsonl") as f:
        rows = [json.loads(line) for line in f]

    if args.reuse:
        saved = torch.load(data / "benchmark_acts.pt", weights_only=False)
        acts = saved["acts"].to(cfg["device"])
    else:
        acts = extract(cfg, rows)
        torch.save({"acts": acts.cpu(), "rows": rows}, data / "benchmark_acts.pt")

    metrics, groups = layer_metrics(acts, rows)
    scored = [c for c in metrics if metrics[c][0]["geom_score"] is not None]
    depth = acts.shape[1]
    layer_score = [
        float(np.mean([metrics[c][layer]["geom_score"] for c in scored])) for layer in range(depth)
    ]
    lo, hi = (2, depth - 2) if depth > 6 else (0, depth)
    best = lo + int(np.argmax(layer_score[lo:hi]))
    print_table(metrics, scored, layer_score, best)

    save_json(
        {"metrics": metrics, "layer_score": layer_score, "best_layer": best},
        results / "groundtruth.json",
    )
    plot_scores(metrics, results / "groundtruth_scores.png")
    for layer in sorted({best, *(args.plot_layer or [])}):
        plot_layer(acts, rows, groups, metrics, layer, results / f"groundtruth_L{layer}.png")
        print(f"plot: {results / f'groundtruth_L{layer}.png'}")
    print(f"\nbest layer = {best}")


if __name__ == "__main__":
    main()

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from manifolds.block_ops import concept_block_setup
from manifolds.block_sae import load_featurizer
from manifolds.concepts import concept_ids, load_bench
from manifolds.config import (
    activation_dir,
    load_config,
    peak_memory,
    resolve_path,
    save_json,
    set_seed,
    study_layer,
    write_csv,
)
from manifolds.geometry import concept_centroids
from manifolds.model import load_model
from manifolds.patch_ops import concept_states
from manifolds.steer_ops import answer_probs, path_metrics, periodic_spline, value_atoms
from manifolds.torch_fit import geodesic
from manifolds.tasks import TASKS, answer_token_ids, build_prompts


def plot_heatmaps(path, results, src, V, ts):
    methods = list(results)
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.2), squeeze=False)
    for ax, method in zip(axes[0], methods):
        P = results[method]
        start = (src + 1) % V
        aligned = torch.stack([P[i].roll(-int(start[i]), dims=-1) for i in range(P.shape[0])])
        ax.imshow(
            aligned.mean(0).T.cpu().numpy(),
            aspect="auto",
            origin="lower",
            cmap="magma",
            extent=[float(ts[0]), float(ts[-1]), -0.5, V - 0.5],
            vmin=0,
            vmax=1,
        )
        ax.set_title(method, fontsize=9)
        ax.set_xlabel("t")
    axes[0][0].set_ylabel("answer offset from source+1")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


class SaeSwap:
    def __init__(self, sae_feat, X, y, V, prompt_h):
        z, fired = sae_feat.encode(sae_feat.prep(X))
        rate = torch.stack([fired[y == v].float().mean(0) for v in range(V)])
        self.units = value_atoms(rate, V)
        self.amp = torch.stack([z[y == v][:, self.units[v], 0].mean() for v in range(V)])
        self.prompt_z, _ = sae_feat.encode(sae_feat.prep(prompt_h))
        self.W = sae_feat.sae.W_dec[:, 0, :].float()
        self.sae_feat = sae_feat

    def delta(self, t, src, tgt):
        n = src.shape[0]
        unit_a, unit_b = self.units[src], self.units[tgt]
        coef_a = -t * self.prompt_z[torch.arange(n, device=src.device), unit_a, 0]
        coef_b = t * self.amp[tgt]
        return self.sae_feat.unprep(
            coef_a[:, None] * self.W[unit_a] + coef_b[:, None] * self.W[unit_b]
        )


def steer_concept(args, model, tok, feat, sae_feat, rows, acts, gen, concept, setup):
    device, layer, ts, out_dir = setup["device"], setup["layer"], setup["ts"], setup["out_dir"]
    ids = concept_ids(rows, concept, "train")
    X = acts[ids].float()
    y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
    V = int(y.max()) + 1
    shift = args.shift or (V - 1) // 2
    C = concept_centroids(X, y, V)
    answer_ids = answer_token_ids(tok, concept)
    prompts = build_prompts(concept, args.split)
    src = torch.tensor([q["value_idx"] for q in prompts], device=device)
    tgt = (src + shift) % V
    n, d = len(prompts), C.shape[1]

    block, info, size, bench_z, cloud = concept_block_setup(feat, X, y, setup["act_dir"], device)
    code_centroids = concept_centroids(bench_z, y, V)
    print(
        f"[{concept}] block {block} size {size} capture {info['capture']:.3f} "
        f"fire {info['fire_rate']:.3f} | cloud {cloud.shape[0]} pts | shift {shift}"
    )

    def block_delta(blk, dz):
        padded = torch.zeros(dz.shape[0], feat.bmax, device=device)
        padded[:, : dz.shape[1]] = dz
        return feat.block_delta(blk, padded)

    spline = periodic_spline(C, min(args.spline_dims, V - 1))
    geodesics = torch.stack(
        [
            geodesic(cloud, code_centroids[a], code_centroids[(a + shift) % V], args.n_t)
            for a in range(V)
        ]
    )
    same_size = (feat.sizes == size) & (feat.sae.fire_ema > 1e-5)
    alive = [x for x in torch.nonzero(same_size).flatten().tolist() if x != block] or [block]
    random_block = alive[torch.randint(len(alive), (1,), generator=gen).item()]
    random_dir = torch.randn(n, d, generator=gen).to(device)
    random_dir = random_dir / random_dir.norm(dim=-1, keepdim=True)
    random_code = torch.randn(n, size, generator=gen).to(device)
    random_code = random_code / random_code.norm(dim=-1, keepdim=True)

    swap = None
    if sae_feat is not None:
        prompt_h = concept_states(model, tok, prompts, layer, device)
        swap = SaeSwap(sae_feat, X, y, V, prompt_h)

    def delta(method, ti, t):
        if method == "linear":
            return t * (C[tgt] - C[src])
        if method == "spline":
            return spline(src.float() + t * shift) - spline(src.float())
        if method == "block_linear":
            return block_delta(block, t * (code_centroids[tgt] - code_centroids[src]))
        if method == "block_geodesic":
            return block_delta(block, geodesics[src, ti] - geodesics[src, 0])
        if method == "sae_swap":
            return swap.delta(t, src, tgt)
        if method == "random_dir":
            return t * (C[tgt] - C[src]).norm(dim=-1, keepdim=True) * random_dir
        if method == "random_block":
            magnitude = (code_centroids[tgt] - code_centroids[src]).norm(dim=-1, keepdim=True)
            return block_delta(random_block, t * magnitude * random_code)
        raise ValueError(method)

    methods = ["linear", "spline", "block_linear", "block_geodesic"]
    methods += ["sae_swap"] if swap is not None else []
    methods += ["random_dir", "random_block"]
    results, summary = {}, []
    for method in methods:
        P = torch.zeros(n, len(ts), V, device=device)
        for ti, t in enumerate(ts):
            step = delta(method, ti, t).float()
            P[:, ti] = answer_probs(model, tok, prompts, layer, step, answer_ids, device)
        results[method] = P
        scores = path_metrics(P, src, tgt, V, shift)
        summary.append(dict(concept=concept, method=method, block=block, block_size=size, **scores))
        print(f"  {method:15s} " + " ".join(f"{k}={v:.3f}" for k, v in scores.items()))

    plot_heatmaps(out_dir / f"{concept}_heatmaps.png", results, src, V, ts)
    save_json(
        {
            "block": block,
            "block_info": info,
            "shift": shift,
            "ts": ts,
            "mean_probs": {m: P.mean(0) for m, P in results.items()},
        },
        out_dir / f"{concept}.json",
    )
    print(f"  [{peak_memory(device)}]")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--run", required=True)
    parser.add_argument("--sae_run", default=None)
    parser.add_argument("--concepts", nargs="*", default=list(TASKS))
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--shift", type=int, default=None)
    parser.add_argument("--n_t", type=int, default=11)
    parser.add_argument("--spline_dims", type=int, default=4)
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = cfg["device"]
    layer = study_layer(args, cfg)
    bench = load_bench(cfg, device)
    rows, acts = bench["rows"], bench["acts"][:, layer]
    model, tok = load_model(cfg)
    runs = resolve_path(cfg, "runs")
    feat = load_featurizer(runs / args.run, device)
    sae_feat = load_featurizer(runs / args.sae_run, device) if args.sae_run else None
    out_dir = resolve_path(cfg, "results") / f"steer_{args.run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = dict(
        device=device,
        layer=layer,
        act_dir=activation_dir(cfg, layer),
        out_dir=out_dir,
        ts=torch.linspace(0, 1, args.n_t, device=device),
    )
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    summary = []
    for concept in args.concepts:
        summary += steer_concept(args, model, tok, feat, sae_feat, rows, acts, gen, concept, setup)
    write_csv(out_dir / "summary.csv", summary)


if __name__ == "__main__":
    main()

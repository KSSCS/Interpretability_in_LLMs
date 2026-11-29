import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from manifolds.act_buffer import load_all
from manifolds.block_sae import load_featurizer
from manifolds.concepts import load_bench
from manifolds.block_ops import selective_units, unit_capture
from manifolds.config import (
    activation_dir,
    load_config,
    peak_memory,
    read_json,
    resolve_path,
    save_json,
    study_layer,
    write_csv,
)
from manifolds.gemma_scope import GemmaScopeSAE
from manifolds.geometry import circular_score, concept_centroids, linear_score, participation_ratio
from manifolds.model import ResidualPatch, load_model


@torch.no_grad()
def recon_stats(feat, X_eval, device, batch=8192):
    sse, sum_x, sum_sq, n, l0, l0_dims = 0.0, None, 0.0, 0, 0.0, 0.0
    fire = torch.zeros(feat.G, device=device)
    sizes = feat.sizes.float().to(device)
    for i in range(0, X_eval.shape[0], batch):
        x = feat.prep(X_eval[i : i + batch])
        z, mask = feat.encode(x)
        x_hat = feat.decode(z)
        sse += (x_hat - x).pow(2).sum().item()
        sum_x = x.sum(0) if sum_x is None else sum_x + x.sum(0)
        sum_sq += x.pow(2).sum().item()
        n += x.shape[0]
        fired = mask.float()
        fire += fired.sum(0)
        l0 += fired.sum().item()
        l0_dims += (fired * sizes).sum().item()
    total_var = sum_sq - sum_x.pow(2).sum().item() / n
    general_rate = fire / n
    share_by_size = {}
    for s in feat.sizes.unique().tolist():
        idx = feat.sizes.to(device) == s
        share_by_size[f"fires_size{s}"] = float(fire[idx].sum() / max(fire.sum().item(), 1))
    stats = dict(
        fvu=sse / total_var,
        l0_units=l0 / n,
        l0_dims=l0_dims / n,
        dead_frac=float((fire == 0).float().mean()),
        **share_by_size,
    )
    return stats, general_rate


@torch.no_grad()
def mean_ce(model, tokens, batch, layer=None, fn=None):
    device = next(model.parameters()).device
    losses = []
    for i in range(0, tokens.shape[0], batch):
        ids = tokens[i : i + batch].to(device)
        if fn is None:
            logits = model(input_ids=ids, use_cache=False).logits
        else:
            with ResidualPatch(model, layer, fn):
                logits = model(input_ids=ids, use_cache=False).logits
        flat = logits[:, :-1].float().reshape(-1, logits.shape[-1])
        losses.append(F.cross_entropy(flat, ids[:, 1:].reshape(-1)).item())
    return float(np.mean(losses))


def make_splice(feat, d, outlier_ratio):
    def splice(h):
        out = h.clone()
        x = h[:, 1:].reshape(-1, d)
        norms = x.float().norm(dim=-1)
        keep = norms < outlier_ratio * norms.median()
        z, _ = feat.encode(feat.prep(x[keep]))
        recon = x.clone()
        recon[keep] = feat.unprep(feat.decode(z)).to(h.dtype)
        out[:, 1:] = recon.reshape(h.shape[0], -1, d)
        return out

    return splice


def zero_ablate(h):
    out = h.clone()
    out[:, 1:] = 0
    return out


def greedy_capture(M, total_energy, bases, capture, max_units, n_cand=128):
    candidates = capture.topk(min(n_cand, capture.numel())).indices.tolist()
    basis = M.new_zeros(0, M.shape[1])
    total, chosen = 0.0, []
    for _ in range(max_units):
        best = (None, -1.0, None)
        for unit in candidates:
            if unit in chosen:
                continue
            B = bases[unit]
            B = B[B.norm(dim=-1) > 0]
            if basis.shape[0]:
                B = B - (B @ basis.t()) @ basis
            Q, R = torch.linalg.qr(B.t())
            Q = Q[:, R.diagonal().abs() > 1e-4].t()
            gain = float((M @ Q.t()).pow(2).sum() / total_energy) if Q.shape[0] else 0.0
            if gain > best[1]:
                best = (unit, gain, Q)
        if best[0] is None:
            break
        chosen.append(best[0])
        basis = torch.cat([basis, best[2]])
        total += best[1]
        if total >= 0.9:
            return len(chosen), total, chosen
    return None, total, chosen


def classify(n_selective, active_per_example, cofire, units90):
    if units90 is not None and units90 <= 2 and active_per_example <= 2.5:
        return "capture"
    if cofire is not None and cofire < -0.02 and n_selective >= 3:
        return "shattering"
    if active_per_example > 2.5 or units90 is None or units90 > 4:
        return "dilution"
    return "mixed"


def plot_concept(path, title, geometry, y, V, z, rate, selective, units):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    n_top = max(1, min(8, int(selective.sum())))
    top = rate.masked_fill(~selective, -1).topk(n_top).indices.tolist()
    norms = z.norm(dim=-1)
    for unit in top:
        curve = [float(norms[y == v, unit].mean()) for v in range(V)]
        ax[0].plot(range(V), curve, marker="o", ms=3, label=f"unit {unit}")
    ax[0].set_xlabel("concept value index")
    ax[0].set_ylabel("mean code norm")
    ax[0].set_title("Tuning curves (top selective units)")
    ax[0].legend(fontsize=6)
    coords = z[:, units, :].reshape(z.shape[0], -1).cpu().numpy()
    coords = coords[:, np.abs(coords).sum(0) > 0]
    if coords.shape[1] >= 2:
        P = coords - coords.mean(0)
        _, _, Vt = np.linalg.svd(P, full_matrices=False)
        P = P @ Vt[:2].T
        cmap = "twilight" if geometry == "circle" else "viridis"
        points = ax[1].scatter(P[:, 0], P[:, 1], c=y.cpu().numpy(), s=6, cmap=cmap)
        plt.colorbar(points, ax=ax[1])
        ax[1].set_title(f"Codes of units {units[:3]} (PCA)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cofire_corr(mask, rate, selective, n_selective, device):
    if n_selective < 2:
        return None
    top = rate.masked_fill(~selective, -1).topk(min(10, n_selective)).indices
    R = torch.corrcoef(mask[:, top].float().T)
    off = R[~torch.eye(R.shape[0], dtype=torch.bool, device=device)]
    off = off[torch.isfinite(off)]
    return float(off.mean()) if off.numel() else None


def geometry_score(z, units, y, V, geometry, values):
    coords = z[:, units, :].reshape(z.shape[0], -1)
    coords = coords[:, coords.abs().sum(0) > 0]
    centroids = torch.stack([coords[y == v].mean(0) for v in range(V)])
    if geometry == "circle" and centroids.shape[1] >= 2:
        score, _ = circular_score(centroids, n_pcs=min(4, centroids.shape[1]))
        return score
    if geometry == "line" and centroids.shape[1] >= 1:
        score, _ = linear_score(centroids, values, n_pcs=min(3, centroids.shape[1]))
        return score
    return None


def first_units_covering(order, sizes, dims_needed=2):
    units, dims = [], 0
    for unit in order:
        units.append(unit)
        dims += int(sizes[unit])
        if dims >= dims_needed:
            break
    return units


@torch.no_grad()
def concept_eval(feat, bench, layer, general_rate, device, max_units, plot_dir):
    rows, acts = bench["rows"], bench["acts"][:, layer]
    bases = feat.unit_bases().to(device).float()
    sizes = feat.sizes.to(device)
    out = {}
    for concept in list(dict.fromkeys(r["concept"] for r in rows)):
        ids = [i for i, r in enumerate(rows) if r["concept"] == concept]
        geometry = rows[ids[0]]["geometry"]
        y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
        V = int(y.max()) + 1
        values = torch.tensor(
            [next(rows[i]["numeric"] for i in ids if rows[i]["value_idx"] == v) for v in range(V)],
            device=device,
        )
        x = feat.prep(acts[ids])

        C = concept_centroids(x, y, V)
        M = C - C.mean(0, keepdim=True)
        energy = M.pow(2).sum()
        capture = unit_capture(M, bases)
        units90, captured, _ = greedy_capture(M, energy, bases, capture, max_units)

        z, mask = feat.encode(x)
        rate = mask.float().mean(0)
        selective = selective_units(rate, general_rate)
        n_selective = int(selective.sum())
        active_per_example = float((mask & selective).float().sum(1).mean())
        cofire = cofire_corr(mask, rate, selective, n_selective, device)

        order = (capture * rate).argsort(descending=True).tolist()
        best = order[0]
        best_size = int(sizes[best])
        if best_size > 1 and mask[:, best].sum() > 2:
            best_pr = participation_ratio(z[:, best, :best_size][mask[:, best]])
        else:
            best_pr = 1.0
        units = first_units_covering(order, sizes)
        score = geometry_score(z, units, y, V, geometry, values)

        out[concept] = dict(
            geometry=geometry,
            units_to_90=units90,
            capture_at_stop=captured,
            top_unit_capture=float(capture.max()),
            best_unit=best,
            best_unit_size=best_size,
            best_unit_pr=best_pr,
            best_unit_fire_rate=float(rate[best]),
            n_selective_units=n_selective,
            active_selective_per_example=active_per_example,
            cofire_mean_corr=cofire,
            geom_units=units,
            geom_score=score,
            regime=classify(n_selective, active_per_example, cofire, units90),
        )
        title = f"{feat.name} | {concept}"
        plot_concept(plot_dir / f"{concept}.png", title, geometry, y, V, z, rate, selective, units)
    return out


class CrossEntropyCheck:
    def __init__(self, cfg, act_dir, layer):
        self.model, _ = load_model(cfg)
        self.tokens = torch.load(act_dir / "eval_tokens.pt")
        self.batch = cfg["eval"]["ce_batch_size"]
        self.layer = layer
        self.clean = mean_ce(self.model, self.tokens, self.batch)
        self.zero = mean_ce(self.model, self.tokens, self.batch, layer, zero_ablate)
        self.baseline = dict(ce_clean=self.clean, ce_zero=self.zero)
        print("baseline CE:", self.baseline)

    def spliced(self, feat, outlier_ratio):
        splice = make_splice(feat, self.model.config.hidden_size, outlier_ratio)
        spliced = mean_ce(self.model, self.tokens, self.batch, self.layer, splice)
        return dict(
            ce_spliced=spliced,
            delta_ce=spliced - self.clean,
            ce_recovered=(self.zero - spliced) / (self.zero - self.clean),
        )


def summary_row(name, recon, ce, concepts):
    row = {"run": name, **recon, **ce}
    for concept, m in concepts.items():
        row[f"{concept}_units90"] = m["units_to_90"]
        row[f"{concept}_topcap"] = round(m["top_unit_capture"], 3)
        row[f"{concept}_size"] = m["best_unit_size"]
        row[f"{concept}_geom"] = None if m["geom_score"] is None else round(m["geom_score"], 3)
        row[f"{concept}_regime"] = m["regime"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--gemmascope", nargs="*", default=[])
    parser.add_argument("--gs_l0", type=int, default=64)
    parser.add_argument("--skip_ce", action="store_true")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = cfg["device"]
    layer = study_layer(args, cfg)
    results = resolve_path(cfg, "results")
    act_dir = activation_dir(cfg, layer)
    meta = read_json(act_dir / "meta.json")
    bench = load_bench(cfg, device)
    X_eval = load_all(act_dir / "eval", device)

    feats = [load_featurizer(resolve_path(cfg, "runs") / r, device) for r in args.runs]
    for width in args.gemmascope:
        feats.append(GemmaScopeSAE(layer, width, device, target_l0=args.gs_l0))

    ce_check = None if args.skip_ce else CrossEntropyCheck(cfg, act_dir, layer)
    baseline = ce_check.baseline if ce_check else {}

    summary = []
    for feat in feats:
        print(f"\n=== {feat.name}")
        recon, general_rate = recon_stats(feat, X_eval, device)
        ce = ce_check.spliced(feat, meta["outlier_ratio"]) if ce_check else {}
        plot_dir = results / f"eval_{feat.name}"
        plot_dir.mkdir(parents=True, exist_ok=True)
        max_units = cfg["eval"]["max_units_greedy"]
        concepts = concept_eval(feat, bench, layer, general_rate, device, max_units, plot_dir)
        save_json(
            {"recon": recon, "ce": ce, "baseline": baseline, "concepts": concepts},
            plot_dir / "metrics.json",
        )
        row = summary_row(feat.name, recon, ce, concepts)
        summary.append(row)
        print(json.dumps(row, indent=1, default=str))
        print(f"  [{peak_memory(device)}]")

    if summary:
        suffix = "_" + args.tag if args.tag else ""
        write_csv(results / f"summary_L{layer}{suffix}.csv", summary)


if __name__ == "__main__":
    main()

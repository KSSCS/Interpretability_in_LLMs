import argparse

import torch

from manifolds.act_buffer import load_all
from manifolds.block_sae import load_featurizer
from manifolds.concepts import concept_ids, load_bench
from manifolds.block_ops import selective_units, unit_capture
from manifolds.config import activation_dir, load_config, resolve_path, study_layer, write_csv
from manifolds.gemma_scope import GemmaScope2SAE, GemmaScopeSAE, scope2_repo_for
from manifolds.geometry import centroid_subspace, circular_score, concept_centroids
from manifolds.model import load_model
from manifolds.patch_ops import PairPatcher
from manifolds.tasks import TASKS, answer_token_ids, build_prompts
from manifolds.torch_fit import logistic_acc

DIMS = [2, 4, 6, 8, 12, 16]


@torch.no_grad()
def greedy_curve(M, bases, sizes, max_dims=16, n_cand=512):
    energy = M.pow(2).sum()
    capture = unit_capture(M, bases)
    candidates = capture.topk(min(n_cand, capture.numel())).indices
    basis = M.new_zeros(0, M.shape[1])
    chosen, curve, total, dims = [], [], 0.0, 0
    while dims < max_dims:
        best = (None, -1.0, None)
        for size in sizes[candidates].unique().tolist():
            group = candidates[sizes[candidates] == size]
            taken = torch.tensor(chosen, device=group.device, dtype=group.dtype)
            group = group[~torch.isin(group, taken)]
            if group.numel() == 0 or dims + size > max_dims:
                continue
            B = bases[group, :size]
            if basis.shape[0]:
                B = B - (B @ basis.T) @ basis
            Q, R = torch.linalg.qr(B.transpose(1, 2))
            ok = (R.diagonal(dim1=-2, dim2=-1).abs() > 1e-4).float()
            Q = Q * ok[:, None, :]
            gain = (M @ Q).pow(2).sum((1, 2)) / energy
            i = int(gain.argmax())
            if float(gain[i]) > best[1]:
                best = (int(group[i]), float(gain[i]), Q[i][:, ok[i] > 0].T)
        if best[0] is None:
            break
        chosen.append(best[0])
        basis = torch.cat([basis, best[2]])
        total += best[1]
        dims += int(sizes[best[0]])
        curve.append((len(chosen), dims, total, best[0]))
    return curve, chosen, capture


def capture_at(curve, d, single=None):
    values = [cap for (_, dims, cap, _) in curve if dims <= d]
    if single is not None:
        values.append(single(d))
    return max(values) if values else 0.0


def span_basis(feat, units):
    B = torch.cat([feat.unit_bases()[u, : int(feat.sizes[u])] for u in units]).float()
    Q, R = torch.linalg.qr(B.T)
    return Q[:, R.diagonal().abs() > 1e-4].T


def value_entropy(mask, y, V):
    per_value = torch.stack([mask[y == v].float().mean(0) for v in range(V)])
    share = per_value / per_value.sum(0, keepdim=True).clamp_min(1e-9)
    entropy = -(share * share.clamp_min(1e-12).log()).sum(0)
    return (entropy / torch.log(torch.tensor(float(V)))).clamp(0, 1)


def code_probe(feat, x, top, size, y, V, ids, rows):
    train = [k for k, i in enumerate(ids) if rows[i].get("split") == "train"]
    test = [k for k, i in enumerate(ids) if rows[i].get("split") == "test"]
    z, _ = feat.encode(x)
    codes = z[:, top, :size].float()
    acc = None
    if train and test:
        acc = float(logistic_acc(codes[train], y[train], codes[test], y[test]))
    centroids = torch.stack([codes[y == v].mean(0) for v in range(V)])
    circle = float(circular_score(centroids, n_pcs=min(4, size))[0]) if size >= 2 else None
    return acc, circle


def general_fire_rate(feat, X_eval, device):
    fire = torch.zeros(feat.G, device=device)
    for i in range(0, X_eval.shape[0], 8192):
        _, mask = feat.encode(feat.prep(X_eval[i : i + 8192]))
        fire += mask.float().sum(0)
    return fire / X_eval.shape[0]


def capture_row(run, concept, feat, x, y, V, ids, rows, sizes, bases, general_rate):
    C = concept_centroids(x, y, V)
    M = C - C.mean(0, keepdim=True)
    s2 = torch.linalg.svdvals(M) ** 2

    def ceiling(d):
        return float(s2[:d].sum() / s2.sum())

    curve, chosen, capture = greedy_curve(M, bases, sizes, max_dims=max(16, int(sizes.max())))

    def best_single(d):
        fits = sizes <= d
        return float(capture[fits].max()) if fits.any() else 0.0

    _, mask = feat.encode(x)
    rate = mask.float().mean(0)
    entropy = value_entropy(mask, y, V)
    selective = selective_units(rate, general_rate)
    top = chosen[0]
    top_size = int(sizes[top])
    code_acc, code_circle = code_probe(feat, x, top, top_size, y, V, ids, rows)
    row = dict(
        run=run,
        concept=concept,
        top_unit=top,
        top_size=top_size,
        top_cap=capture_at(curve, top_size),
        top_eff=capture_at(curve, top_size) / max(ceiling(top_size), 1e-9),
        top_fire=float(rate[top]),
        top_entropy=float(entropy[top]),
        top_code_acc=code_acc,
        top_code_circle=code_circle,
        chance=1.0 / V,
        n_selective=int(selective.sum()),
        sel_entropy=float(entropy[selective].mean()) if selective.any() else None,
        sel_active_per_ex=float((mask & selective).float().sum(1).mean()),
    )
    for d in DIMS:
        row[f"cap@{d}"] = capture_at(curve, d, best_single)
        row[f"ceil@{d}"] = ceiling(d)
        row[f"eff@{d}"] = row[f"cap@{d}"] / max(ceiling(d), 1e-9)
    return row, curve


def print_row(row):
    sel = "  -  " if row["sel_entropy"] is None else f"{row['sel_entropy']:.2f}"
    line = (
        f"{row['concept']:8s} | "
        + " ".join(f"{row[f'eff@{d}']:5.2f} " for d in DIMS)
        + f"| {row['top_size']:4d} {row['top_cap']:5.2f} {row['top_eff']:5.2f} "
        f"{row['top_fire']:5.2f} {row['top_entropy']:4.2f} | {row['n_selective']:3d} "
        f"{sel:>4s} {row['sel_active_per_ex']:5.1f}"
    )
    if row["top_code_acc"] is not None:
        line += f" | code acc {row['top_code_acc']:.2f} (chance {row['chance']:.2f})"
    if row["top_code_circle"] is not None:
        line += f" circle {row['top_code_circle']:.2f}"
    print(line)


def causal_rows(run, concept, feat, setup, curve, dims_list, V):
    out = []
    clean, full = setup.clean, setup.full
    denom = (full - clean).mean()
    for d in dims_list:
        units = [u for (_, dims, _, u) in curve if dims <= d]
        if not units:
            continue
        diff, flip = setup.patcher.through(span_basis(feat, units))
        U = centroid_subspace(setup.centroids, min(d, V - 1))
        pca_diff, pca_flip = setup.patcher.through(U)
        out.append(
            dict(
                run=run,
                concept=concept,
                dims=d,
                n_units=len(units),
                units_flip=float(flip.mean()),
                units_effect=float((diff - clean).mean() / denom),
                pca_flip=float(pca_flip.mean()),
                pca_effect=float((pca_diff - clean).mean() / denom),
            )
        )
    return out


class PatchSetup:
    def __init__(self, model, tok, concept, layer, device, X_concept, y, V):
        answer_ids = answer_token_ids(tok, concept)
        prompts = build_prompts(concept, "test")
        self.patcher = PairPatcher(model, tok, prompts, layer, answer_ids, device)
        self.clean, _ = self.patcher.score(self.patcher.base_h)
        self.full, _ = self.patcher.score(self.patcher.source_h)
        self.centroids = torch.stack([X_concept[y == v].float().mean(0) for v in range(V)])


def iter_featurizers(args, cfg, layer, d, device, scope2_repo):
    for run in args.runs:
        yield run, load_featurizer(resolve_path(cfg, "runs") / run, device)
    for width in args.gemmascope:
        sae = GemmaScopeSAE(layer, width, device, target_l0=args.gs_l0, local_npz=args.gs_npz)
        yield sae.name, sae
    for spec in args.gs2:
        width, l0 = (spec.split(":") + ["medium"])[:2]
        try:
            sae = GemmaScope2SAE(scope2_repo, layer, width=width, l0=l0, d=d, device=device)
        except Exception as e:
            print(f"[skip] Gemma Scope 2 {width}/{l0} at L{layer}: {e}")
            continue
        yield sae.name, sae


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--gemmascope", nargs="*", default=[])
    parser.add_argument("--gs_l0", type=int, default=64)
    parser.add_argument("--gs_npz", default=None)
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--no_causal", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--gs2", nargs="*", default=[])
    parser.add_argument("--gs2_repo", default="auto")
    parser.add_argument("--causal_dims", type=int, nargs="+", default=[2, 4, 6])
    args = parser.parse_args()
    if not args.runs and not args.gemmascope and not args.gs2:
        parser.error("give --runs, --gemmascope and/or --gs2")
    return args


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = cfg["device"]
    layer = study_layer(args, cfg)
    bench = load_bench(cfg, device)
    rows, acts = bench["rows"], bench["acts"][:, layer]
    X_eval = load_all(activation_dir(cfg, layer) / "eval", device)
    concepts = list(dict.fromkeys(r["concept"] for r in rows))
    model, tok = (None, None) if args.no_causal else load_model(cfg)
    scope2_repo = args.gs2_repo
    if args.gs2 and scope2_repo == "auto":
        repo_model = model if model is not None else load_model(cfg)[0]
        scope2_repo = scope2_repo_for(cfg, repo_model)

    capture, causal, setups = [], [], {}
    for run_name, feat in iter_featurizers(args, cfg, layer, acts.shape[-1], device, scope2_repo):
        sizes = feat.sizes.to(device)
        bases = feat.unit_bases().to(device).float()
        general_rate = general_fire_rate(feat, X_eval, device)
        print(f"\n=== {run_name}")
        print(
            f"{'concept':8s} | "
            + " ".join(f"eff@{d:<2d}" for d in DIMS)
            + " | top: size  cap   eff  fire  ent | sel  ent  act/ex"
        )
        for concept in concepts:
            ids = concept_ids(rows, concept)
            y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
            V = int(y.max()) + 1
            x = feat.prep(acts[ids])
            row, curve = capture_row(
                run_name, concept, feat, x, y, V, ids, rows, sizes, bases, general_rate
            )
            capture.append(row)
            print_row(row)
            if model is None or concept not in TASKS:
                continue
            if concept not in setups:
                setups[concept] = PatchSetup(model, tok, concept, layer, device, acts[ids], y, V)
            dims_list = sorted(set(args.causal_dims) | {row["top_size"]})
            causal += causal_rows(run_name, concept, feat, setups[concept], curve, dims_list, V)
        if model is not None:
            print("  causal (patch span of greedy units vs PCA ceiling, same dims):")
            for r in [r for r in causal if r["run"] == run_name]:
                print(
                    f"    {r['concept']:8s} d={r['dims']} ({r['n_units']} units): "
                    f"flip {r['units_flip']:.2f} effect {r['units_effect']:.2f}   |  "
                    f"PCA flip {r['pca_flip']:.2f} effect {r['pca_effect']:.2f}"
                )

    results = resolve_path(cfg, "results")
    tag = f"_{args.tag}" if args.tag else ""
    if capture:
        write_csv(results / f"capture_diag_L{layer}{tag}.csv", capture)
    if causal:
        write_csv(results / f"capture_diag_L{layer}{tag}_causal.csv", causal)


if __name__ == "__main__":
    main()

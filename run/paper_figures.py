import argparse
import glob
import re

import numpy as np
import pandas as pd

from manifolds.plotting import (
    CONCEPTS,
    INK2,
    LANG,
    MODELS,
    SERIES,
    figure,
    plt,
    read,
    report_lines,
    results_dir,
    load_glob,
    save,
    xling_csv,
)

FAM_COLOR = {
    "SAE": SERIES[0],
    "Gemma Scope": SERIES[6],
    "BSF vanilla 2-D": SERIES[1],
    "BSF Grassmann 2-D": SERIES[2],
    "BSF vanilla 3-D": SERIES[3],
    "BSF vanilla 4-D": SERIES[4],
    "BSF group lasso 2-D": SERIES[7],
    "PCA ceiling": INK2,
}


def family(run):
    r = run.lower()
    if r.startswith("gemmascope"):
        return "Gemma Scope"
    if "topk_sae" in r:
        return "SAE"
    if "grouplasso" in r:
        return "BSF group lasso 2-D"
    if "grassmann_b2" in r:
        return "BSF Grassmann 2-D"
    m = re.search(r"vanilla_b(\d)", r)
    return f"BSF vanilla {m.group(1)}-D" if m else "other"


def regime(run):
    if "t300m" in run:
        return "65k, 300M tok"
    if "w64k" in run or "65k" in run:
        return "65k, 50M tok"
    return "16k, 50M tok"


def main_runs(df):
    df = df[
        ~df.run.str.contains("_sw_")
        & (df.run.str.contains("L13_") | df.run.str.startswith("gemmascope_L13"))
    ]
    df = df.assign(family=df.run.map(family), regime=df.run.map(regime))
    return df[df.family != "other"]


@figure("G2_1_manifold_is_causal", "the manifold is causal and 6 / 11-dimensional")
def manifold_is_causal(ctx):
    layer_check = read(ctx["results"] / "layer_causal_check.csv")
    dims_table = read(ctx["results"] / "dims_sweep.csv")
    if layer_check is None or dims_table is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    for k, c in enumerate(CONCEPTS):
        s = layer_check[layer_check.concept == c].sort_values("layer")
        ax.plot(s.layer, s.full_flip, "-o", ms=4, color=SERIES[k], label=f"{c}: full activation")
        ax.plot(
            s.layer,
            s.sub2_flip,
            "--o",
            ms=3,
            color=SERIES[k],
            alpha=0.8,
            label=f"{c}: 2-D circle only",
        )
    ax.axvline(13, color=INK2, lw=0.8, ls=":")
    ax.text(13.3, 0.55, "layer 13\n(study layer)", fontsize=7, color=INK2)
    ax.set_xlabel("layer")
    ax.set_ylabel("answer flips to the patched value")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Where: the day is read from the word until ~layer 19", fontsize=9)
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.01, 0.5))
    ax = axes[1]
    layer = 13 if 13 in set(dims_table.layer) else sorted(dims_table.layer)[-1]
    for k, c in enumerate(CONCEPTS):
        s = dims_table[(dims_table.concept == c) & (dims_table.layer == layer)].sort_values("k")
        ax.plot(s.k, s.effect, "-o", ms=4, color=SERIES[k], label=c)
        full = s[s.effect >= 0.98].k.min()
        if np.isfinite(full):
            ax.annotate(
                f"full at {int(full)} dims",
                (full, 1.0),
                xytext=(full - 3.2, 0.7),
                fontsize=7,
                color=SERIES[k],
                arrowprops=dict(arrowstyle="-", color=SERIES[k], lw=0.7),
            )
    two = dims_table[(dims_table.layer == layer) & (dims_table.k == 2)]
    for k, c in enumerate(CONCEPTS):
        v = two[two.concept == c].effect
        if len(v):
            ax.scatter(
                [2],
                [float(v.iloc[0])],
                s=70,
                facecolors="none",
                edgecolors=SERIES[k],
                lw=1.2,
                zorder=4,
            )
    ax.text(2.3, 0.3, "a 2-D circle gives\nonly about half", fontsize=7, color=INK2)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("dimensions patched (top centroid PCs)")
    ax.set_ylabel("effect (1 = full patch)")
    ax.set_title(f"How many: weekday 6, month 11 (layer {layer})", fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle("1. The calendar manifold is causal, and bigger than a circle")
    save(fig, ctx, "G2_1_manifold_is_causal")


@figure("G2_2_reconstruction", "every BSF reconstructs worse than every SAE at matched budget")
def reconstruction_gap(ctx):
    df = load_glob(ctx["results"], "summary_L13*.csv", exclude=("_sweep", "_ce"))
    if df is None or "fvu" not in df:
        return False
    df = main_runs(df.drop_duplicates("run", keep="last"))
    order = [
        ("SAE", "16k, 50M tok"),
        ("SAE", "65k, 50M tok"),
        ("SAE", "65k, 300M tok"),
        ("BSF vanilla 2-D", "16k, 50M tok"),
        ("BSF vanilla 2-D", "65k, 50M tok"),
        ("BSF vanilla 2-D", "65k, 300M tok"),
        ("BSF Grassmann 2-D", "16k, 50M tok"),
        ("BSF Grassmann 2-D", "65k, 50M tok"),
        ("BSF Grassmann 2-D", "65k, 300M tok"),
        ("BSF vanilla 3-D", "16k, 50M tok"),
        ("BSF vanilla 4-D", "16k, 50M tok"),
        ("BSF group lasso 2-D", "16k, 50M tok"),
    ]
    rows = [(f, r, df[(df.family == f) & (df.regime == r)]) for f, r in order]
    rows = [x for x in rows if len(x[2])]
    metrics = [m for m in ("fvu", "delta_ce") if m in df.columns]
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5.2 * len(metrics), 0.36 * len(rows) + 1.6),
        sharey=True,
        squeeze=False,
    )
    for ax, m in zip(axes[0], metrics):
        for i, (f, r, s) in enumerate(rows):
            v = s[m].dropna()
            ax.plot([v.min(), v.max()], [i, i], color=FAM_COLOR[f], lw=1.2)
            ax.scatter([v.mean()], [i], s=46, color=FAM_COLOR[f], zorder=3)
            ax.text(
                v.max(),
                i,
                f"  {v.mean():.3f}" + (f" ({len(v)} seeds)" if len(v) > 1 else ""),
                va="center",
                fontsize=7,
                color=INK2,
            )
        ax.set_xlabel(
            {"fvu": "FVU (lower = better)", "delta_ce": "delta CE, nats (lower = better)"}[m]
        )
        ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
        sep = sum(1 for f, _, _ in rows if f == "SAE") - 0.5
        ax.axhline(sep, color=INK2, lw=0.6, ls=":")
    axes[0][0].set_yticks(range(len(rows)), [f"{f}  ({r})" for f, r, _ in rows], fontsize=8)
    axes[0][0].invert_yaxis()
    fig.suptitle(
        "2. Reconstruction at matched budget: every block featurizer is worse than every SAE"
    )
    save(fig, ctx, "G2_2_reconstruction")


@figure(
    "G2_3_presence_vs_position", "SAE units become 'one day' with width + data; blocks never do"
)
def presence_vs_position(ctx):
    df = load_glob(ctx["results"], "capture_diag_L13*.csv", exclude=("causal", "_sweep"))
    if df is None or "top_entropy" not in df:
        return False
    df = main_runs(df.drop_duplicates(["run", "concept"], keep="last"))
    regs = ["16k, 50M tok", "65k, 50M tok", "65k, 300M tok"]
    fams = ["SAE", "BSF vanilla 2-D", "BSF Grassmann 2-D"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, c in zip(axes, CONCEPTS):
        for f in fams:
            ys, lo, hi = [], [], []
            for r in regs:
                v = df[(df.family == f) & (df.regime == r) & (df.concept == c)].top_entropy
                ys.append(v.median() if len(v) else np.nan)
                lo.append(v.min() if len(v) else np.nan)
                hi.append(v.max() if len(v) else np.nan)
            x = np.arange(len(regs))
            ax.plot(x, ys, "-o", ms=6, color=FAM_COLOR[f], label=f)
            ax.vlines(x, lo, hi, color=FAM_COLOR[f], lw=1, alpha=0.6)
        g = df[
            (df.family == "Gemma Scope") & (df.concept == c) & df.run.str.contains("65k")
        ].top_entropy
        if len(g):
            ax.axhline(
                float(g.iloc[-1]),
                color=FAM_COLOR["Gemma Scope"],
                lw=1.2,
                ls="--",
                label="Gemma Scope 65k",
            )
        ax.set_xticks(np.arange(len(regs)), regs)
        ax.set_title(c)
        ax.set_ylim(-0.03, 1.05)
        ax.text(
            len(regs) - 1.05,
            0.97,
            "presence: fires for every value",
            fontsize=7,
            color=INK2,
            ha="right",
        )
        ax.text(
            len(regs) - 1.05,
            0.02,
            "position: fires for one value",
            fontsize=7,
            color=INK2,
            ha="right",
        )
    axes[0].set_ylabel("best unit's value entropy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(
        "3. Presence or position? Only the SAE learns 'which day', and only with width and data\n"
        "(16k: median of seeds, line = range)",
        fontsize=10,
    )
    save(fig, ctx, "G2_3_presence_vs_position", bottom=0.08)


@figure("G2_4_causal", "only SAE atoms carry the causal value")
def causal_atoms(ctx):
    causal = load_glob(ctx["results"], "capture_diag_L13*_causal.csv", exclude=("_sweep",))
    if causal is None:
        return False
    causal = main_runs(causal.drop_duplicates(["run", "concept", "dims"], keep="last"))
    D = int(causal.dims.max())
    c6 = causal[causal.dims == D]
    bars = [
        ("PCA ceiling", None),
        ("Gemma Scope", "65k"),
        ("SAE", "65k, 300M tok"),
        ("BSF Grassmann 2-D", "65k, 300M tok"),
        ("BSF vanilla 2-D", "65k, 300M tok"),
    ]
    patch_files = sorted(
        glob.glob(str(ctx["results"] / "patch_*t300m*" / "summary.csv"))
    ) or sorted(glob.glob(str(ctx["results"] / "patch_*" / "summary.csv")))
    patch = pd.read_csv(patch_files[-1]) if patch_files else None
    fig, ax = plt.subplots(figsize=(10, 3.8))
    concepts = CONCEPTS
    labels, vals, cols = [], {c: [] for c in concepts}, []
    for f, r in bars:
        for c in concepts:
            s = c6[c6.concept == c]
            if f == "PCA ceiling":
                v = s.pca_effect.mean()
            elif f == "Gemma Scope":
                v = s[(s.family == f) & s.run.str.contains(r)].units_effect.mean()
            else:
                v = s[(s.family == f) & (s.regime == r)].units_effect.mean()
            vals[c].append(v)
        labels.append(
            f"{f}\n{r if r and f != 'Gemma Scope' else ('65k' if f == 'Gemma Scope' else '')}".strip()
        )
        cols.append(FAM_COLOR[f])
    if patch is not None:
        for op, label in [
            ("block", "BSF: patch the\nblock's own code"),
            ("random_subspace", "control:\nrandom subspace"),
        ]:
            for c in concepts:
                s = patch[
                    (patch.concept == c) & (patch.operator == op) & (patch.projection == "none")
                ]
                vals[c].append(float(s.effect.iloc[0]) if len(s) else np.nan)
            labels.append(label)
            cols.append(INK2 if op == "random_subspace" else FAM_COLOR["BSF Grassmann 2-D"])
    x = np.arange(len(labels))
    for k, c in enumerate(concepts):
        v = np.array(vals[c], dtype=float)
        ax.bar(
            x + (k - 0.5) * 0.38,
            np.clip(v, 0, None),
            width=0.36,
            color=cols,
            alpha=1.0 if k == 0 else 0.55,
            edgecolor="white",
        )
        for xi, vi in zip(x, v):
            if np.isfinite(vi):
                ax.text(
                    xi + (k - 0.5) * 0.38,
                    max(vi, 0) + 0.02,
                    f"{vi:.2f}",
                    ha="center",
                    fontsize=7,
                    color=INK2,
                )
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel(f"effect of patching {D} dims (1 = full patch)")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=1.0),
            plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.55),
        ],
        labels=["weekday (solid)", "month (faded)"],
        fontsize=7,
        loc="upper right",
    )
    fig.suptitle(
        f"4. Does patching the units move the answer? ({D} dimensions, layer 13, 65k / 300M tokens)"
    )
    save(fig, ctx, "G2_4_causal")


@figure("G2_5_steering", "steering must follow the curve; blocks do nothing")
def steering_curve(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "steer_*t300m*" / "summary.csv"))) or sorted(
        glob.glob(str(ctx["results"] / "steer_*" / "summary.csv"))
    )
    if not files:
        return False
    df = (
        pd.read_csv(files[-1])
        .sort_values("success")
        .groupby(["concept", "method"], as_index=False)
        .last()
    )
    names = {
        "linear": "straight line",
        "spline": "along the curve",
        "sae_swap": "swap SAE atoms",
        "block_linear": "inside block (line)",
        "block_geodesic": "inside block (arc)",
        "random_block": "control: random block",
        "random_dir": "control: random direction",
    }
    methods = [m for m in names if m in set(df.method)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, c in zip(axes, CONCEPTS):
        s = df[df.concept == c].set_index("method").reindex(methods)
        x = np.arange(len(methods))
        ax.bar(x - 0.19, s.success, width=0.36, color=SERIES[0], label="reaches the target day")
        ax.bar(
            x + 0.19,
            s.intermediate_coverage,
            width=0.36,
            color=SERIES[1],
            label="passes the days in between",
        )
        for xi, a, b in zip(x, s.success, s.intermediate_coverage):
            ax.text(xi - 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=7, color=INK2)
            ax.text(xi + 0.19, b + 0.02, f"{b:.2f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(x, [names[m] for m in methods], rotation=30, ha="right", fontsize=8)
        ax.set_title(c)
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(
        "5. Steering Monday to Thursday: only the curve visits Tuesday and Wednesday on the way"
    )
    save(fig, ctx, "G2_5_steering", bottom=0.06)


@figure("G3_1_alignment_by_depth", "languages share the subspace in the middle; Gemma 3 earlier")
def alignment_by_depth(ctx):
    gs = {t: xling_csv(ctx, t, "geometry_layers.csv") for t in MODELS}
    gs = {t: g for t, g in gs.items() if g is not None}
    if not gs:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    for ax, c in zip(axes, CONCEPTS):
        for t, g in gs.items():
            g = g.assign(depth=100 * g.layer / g.layer.max())
            eu = (
                g[(g.concept == c) & g.lang.isin(["fr", "de", "es"])]
                .groupby("depth")
                .subspace_overlap
            )
            ax.plot(
                eu.mean().index,
                eu.mean().values,
                MODELS[t][2],
                color=SERIES[0],
                lw=2,
                label=f"{MODELS[t][0]}: French / German / Spanish",
            )
            ax.fill_between(
                eu.mean().index, eu.min().values, eu.max().values, color=SERIES[0], alpha=0.10
            )
            hi = g[(g.concept == c) & (g.lang == "hi")].sort_values("depth")
            if len(hi):
                ax.plot(
                    hi.depth,
                    hi.subspace_overlap,
                    MODELS[t][2],
                    color=LANG["hi"],
                    lw=2,
                    label=f"{MODELS[t][0]}: Hindi",
                )
        ax.set_title(c)
        ax.set_xlabel("relative depth (%)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("overlap with English's value subspace")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(
        "6. Languages share one value subspace in the middle of the network "
        "(solid = Gemma 2, dashed = Gemma 3)"
    )
    save(fig, ctx, "G3_1_alignment_by_depth", bottom=0.13)


@figure(
    "G3_2_full_vs_subspace",
    "the full code is shared; Gemma 3's small subspace does not carry it alone",
)
def full_vs_subspace(ctx):
    rows = []
    for t in MODELS:
        df = xling_csv(ctx, t, "patching.csv")
        task_check = xling_csv(ctx, t, "task_check.csv")
        if df is None:
            continue
        if task_check is not None:
            ok = {(r.concept, r.lang) for r in task_check.itertuples() if r.accuracy >= 0.5}
            df = df[[(c, b) in ok for c, b in zip(df.concept, df.base_lang)]]
        n_layers = MODELS[t][3]
        eu = ~df.base_lang.eq("hi") & ~df.source_lang.eq("hi")
        for (c, study_layer), s in df[df.concept == "weekday"].groupby(["concept", "layer"]):
            e = s[eu.loc[s.index]]
            rows.append(
                dict(
                    model=t,
                    depth=100 * study_layer / (n_layers - 1),
                    layer=study_layer,
                    full=e[
                        (e.condition == "full") & (e.base_lang != e.source_lang)
                    ].value_flip.mean(),
                    same=e[
                        (e.condition == "subspace_base_lang") & (e.base_lang == e.source_lang)
                    ].value_flip.mean(),
                    cross=e[
                        (e.condition == "subspace_base_lang") & (e.base_lang != e.source_lang)
                    ].value_flip.mean(),
                )
            )
    if not rows:
        return False
    r = pd.DataFrame(rows)
    fig, axes = plt.subplots(
        1, len(r.model.unique()), figsize=(10.5, 3.7), sharey=True, squeeze=False
    )
    for ax, t in zip(axes[0], r.model.unique()):
        s = r[r.model == t].sort_values("depth")
        x = np.arange(len(s))
        w = 0.26
        for k, (col, label) in enumerate(
            [
                ("full", "full activation, across languages"),
                ("same", "subspace only, same language"),
                ("cross", "subspace only, across languages"),
            ]
        ):
            ax.bar(x + (k - 1) * w, s[col], width=w * 0.95, color=SERIES[k], label=label)
            for xi, v in zip(x, s[col]):
                ax.text(
                    xi + (k - 1) * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5, color=INK2
                )
        ax.set_xticks(
            x,
            [f"layer {study_layer}\n({dp:.0f}%)" for study_layer, dp in zip(s.layer, s.depth)],
            fontsize=8,
        )
        ax.set_title(f"{MODELS[t][0]}: weekday, EN / FR / DE / ES")
        ax.set_ylim(0, 1.12)
    axes[0][0].set_ylabel("answer follows the patched day")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(
        "7. The full code is shared in both models; in Gemma 3 the 6-D subspace no longer carries it alone"
    )
    save(fig, ctx, "G3_2_full_vs_subspace", bottom=0.1)


@figure("G3_3_hindi", "Hindi: understands vs answers; native weekdays vs borrowed months")
def hindi(ctx):
    data = {
        t: (xling_csv(ctx, t, "patching.csv"), xling_csv(ctx, t, "task_check.csv")) for t in MODELS
    }
    data = {t: v for t, v in data.items() if v[0] is not None and (v[0].base_lang == "hi").any()}
    if not data:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    groups = [
        "Hindi task\naccuracy",
        "Hindi day patched\ninto EN/FR/DE/ES",
        "EN/FR/DE/ES day patched\ninto Hindi prompt",
    ]
    for k, (t, (df, task_check)) in enumerate(data.items()):
        w = df[(df.concept == "weekday") & (df.condition == "full")]
        acc = (
            float(
                task_check[
                    (task_check.concept == "weekday") & (task_check.lang == "hi")
                ].accuracy.iloc[0]
            )
            if task_check is not None
            else np.nan
        )
        v = [
            acc,
            w[(w.source_lang == "hi") & (w.base_lang != "hi")].value_flip.mean(),
            w[(w.base_lang == "hi") & (w.source_lang != "hi")].value_flip.mean(),
        ]
        x = np.arange(3) + (k - 0.5) * 0.38
        ax.bar(
            x, v, width=0.36, color=SERIES[0] if t == "gemma2" else SERIES[2], label=MODELS[t][0]
        )
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(np.arange(3), groups, fontsize=8)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("rate (weekdays, mean over study layers)")
    ax.legend(fontsize=7, loc="upper center", ncol=2)
    ax.set_title("Gemma 2 encodes the Hindi day but cannot answer in Hindi", fontsize=9)
    ax = axes[1]
    t = "gemma3" if "gemma3" in data else list(data)[0]
    df, tc = data[t]
    s = df[
        (df.condition == "subspace_base_lang") & (df.base_lang == "hi") & (df.source_lang != "hi")
    ]
    for k, c in enumerate(CONCEPTS):
        m = s[s.concept == c].groupby("layer").value_flip
        ax.plot(
            m.mean().index,
            m.mean().values,
            "-o",
            ms=5,
            color=SERIES[k],
            label={
                "weekday": "weekdays (native: सोमवार = Moon-day)",
                "month": "months (borrowed: जनवरी = January)",
            }[c],
        )
        ax.fill_between(m.mean().index, m.min().values, m.max().values, color=SERIES[k], alpha=0.12)
    if task_check is not None:
        cap = task_check[(task_check.concept == "month") & (task_check.lang == "hi")].accuracy
        if len(cap):
            ax.axhline(float(cap.iloc[0]), color=INK2, lw=0.8, ls=":")
            ax.text(
                s.layer.min(),
                float(cap.iloc[0]) + 0.02,
                "Hindi month task ceiling",
                fontsize=7,
                color=INK2,
            )
    ax.set_xlabel("layer")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("subspace patch into Hindi prompts")
    ax.set_title(f"{MODELS[t][0]}: borrowed months align, native weekdays do not", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "8. Hindi: understanding without answering (Gemma 2), and a loanword effect (Gemma 3)"
    )
    save(fig, ctx, "G3_3_hindi")


FIGURES = (
    manifold_is_causal,
    reconstruction_gap,
    presence_vs_position,
    causal_atoms,
    steering_curve,
    alignment_by_depth,
    full_vs_subspace,
    hindi,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--results", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    results = results_dir(args)
    out = results / "figures" / "story"
    out.mkdir(parents=True, exist_ok=True)
    ctx = dict(results=results, out=out, debug=args.debug)
    for make in FIGURES:
        make(ctx)
    print("\n".join(report_lines()))
    print(f"\nfigures in {out}")


if __name__ == "__main__":
    main()

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from manifolds.languages import LANG_NAMES
from manifolds.plotting import (
    CONCEPTS,
    INK,
    INK2,
    LANG,
    MODELS,
    SERIES,
    figure,
    heat,
    plt,
    read,
    report_lines,
    results_dir,
    save,
    sae_order,
    short_sae,
    xling_csv,
    xling_dir,
)


@figure(
    "A1_layer_causal", "which layers carry the concept causally (full / V-1 dims / 2 dims patch)"
)
def layer_causal(ctx):
    df = read(ctx["results"] / "layer_causal_check.csv")
    if df is None:
        return False
    concepts = list(df.concept.unique())
    fig, axes = plt.subplots(1, len(concepts), figsize=(4.2 * len(concepts), 3.2), squeeze=False)
    for ax, c in zip(axes[0], concepts):
        s = df[df.concept == c].sort_values("layer")
        for col, label, k in [
            ("full_flip", "full residual", 0),
            ("subV_flip", "V-1 centroid dims", 1),
            ("sub2_flip", "2D circle plane", 2),
        ]:
            ax.plot(s.layer, s[col], "-o", ms=4, color=SERIES[k], label=label)
        ax.set_title(c)
        ax.set_xlabel("layer")
        ax.set_ylabel("flip rate")
        ax.set_ylim(0, 1.05)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Layer choice: does patching the concept token change the answer?")
    save(fig, ctx, "A1_layer_causal")


@figure("A2_dims_sweep", "how many centroid dimensions the model actually uses")
def dims_sweep(ctx):
    df = read(ctx["results"] / "dims_sweep.csv")
    if df is None:
        return False
    concepts = list(df.concept.unique())
    fig, axes = plt.subplots(1, len(concepts), figsize=(4.2 * len(concepts), 3.2), squeeze=False)
    for ax, c in zip(axes[0], concepts):
        for i, layer in enumerate(sorted(df[df.concept == c].layer.unique())):
            s = df[(df.concept == c) & (df.layer == layer)].sort_values("k")
            ax.plot(s.k, s.effect, "-o", ms=4, color=SERIES[i], label=f"layer {layer}")
        ax.axhline(1, color=INK2, lw=0.8, ls=":")
        ax.set_title(c)
        ax.set_xlabel("top-k centroid PCs patched")
        ax.set_ylabel("effect (1 = full patch)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Causal dimensionality: effect of patching only the top-k dimensions")
    save(fig, ctx, "A2_dims_sweep")


@figure(
    "A3_reconstruction",
    "reconstruction quality (FVU) and next-token cost (delta CE) of every featurizer",
)
def reconstruction(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "summary_L*.csv")))
    if not files:
        return False
    df = pd.concat([pd.read_csv(f).assign(file=Path(f).stem) for f in files], ignore_index=True)
    df = df.drop_duplicates("run", keep="last")
    metrics = [m for m in ("fvu", "delta_ce") if m in df.columns]
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(5.5 * len(metrics), 0.32 * len(df) + 1.5), squeeze=False
    )
    df = df.sort_values(metrics[0])
    for ax, m in zip(axes[0], metrics):
        col = [
            SERIES[0] if "sae" in r.lower() or "gemmascope" in r.lower() else SERIES[1]
            for r in df.run
        ]
        ax.barh(range(len(df)), df[m], color=col, height=0.65)
        ax.set_yticks(range(len(df)), df.run, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(
            {"fvu": "FVU (lower = better)", "delta_ce": "delta CE, nats (lower = better)"}[m]
        )
        for i, v in enumerate(df[m]):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=6, color=INK2)
    axes[0][0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=SERIES[0]),
            plt.Rectangle((0, 0), 1, 1, color=SERIES[1]),
        ],
        labels=["SAE (blocks of 1)", "block featurizer (BSF)"],
        fontsize=7,
        loc="lower right",
    )
    fig.suptitle("Reconstruction: every featurizer at matched budget")
    save(fig, ctx, "A3_reconstruction")


@figure(
    "A4_capture_efficiency", "capture efficiency eff@d (share of the PCA ceiling) per featurizer"
)
def capture_efficiency(ctx):
    files = capture_files(ctx)
    if not files:
        return False
    for f in files:
        df = pd.read_csv(f)
        dims = sorted(int(c.split("@")[1]) for c in df.columns if c.startswith("eff@"))
        concepts = list(df.concept.unique())
        runs = list(dict.fromkeys(df.run))
        fig, axes = plt.subplots(
            1, len(concepts), figsize=(3.4 * len(concepts), 3.2), squeeze=False, sharey=True
        )
        for ax, c in zip(axes[0], concepts):
            for i, r in enumerate(runs):
                s = df[(df.concept == c) & (df.run == r)]
                if len(s):
                    ax.plot(
                        dims,
                        [s.iloc[0][f"eff@{k}"] for k in dims],
                        "-o",
                        ms=3,
                        color=SERIES[i % 8],
                        label=r,
                    )
            ax.set_title(c)
            ax.set_xlabel("dimensions d")
            ax.set_ylim(0, 1.05)
        axes[0][0].set_ylabel("eff@d = capture / PCA ceiling")
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6)
        fig.suptitle(f"Capture efficiency ({Path(f).stem})")
        save(fig, ctx, f"A4_{Path(f).stem}", bottom=0.06 + 0.025 * len(runs) / 2)


@figure(
    "A5_presence_vs_position",
    "value entropy of each featurizer's top unit (1 = presence, low = position)",
)
def presence_vs_position(ctx):
    files = capture_files(ctx)
    if not files:
        return False
    for f in files:
        df = pd.read_csv(f)
        if "top_entropy" not in df.columns:
            continue
        P = df.pivot_table(index="run", columns="concept", values="top_entropy")
        fig, ax = plt.subplots(figsize=(1.0 * P.shape[1] + 3, 0.35 * P.shape[0] + 1.3))
        heat(ax, P.values, list(P.index), list(P.columns))
        ax.set_title(
            "Top-unit value entropy: 1.0 = fires for every value (presence), "
            "low = fires for one value (position)",
            fontsize=8,
        )
        save(fig, ctx, f"A5_entropy_{Path(f).stem}")


@figure("A6_unit_causal", "causal effect of patching the featurizer's units vs the PCA ceiling")
def unit_causal(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "capture_diag_L*_causal.csv")))
    if not files:
        return False
    for f in files:
        df = pd.read_csv(f)
        concepts = list(df.concept.unique())
        runs = list(dict.fromkeys(df.run))
        fig, axes = plt.subplots(
            1, len(concepts), figsize=(3.6 * len(concepts), 3.2), squeeze=False, sharey=True
        )
        for ax, c in zip(axes[0], concepts):
            s0 = df[df.concept == c]
            pca = s0.groupby("dims").pca_effect.mean()
            ax.plot(pca.index, pca.values, ":", color=INK, lw=1.5, label="PCA ceiling")
            for i, r in enumerate(runs):
                s = s0[s0.run == r].sort_values("dims")
                ax.plot(s.dims, s.units_effect, "-o", ms=4, color=SERIES[i % 8], label=r)
            ax.set_title(c)
            ax.set_xlabel("dimensions patched")
            ax.set_ylim(-0.1, 1.1)
        axes[0][0].set_ylabel("effect (1 = full patch)")
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6)
        fig.suptitle(f"Do the units carry the causal value? ({Path(f).stem})")
        save(fig, ctx, f"A6_{Path(f).stem}", bottom=0.06 + 0.025 * len(runs) / 2)


@figure("A7_steering_methods", "steering success / intermediate coverage per method (Project B)")
def steering_methods(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "steer_*" / "summary.csv")))
    if not files:
        return False
    for f in files:
        df = pd.read_csv(f)
        df = df.sort_values("success").groupby(["concept", "method"], as_index=False).last()
        concepts = list(df.concept.unique())
        methods = list(dict.fromkeys(df.method))
        fig, axes = plt.subplots(1, 2, figsize=(9, 0.5 * len(concepts) * len(methods) / 2 + 2.4))
        for ax, m in zip(axes, ["success", "intermediate_coverage"]):
            w = 0.8 / len(methods)
            for i, method in enumerate(methods):
                s = df[df.method == method].set_index("concept").reindex(concepts)
                ax.bar(
                    np.arange(len(concepts)) + i * w,
                    s[m],
                    width=w * 0.92,
                    color=SERIES[i % 8],
                    label=method,
                )
            ax.set_xticks(np.arange(len(concepts)) + w * (len(methods) - 1) / 2, concepts)
            ax.set_ylim(0, 1.05)
            ax.set_title(m.replace("_", " "))
        axes[0].legend(fontsize=7)
        fig.suptitle(f"Steering along the manifold ({Path(f).parent.name})")
        save(fig, ctx, f"A7_{Path(f).parent.name}")


@figure("A8_patching_operators", "patching effect per operator / projection (Project C)")
def patching_operators(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "patch_*" / "summary.csv")))
    if not files:
        return False
    for f in files:
        df = pd.read_csv(f)
        df["op"] = df.operator + " / " + df.projection
        P = df.pivot_table(index="op", columns="concept", values="effect")
        fig, ax = plt.subplots(figsize=(1.1 * P.shape[1] + 3.5, 0.32 * P.shape[0] + 1.2))
        heat(ax, P.clip(lower=0).values, list(P.index), list(P.columns))
        ax.set_title(
            f"Patching effect (1 = as good as full patch), {Path(f).parent.name}", fontsize=8
        )
        save(fig, ctx, f"A8_{Path(f).parent.name}")


def sweep_family(run):
    if "topk_sae" in run:
        return "SAE"
    if "vanilla" in run:
        return "BSF vanilla 2-D"
    if "grassmann" in run:
        return "BSF Grassmann 2-D"
    return "other"


def run_number(pattern, run):
    match = re.search(pattern, run)
    return int(match.group(1)) if match else None


def concat_csv(files):
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def tag_sweep_runs(df):
    if df is None:
        return None
    df = df.copy()
    df["family"] = df.run.map(sweep_family)
    df["width"] = df.run.map(lambda run: run_number(r"_w(\d+)k", run))
    df["tokens"] = df.run.map(lambda run: run_number(r"_t(\d+)m", run))
    return df[df.width.notna() & df.tokens.notna()]


def sweep_frames(ctx):
    folder = ctx["results"]
    capture = [
        f for f in glob.glob(str(folder / "capture_diag_L*_sweep_w*.csv")) if "causal" not in f
    ]
    causal = glob.glob(str(folder / "capture_diag_L*_sweep_w*_causal.csv"))
    summary = [
        f for f in glob.glob(str(folder / "summary_L*_sweep_w*.csv")) if not f.endswith("_ce.csv")
    ]
    scope = [
        f for f in glob.glob(str(folder / "capture_diag_L*_sweep_gs*.csv")) if "causal" not in f
    ]
    scope_causal = glob.glob(str(folder / "capture_diag_L*_sweep_gs*_causal.csv"))
    return (
        tag_sweep_runs(concat_csv(capture)),
        tag_sweep_runs(concat_csv(causal)),
        tag_sweep_runs(concat_csv(summary)),
        concat_csv(scope),
        concat_csv(scope_causal),
    )


FAMILIES = ["SAE", "BSF vanilla 2-D", "BSF Grassmann 2-D"]


def sweep_grid(
    ctx, df, value, ylabel, title, name, gs=None, gs_value=None, concepts=CONCEPTS, ylim=(0, 1.05)
):
    widths = sorted(df.width.unique())
    toks = sorted(df.tokens.unique())
    fig, axes = plt.subplots(
        len(concepts),
        len(FAMILIES),
        figsize=(4.2 * len(FAMILIES), 3.0 * len(concepts)),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for i, c in enumerate(concepts):
        for j, fam in enumerate(FAMILIES):
            ax = axes[i][j]
            for k, w in enumerate(widths):
                s = df[(df.concept == c) & (df.family == fam) & (df.width == w)].sort_values(
                    "tokens"
                )
                if len(s):
                    ax.plot(
                        s.tokens,
                        s[value],
                        "-o",
                        ms=4,
                        color=SERIES[k % 8],
                        label=f"{w}k atoms/dims",
                    )
            if gs is not None and gs_value in gs.columns:
                for _, r in gs[gs.concept == c].iterrows():
                    v = r[gs_value]
                    ax.axhline(v, color=INK2, lw=0.8, ls=":")
                    ax.text(
                        toks[-1],
                        v,
                        f" {short_sae(r['run'])}",
                        fontsize=6,
                        color=INK2,
                        va="bottom",
                        ha="right",
                    )
            ax.set_xscale("log")
            ax.set_xticks(toks, [str(t) for t in toks])
            ax.minorticks_off()
            ax.set_ylim(*ylim)
            ax.set_title(f"{fam}: {c}", fontsize=9)
            if i == len(concepts) - 1:
                ax.set_xlabel("training tokens (millions)")
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.legend(
        *axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(widths), fontsize=8
    )
    fig.suptitle(title)
    save(fig, ctx, name, bottom=0.07)


@figure("A9_sweep", "width x training-tokens sweep: entropy, capture, causal effect, FVU")
def width_token_sweep(ctx):
    cap, causal, summary, gs, gsc = sweep_frames(ctx)
    if cap is None and causal is None and summary is None:
        return False
    if cap is not None:
        sweep_grid(
            ctx,
            cap,
            "top_entropy",
            "top-unit value entropy",
            "Presence (1.0) or position (0.0)? Best unit's value entropy by width and data "
            "(dotted = Gemma Scope)",
            "A9_sweep_entropy",
            gs,
            "top_entropy",
        )
        if "eff@6" in cap.columns:
            sweep_grid(
                ctx,
                cap,
                "eff@6",
                "eff@6 (share of PCA ceiling)",
                "Capture efficiency at 6 dimensions by width and data",
                "A9_sweep_eff6",
                gs,
                "eff@6",
            )
    if causal is not None:
        c6 = causal[causal.dims == causal.dims.max()]
        g6 = gsc[gsc.dims == gsc.dims.max()] if gsc is not None else None
        sweep_grid(
            ctx,
            c6,
            "units_effect",
            f"causal effect, {int(causal.dims.max())} dims",
            "Does patching the units move the answer? (1 = full patch; dotted = Gemma Scope)",
            "A9_sweep_causal",
            g6,
            "units_effect",
            ylim=(-0.05, 1.05),
        )
    if summary is not None and "fvu" in summary.columns:
        widths = sorted(summary.width.unique())
        fig, axes = plt.subplots(1, len(FAMILIES), figsize=(12.6, 3.2), squeeze=False, sharey=True)
        for j, fam in enumerate(FAMILIES):
            ax = axes[0][j]
            for k, w in enumerate(widths):
                s = summary[(summary.family == fam) & (summary.width == w)].sort_values("tokens")
                if len(s):
                    ax.plot(s.tokens, s.fvu, "-o", ms=4, color=SERIES[k % 8], label=f"{w}k")
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(
                sorted(summary.tokens.unique()), [str(t) for t in sorted(summary.tokens.unique())]
            )
            ax.set_title(fam, fontsize=9)
            ax.set_xlabel("training tokens (millions)")
        axes[0][0].set_ylabel("FVU (lower = better)")
        fig.legend(
            *axes[0][0].get_legend_handles_labels(),
            loc="lower center",
            ncol=len(widths),
            fontsize=8,
        )
        fig.suptitle("Reconstruction by width and data")
        save(fig, ctx, "A9_sweep_fvu", bottom=0.12)


def block_size(run):
    match = re.search(r"_b(\d+)", run)
    return int(match.group(1)) if match else 1


def width_label(run):
    if run.startswith("gemmascope2"):
        return "Gemma Scope 2 " + run.split("_")[2]
    b = block_size(run)
    if "topk_sae" in run:
        return "SAE (1-D atoms)"
    if "anchored" in run:
        return f"anchored {b}+1-D"
    if "grassmann" in run:
        return f"Grassmann {b}-D"
    return f"block {b}-D"


def width_key(run):
    if "topk_sae" in run:
        kind = 0
    elif run.startswith("gemmascope"):
        kind = 3
    elif "anchored" in run:
        kind = 2
    else:
        kind = 1
    return (kind, block_size(run))


def bar_color(label):
    if "SAE" in label:
        return SERIES[0]
    if "Gemma Scope" in label:
        return SERIES[6]
    if "anchored" in label:
        return SERIES[2]
    return SERIES[1]


def effect_bars(ax, x, v, cols, lo=-0.2, hi=1.2):
    v = np.asarray(v, dtype=float)
    ax.bar(x, np.nan_to_num(np.clip(v, lo, hi)), color=cols)
    for xi, vi in zip(x, v):
        if np.isfinite(vi) and (vi > hi or vi < lo):
            ax.text(
                xi,
                hi if vi > hi else lo + 0.02,
                f"{vi:.1f}",
                ha="center",
                va="bottom",
                fontsize=6,
                color=INK2,
            )


@figure("A10_block_width", "does widening the block (r >= causal dims) give presence AND position?")
def block_width(ctx):
    folder = ctx["results"]
    captures = [
        f for f in glob.glob(str(folder / "capture_diag_L*_blocks*.csv")) if "causal" not in f
    ]
    causal_files = glob.glob(str(folder / "capture_diag_L*_blocks*_causal.csv"))
    if not captures:
        return False
    capture = pd.concat([pd.read_csv(f) for f in captures])
    capture = capture.drop_duplicates(["run", "concept"], keep="last")
    runs = sorted(capture.run.unique(), key=width_key)
    labels = [width_label(r) for r in runs]
    colors = [bar_color(label) for label in labels]
    causal = None
    if causal_files:
        causal = pd.concat([pd.read_csv(f) for f in causal_files])
        causal = causal.drop_duplicates(["run", "concept", "dims"], keep="last")
    steer, patch = {}, {}
    for r in runs:
        f = folder / f"steer_{r}" / "summary.csv"
        if f.exists():
            s = pd.read_csv(f)
            steer[r] = (
                s[s.method.str.startswith("block")]
                .groupby("concept")[["success", "intermediate_coverage"]]
                .max()
            )
        f = folder / f"patch_{r}" / "summary.csv"
        if f.exists():
            s = pd.read_csv(f)
            patch[r] = (
                s[(s.operator == "block") & (s.projection == "none")].set_index("concept").effect
            )
    panels = [
        ("top_eff", "best unit holds the geometry\n(eff. at its own size)"),
        ("top_entropy", "best unit fires for every value\n(1 = presence)"),
        ("top_code_acc", "its code tells the values apart\n(probe accuracy; dotted = chance)"),
        ("causal", "patching its span moves the answer\n(effect at the unit's size)"),
        ("steer", "steering inside the block\n(success / coverage)"),
        ("patch", "patching the block's own code\n(effect)"),
    ]
    fig, axes = plt.subplots(
        len(CONCEPTS),
        len(panels),
        figsize=(3.0 * len(panels), 3.0 * len(CONCEPTS) + 0.8),
        squeeze=False,
        sharey=True,
    )
    x = np.arange(len(runs))
    for i, concept in enumerate(CONCEPTS):
        by_run = capture[capture.concept == concept].set_index("run").reindex(runs)
        for j, (key, title) in enumerate(panels):
            ax = axes[i][j]
            if key in ("top_eff", "top_entropy", "top_code_acc"):
                v = by_run[key].astype(float).values
                ax.bar(x, np.nan_to_num(v), color=colors)
                if key == "top_code_acc" and "chance" in by_run:
                    chance = float(by_run["chance"].dropna().iloc[0])
                    ax.axhline(chance, color=INK2, ls=":", lw=0.8)
            elif key == "causal" and causal is not None:
                v = []
                for r, top_size in zip(runs, by_run.top_size.values):
                    s = causal[(causal.run == r) & (causal.concept == concept)]
                    has_size = (s.dims == top_size).any()
                    s = s[s.dims == top_size] if has_size else s[s.dims == s.dims.max()]
                    v.append(float(s.units_effect.iloc[0]) if len(s) else np.nan)
                effect_bars(ax, x, v, colors)
            elif key == "steer":
                a = [steer[r].success.get(concept, np.nan) if r in steer else np.nan for r in runs]
                b = [
                    steer[r].intermediate_coverage.get(concept, np.nan) if r in steer else np.nan
                    for r in runs
                ]
                ax.bar(x - 0.2, np.nan_to_num(a), width=0.4, color=SERIES[0], label="success")
                ax.bar(x + 0.2, np.nan_to_num(b), width=0.4, color=SERIES[1], label="coverage")
                if i == 0:
                    ax.legend(fontsize=6, loc="upper right")
            elif key == "patch":
                v = [patch[r].get(concept, np.nan) if r in patch else np.nan for r in runs]
                effect_bars(ax, x, v, colors)
            ax.set_ylim(-0.25, 1.25)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_xticks(x, labels, rotation=55, ha="right", fontsize=7)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(concept)
    fig.suptitle(
        "Block width test: does a block at least as wide as the concept capture presence AND position?\n"
        "(blue = SAE, orange = plain blocks, green = anchored blocks, purple = Gemma Scope 2)",
        fontsize=10,
    )
    save(fig, ctx, "A10_block_width")


def geometry_table(ctx, tag):
    table = xling_csv(ctx, tag, "geometry_layers.csv")
    if table is not None:
        table["depth"] = 100 * table.layer / table.layer.max()
    return table


def xling_tables(ctx, name):
    tables = {t: xling_csv(ctx, t, name) for t in MODELS}
    return {t: table for t, table in tables.items() if table is not None}


def capture_files(ctx):
    files = sorted(glob.glob(str(ctx["results"] / "capture_diag_L*.csv")))
    return [f for f in files if "causal" not in f]


@figure("B1_task_accuracy", "can each model do the next-day / next-month task in each language?")
def task_accuracy(ctx):
    data = xling_tables(ctx, "task_check.csv")
    if not data:
        return False
    fig, axes = plt.subplots(
        1, len(data), figsize=(4.6 * len(data), 3.2), squeeze=False, sharey=True
    )
    for ax, (t, df) in zip(axes[0], data.items()):
        langs = list(dict.fromkeys(df.lang))
        for k, c in enumerate(CONCEPTS):
            s = df[df.concept == c].set_index("lang").reindex(langs)
            ax.bar(
                np.arange(len(langs)) + 0.4 * k, s.accuracy, width=0.37, color=SERIES[k], label=c
            )
            for i, (a, n) in enumerate(
                zip(s.accuracy, s.get("mean_tokens_per_word", [1] * len(s)))
            ):
                ax.text(
                    i + 0.4 * k,
                    a + 0.02,
                    f"{a:.2f}" + (f"\n{n:.1f} tok" if n > 1 else ""),
                    ha="center",
                    fontsize=6,
                    color=INK2,
                )
        ax.set_xticks(
            np.arange(len(langs)) + 0.2, [LANG_NAMES.get(x, x) for x in langs], fontsize=8
        )
        ax.set_ylim(0, 1.18)
        ax.set_title(MODELS[t][0])
    axes[0][0].set_ylabel("task accuracy")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Task check: unpatched next-value accuracy ('tok' = tokens per word when > 1)")
    save(fig, ctx, "B1_task_accuracy", bottom=0.07)


@figure("B2_overlap_vs_depth", "how aligned each language's subspace is with English, across depth")
def overlap_vs_depth(ctx):
    tables = {t: geometry_table(ctx, t) for t in MODELS}
    tables = {t: table for t, table in tables.items() if table is not None}
    if not tables:
        return False
    for metric, subject in [
        ("subspace_overlap", "full value subspace (V-1 dims)"),
        ("plane_overlap", "2-D circle plane"),
    ]:
        fig, axes = plt.subplots(
            len(CONCEPTS),
            len(tables),
            figsize=(4.8 * len(tables), 3.0 * len(CONCEPTS)),
            squeeze=False,
            sharex=True,
            sharey=True,
        )
        for j, (t, g) in enumerate(tables.items()):
            for i, c in enumerate(CONCEPTS):
                ax = axes[i][j]
                for lang in [x for x in LANG if x != "en" and x in set(g.lang)]:
                    s = g[(g.concept == c) & (g.lang == lang)].sort_values("depth")
                    ax.plot(s.depth, s[metric], color=LANG[lang], label=LANG_NAMES[lang])
                ax.set_title(f"{MODELS[t][0]}: {c}")
                ax.set_ylim(0, 1)
                if i == len(CONCEPTS) - 1:
                    ax.set_xlabel("relative depth (%)")
                if j == 0:
                    ax.set_ylabel("overlap with English")
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"Cross-language alignment of the {subject} (1 = same subspace as English)")
        save(fig, ctx, f"B2_{metric}_vs_depth")


@figure("B3_circle_vs_depth", "how circular each language's day/month centroids are, across depth")
def circle_vs_depth(ctx):
    tables = {t: geometry_table(ctx, t) for t in MODELS}
    tables = {t: table for t, table in tables.items() if table is not None}
    if not tables:
        return False
    fig, axes = plt.subplots(
        len(CONCEPTS),
        len(tables),
        figsize=(4.8 * len(tables), 3.0 * len(CONCEPTS)),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for j, (t, g) in enumerate(tables.items()):
        for i, c in enumerate(CONCEPTS):
            ax = axes[i][j]
            for lang in [x for x in LANG if x in set(g.lang)]:
                s = g[(g.concept == c) & (g.lang == lang)].sort_values("depth")
                ax.plot(s.depth, s.circle, color=LANG[lang], label=LANG_NAMES[lang])
            ax.set_title(f"{MODELS[t][0]}: {c}")
            ax.set_ylim(0.5, 1.0)
            if i == len(CONCEPTS) - 1:
                ax.set_xlabel("relative depth (%)")
            if j == 0:
                ax.set_ylabel("circle score")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Is each language's loop a circle? (1 = perfect, ordered circle)")
    save(fig, ctx, "B3_circle_vs_depth")


@figure("B4_patching_matrices", "language x language patching matrices (full and subspace-only)")
def patching_matrices(ctx):
    made = False
    for t in MODELS:
        folder = xling_dir(ctx, t, "patching.csv")
        if folder is None:
            continue
        df = pd.read_csv(folder / "patching.csv")
        langs = list(dict.fromkeys(df.base_lang))
        layers = sorted(df.layer.unique())
        conds = ["full", "subspace_base_lang"]
        fig, axes = plt.subplots(len(layers), 4, figsize=(13, 2.9 * len(layers)), squeeze=False)
        for li, layer in enumerate(layers):
            for k, (c, cond) in enumerate([(c, x) for c in CONCEPTS for x in conds]):
                s = df[(df.concept == c) & (df.layer == layer) & (df.condition == cond)]
                M = (
                    s.pivot(index="base_lang", columns="source_lang", values="value_flip")
                    .reindex(index=langs, columns=langs)
                    .values
                )
                ax = axes[li][k]
                heat(ax, M, langs, langs)
                ax.set_title(
                    f"{c} L{layer}: {'full residual' if cond == 'full' else 'subspace only'}",
                    fontsize=8,
                )
                if li == len(layers) - 1:
                    ax.set_xlabel("source language")
                if k == 0:
                    ax.set_ylabel("prompt (base) language")
        fig.suptitle(
            f"{MODELS[t][0]}: patch a value from the source language into the base language's "
            f"prompt; cell = how often the answer follows the source value"
        )
        save(fig, ctx, f"B4_patching_{t}")
        made = True
    return made


@figure("B5_patching_summary", "same-language vs cross-language subspace patching, by depth")
def patching_summary(ctx):
    rows = []
    for t in MODELS:
        folder = xling_dir(ctx, t, "patching.csv")
        if folder is None:
            continue
        df = pd.read_csv(folder / "patching.csv")
        df = df[df.condition == "subspace_base_lang"]
        task_check = read(folder / "task_check.csv")
        if task_check is not None:
            ok = {(r.concept, r.lang) for r in task_check.itertuples() if r.accuracy >= 0.5}
            df = df[[(c, b) in ok for c, b in zip(df.concept, df.base_lang)]]
        n_layers = MODELS[t][3]
        for (c, study_layer), s in df.groupby(["concept", "layer"]):
            same = s[(s.base_lang == s.source_lang) & (s.base_lang != "hi")].value_flip.mean()
            eu = s[(s.base_lang != s.source_lang) & (s.base_lang != "hi") & (s.source_lang != "hi")]
            hi = s[
                (s.base_lang != s.source_lang) & ((s.base_lang == "hi") | (s.source_lang == "hi"))
            ]
            rows.append(
                dict(
                    model=t,
                    concept=c,
                    depth=100 * study_layer / (n_layers - 1),
                    layer=study_layer,
                    same=same,
                    cross=eu.value_flip.mean(),
                    cross_hi=hi.value_flip.mean() if len(hi) else np.nan,
                )
            )
    if not rows:
        return False
    r = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(CONCEPTS), figsize=(9.5, 3.4), squeeze=False, sharey=True)
    for ax, c in zip(axes[0], CONCEPTS):
        for t in r.model.unique():
            s = r[(r.model == t) & (r.concept == c)].sort_values("depth")
            ls = MODELS[t][2]
            ax.plot(
                s.depth,
                s.same,
                ls,
                marker="o",
                ms=5,
                color=SERIES[0],
                label=f"{MODELS[t][0]}: same language",
            )
            ax.plot(
                s.depth,
                s.cross,
                ls,
                marker="s",
                ms=5,
                color=SERIES[1],
                label=f"{MODELS[t][0]}: across EN/FR/DE/ES",
            )
            if s.cross_hi.notna().any():
                ax.plot(
                    s.depth,
                    s.cross_hi,
                    ls,
                    marker="^",
                    ms=5,
                    color=SERIES[4],
                    label=f"{MODELS[t][0]}: pairs with Hindi",
                )
        ax.set_title(c)
        ax.set_xlabel("relative depth (%)")
        ax.set_ylim(0, 1.05)
    axes[0][0].set_ylabel("value flip, subspace-only patch")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7)
    fig.suptitle(
        "Is the low-dimensional subspace enough to carry the value? (solid = Gemma 2, dashed = Gemma 3;\n"
        "prompts in a language the model fails the task in are excluded)",
        fontsize=9,
    )
    save(fig, ctx, "B5_patching_summary", bottom=0.17)


@figure("B6_steering", "spline steering: own-language spline vs English spline, per language")
def xling_steering(ctx):
    data = xling_tables(ctx, "steering.csv")
    if not data:
        return False
    fig, axes = plt.subplots(
        len(data), len(CONCEPTS), figsize=(10, 3.0 * len(data)), squeeze=False, sharey=True
    )
    for i, (t, df) in enumerate(data.items()):
        langs = list(dict.fromkeys(df.target_lang))
        for j, c in enumerate(CONCEPTS):
            ax = axes[i][j]
            s = df[df.concept == c]
            own = s[s.spline_from == s.target_lang].groupby("target_lang").success
            en = s[s.spline_from == "en"].groupby("target_lang").success
            for k, (grp, label) in enumerate(
                [(own, "own-language spline"), (en, "English spline")]
            ):
                m = grp.mean().reindex(langs)
                lo = grp.min().reindex(langs)
                hi = grp.max().reindex(langs)
                x = np.arange(len(langs)) + 0.38 * k
                ax.bar(x, m, width=0.35, color=SERIES[k], label=label)
                ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK2, lw=0.8, capsize=2)
            ax.set_xticks(
                np.arange(len(langs)) + 0.19, [LANG_NAMES.get(x, x) for x in langs], fontsize=8
            )
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{MODELS[t][0]}: {c}")
            if j == 0:
                ax.set_ylabel("steering success")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Steering along the circle (bar = mean over study layers, whisker = min-max)")
    save(fig, ctx, "B6_steering", bottom=0.05)


@figure("B7_sae_atoms", "are the English per-value SAE atoms the same atoms in other languages?")
def sae_atoms(ctx):
    made = False
    for t in MODELS:
        folder = xling_dir(ctx, t, "sae_atoms.csv")
        if folder is None:
            continue
        df = pd.read_csv(folder / "sae_atoms.csv")
        df["sae_l"] = df.sae.map(short_sae)
        order = [short_sae(x) for x in sae_order(df.sae.unique())]
        langs = [x for x in dict.fromkeys(df.lang) if x != "en"]
        fig, axes = plt.subplots(
            2,
            len(CONCEPTS),
            figsize=(4.0 * len(CONCEPTS) + 1.6, 2 * (0.32 * len(order) + 1.2)),
            squeeze=False,
            constrained_layout=True,
        )
        for j, c in enumerate(CONCEPTS):
            s = df[(df.concept == c) & (df.lang != "en")]
            for i, (m, subject) in enumerate(
                [
                    ("same_atom_as_en", "same top atom as English"),
                    ("en_atom_fires_other_values", "English atom fires on WRONG value"),
                ]
            ):
                P = s.pivot_table(index="sae_l", columns="lang", values=m).reindex(
                    index=order, columns=langs
                )
                heat(axes[i][j], P.values, list(P.index), [LANG_NAMES[x] for x in langs])
                axes[i][j].set_title(f"{c}: {subject}", fontsize=8)
                axes[i][j].tick_params(axis="y", labelsize=7)
                if j > 0:
                    axes[i][j].set_yticklabels([])
        fig.suptitle(
            f"{MODELS[t][0]}: SAE atoms across languages (top: higher = shared; "
            f"bottom: lower = value-specific)"
        )
        save(fig, ctx, f"B7_sae_atoms_{t}")
        made = True
    return made


@figure("B8_sae_fidelity", "does each SAE reconstruct every language equally well?")
def sae_fidelity(ctx):
    data = xling_tables(ctx, "sae_fidelity_by_lang.csv")
    if not data:
        return False
    fig, axes = plt.subplots(
        1, len(data), figsize=(5.5 * len(data), 3.4), squeeze=False, sharey=True
    )
    for ax, (t, df) in zip(axes[0], data.items()):
        saes = list(dict.fromkeys(df.sae))
        langs = list(dict.fromkeys(df.lang))
        w = 0.8 / len(langs)
        for k, lang in enumerate(langs):
            s = df[df.lang == lang].set_index("sae").reindex(saes)
            ax.bar(
                np.arange(len(saes)) + k * w,
                s.fvu,
                width=w * 0.9,
                color=LANG.get(lang, SERIES[k]),
                label=LANG_NAMES.get(lang, lang),
            )
        ax.set_xticks(
            np.arange(len(saes)) + w * (len(langs) - 1) / 2,
            [short_sae(x) for x in saes],
            rotation=30,
            ha="right",
            fontsize=6,
        )
        ax.set_title(MODELS[t][0])
    axes[0][0].set_ylabel("FVU on that language (lower = better)")
    axes[0][0].legend(fontsize=7, ncol=5, loc="upper left")
    fig.suptitle("SAE reconstruction quality per language")
    save(fig, ctx, "B8_sae_fidelity")


FIGURES = (
    layer_causal,
    dims_sweep,
    reconstruction,
    capture_efficiency,
    presence_vs_position,
    unit_causal,
    steering_methods,
    patching_operators,
    width_token_sweep,
    block_width,
    task_accuracy,
    overlap_vs_depth,
    circle_vs_depth,
    patching_matrices,
    patching_summary,
    xling_steering,
    sae_atoms,
    sae_fidelity,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--results", default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    results = results_dir(args)
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ctx = dict(results=results, out=out, debug=args.debug)
    for make in FIGURES:
        make(ctx)
    lines = report_lines()
    (out / "INDEX.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nfigures in {out}")


if __name__ == "__main__":
    main()

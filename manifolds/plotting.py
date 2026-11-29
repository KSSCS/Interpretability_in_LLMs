import glob
import re
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .languages import CALENDAR_CONCEPTS, LANG_COLORS

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LANG = LANG_COLORS
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODELS = {
    "gemma2": ("Gemma 2 2B", ["xling_hi_gemma2", "xling"], "-", 26),
    "gemma3": (
        "Gemma 3 4B",
        ["xling_hi_gemma3_4b", "xling_gemma3_4b_L9_17", "xling_gemma3_4b"],
        "--",
        34,
    ),
}
CONCEPTS = CALENDAR_CONCEPTS

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)
MADE, SKIPPED = [], []


def figure(name, description):
    def wrap(fn):
        def run(ctx):
            try:
                if fn(ctx) is False:
                    SKIPPED.append(f"{name}: inputs not found")
                else:
                    MADE.append(f"{name}: {description}")
            except Exception as e:
                SKIPPED.append(f"{name}: {type(e).__name__}: {e}")
                if ctx["debug"]:
                    traceback.print_exc()

        run.__name__ = name
        return run

    return wrap


def report_lines():
    return ["MADE"] + [f"  {m}" for m in MADE] + ["SKIPPED"] + [f"  {s}" for s in SKIPPED]


def save(fig, ctx, name, bottom=0.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not fig.get_constrained_layout():
            fig.tight_layout(rect=(0, bottom, 1, 0.95), h_pad=1.6)
    fig.savefig(ctx["out"] / f"{name}.png")
    plt.close(fig)


def read(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def xling_dir(ctx, tag, needed):
    for folder in MODELS[tag][1]:
        if (ctx["results"] / folder / needed).exists():
            return ctx["results"] / folder
    return None


def layer_of(name):
    match = re.search(r"L(\d+)", name)
    return int(match.group(1)) if match else 0


def short_sae(name):
    name = str(name)
    layer = re.search(r"L(\d+)", name)
    width = re.search(r"_(\d+k)", name) or re.search(r"w(\d+k)", name)
    layer_text = f"L{layer.group(1)}" if layer else ""
    parts = name.split("_")
    if name.startswith("gemmascope2"):
        return f"GS2 {layer_text} {parts[2]} {parts[-1]}"
    if name.startswith("gemmascope"):
        return f"GS {layer_text} {parts[2]}"
    width_text = "65k" if "w64k" in name else (width.group(1) if width else "16k")
    return f"ours {layer_text} {width_text}" + (" 300M tok" if "t300m" in name else "")


def sae_order(names):
    return sorted(names, key=lambda n: (layer_of(n), n))


def heat(ax, M, rows, cols, vmax=1.0, fmt="{:.2f}"):
    ax.imshow(M, vmin=0, vmax=vmax, cmap="Blues", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                color = "white" if v > 0.6 * vmax else INK
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)


def load_glob(folder, pattern, exclude=()):
    files = [
        f for f in sorted(glob.glob(str(folder / pattern))) if not any(e in f for e in exclude)
    ]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def xling_csv(ctx, tag, name):
    folder = xling_dir(ctx, tag, name)
    return pd.read_csv(folder / name) if folder else None


def results_dir(args):
    if args.results:
        return Path(args.results)
    from .config import load_config, resolve_path

    return resolve_path(load_config(args.config), "results")

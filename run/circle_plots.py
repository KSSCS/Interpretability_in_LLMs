import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

from manifolds import languages
from manifolds.config import load_config, resolve_path
from manifolds.geometry import circular_score, concept_centroids
from manifolds.languages import (
    CALENDAR_CONCEPTS,
    LANG_COLORS,
    LANG_NAMES,
    WORDS,
    concept_lang_ids,
    sentence_rows,
)
from manifolds.model import load_model, n_layers
from manifolds.scoring import all_layer_states, check_finite

ROMAN = {
    "weekday": "Somvar Mangalvar Budhvar Guruvar Shukravar Shanivar Ravivar".split(),
    "month": (
        "Janvari Farvari March Aprail Mai Joon Julai Agast Sitambar Aktubar Navambar Disambar"
    ).split(),
}
DEVANAGARI_FONTS = ("Devanagari", "Lohit Hindi", "Mangal", "Kokila", "Mukta")


def devanagari_font():
    for font in font_manager.fontManager.ttflist:
        if any(name in font.name for name in DEVANAGARI_FONTS):
            return font.name
    return None


def labels_for(concept, lang, font):
    if lang == "hi" and font is None:
        return ROMAN[concept]
    return WORDS[concept][lang]


def lang_data(acts, rows, concept, lang, layer):
    ids = concept_lang_ids(rows, concept, lang)
    X = acts[ids, layer].float()
    y = torch.tensor([rows[i]["value_idx"] for i in ids], device=X.device)
    return X, y, concept_centroids(X, y, len(WORDS[concept][lang]))


def plane(C):
    mu = C.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(C - mu, full_matrices=False)
    score, (i, j) = circular_score(C, n_pcs=min(4, C.shape[0] - 1))
    return Vt[[i, j]], mu, score


def draw(ax, X, y, C, B, mu, words, color, title=None, font=None, show_points=True):
    V = C.shape[0]
    cmap = plt.get_cmap("hsv")
    if show_points:
        points = ((X - mu) @ B.T).cpu()
        for v in range(V):
            on = (y == v).cpu()
            ax.scatter(points[on, 0], points[on, 1], s=9, color=cmap(v / V), alpha=0.35, lw=0)
    centres = ((C - mu) @ B.T).cpu()
    loop = torch.cat([centres, centres[:1]])
    ax.plot(loop[:, 0], loop[:, 1], "-", color=color, lw=1.3, alpha=0.8)
    for v in range(V):
        cx, cy = centres[v, 0], centres[v, 1]
        ax.scatter(cx, cy, s=45, color=cmap(v / V), edgecolor="k", lw=0.6, zorder=3)
        ax.annotate(
            words[v],
            (cx, cy),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
            fontname=font if font else None,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", "datalim")
    if title:
        ax.set_title(title, fontsize=8)


def own_plane_figure(acts, rows, concept, langs, layers, font, tag, out):
    fig, axes = plt.subplots(
        len(langs), len(layers), figsize=(2.9 * len(layers), 2.9 * len(langs)), squeeze=False
    )
    for li, lang in enumerate(langs):
        for ci, layer in enumerate(layers):
            X, y, C = lang_data(acts, rows, concept, lang, layer)
            B, mu, score = plane(C)
            draw(
                axes[li][ci],
                X,
                y,
                C,
                B,
                mu,
                labels_for(concept, lang, font),
                LANG_COLORS[lang],
                f"{LANG_NAMES[lang]}  L{layer}  circle {score:.2f}",
                font if lang == "hi" else None,
            )
    fig.suptitle(f"{tag}: {concept} circle of each language in its own plane", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"{concept}_own_plane.png", dpi=150)
    plt.close(fig)


def english_plane_figure(acts, rows, concept, langs, layers, font, tag, out):
    fig, axes = plt.subplots(1, len(layers), figsize=(3.6 * len(layers), 3.8), squeeze=False)
    for ci, layer in enumerate(layers):
        _, _, C_en = lang_data(acts, rows, concept, "en", layer)
        B, _, _ = plane(C_en)
        ax = axes[0][ci]
        for lang in langs:
            X, y, C = lang_data(acts, rows, concept, lang, layer)
            mu = C.mean(0, keepdim=True)
            if lang in ("en", "hi"):
                words = labels_for(concept, lang, font)
            else:
                words = [""] * C.shape[0]
            draw(
                ax,
                X,
                y,
                C,
                B,
                mu,
                words,
                LANG_COLORS[lang],
                None,
                font if lang == "hi" else None,
                show_points=False,
            )
        ax.set_title(f"L{layer}: all languages on the English plane", fontsize=8)
    handles = [plt.Line2D([], [], color=LANG_COLORS[x], label=LANG_NAMES[x]) for x in langs]
    fig.legend(handles=handles, loc="lower center", ncol=len(langs), fontsize=8)
    fig.suptitle(f"{tag}: {concept}, shared-subspace view", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / f"{concept}_english_plane.png", dpi=150)
    plt.close(fig)


def depth_figures(acts, rows, concept, langs, depth, n_panels, font, tag, out):
    layers = sorted({round(i * (depth - 1) / (n_panels - 1)) for i in range(n_panels)})
    for lang in langs:
        fig, axes = plt.subplots(1, len(layers), figsize=(2.4 * len(layers), 2.7), squeeze=False)
        for ci, layer in enumerate(layers):
            X, y, C = lang_data(acts, rows, concept, lang, layer)
            B, mu, score = plane(C)
            draw(
                axes[0][ci],
                X,
                y,
                C,
                B,
                mu,
                labels_for(concept, lang, font),
                LANG_COLORS[lang],
                f"L{layer} ({100 * layer / (depth - 1):.0f}%)  {score:.2f}",
                font if lang == "hi" else None,
            )
        fig.suptitle(f"{tag}: {LANG_NAMES[lang]} {concept} across depth", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{concept}_depth_{lang}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--tag", default="gemma2")
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 6, 13, 20])
    parser.add_argument("--langs", nargs="+", default=languages.LANGS)
    parser.add_argument("--depth_layers", type=int, default=8)
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = cfg["device"]
    model, tok = load_model(cfg)
    depth = n_layers(model)
    layers = [layer for layer in args.layers if 0 <= layer < depth]
    rows = [r for c in CALENDAR_CONCEPTS for r in sentence_rows(c, args.langs)]
    acts = check_finite(all_layer_states(model, tok, rows, device))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    font = devanagari_font()
    if "hi" in args.langs:
        print(f"Devanagari font: {font or 'none found -> Hindi labels romanised'}")
    out = resolve_path(cfg, "results") / "figures" / f"circles_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    for concept in CALENDAR_CONCEPTS:
        own_plane_figure(acts, rows, concept, args.langs, layers, font, args.tag, out)
        english_plane_figure(acts, rows, concept, args.langs, layers, font, args.tag, out)
        depth_figures(
            acts, rows, concept, args.langs, depth, args.depth_layers, font, args.tag, out
        )
    print(f"wrote circle figures to {out}")


if __name__ == "__main__":
    main()

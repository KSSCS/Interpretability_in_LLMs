import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from manifolds import languages
from manifolds.block_sae import load_featurizer
from manifolds.config import load_config, peak_memory, resolve_path, set_seed, write_csv
from manifolds.gemma_scope import GemmaScope2SAE, GemmaScopeSAE, scope2_repo_for
from manifolds.geometry import centroid_subspace, circular_score, concept_centroids
from manifolds.languages import (
    CALENDAR_CONCEPTS,
    WORDS,
    concept_lang_ids,
    prompt_rows,
    sentence_rows,
)
from manifolds.model import load_model, n_layers
from manifolds.patch_ops import concept_states
from manifolds.scoring import AnswerScorer, all_layer_states, check_finite
from manifolds.steer_ops import path_metrics, periodic_spline, value_atoms
from manifolds.torch_fit import logistic_acc

CONCEPTS = CALENDAR_CONCEPTS
SHIFTS = {"weekday": [2, 3, 4], "month": [3, 5, 7]}
MATRIX_CONDITIONS = ["full", "subspace_base_lang"]


def task_check(scorer, langs, results):
    out = []
    print("\n== 0. task check (unpatched accuracy over the language's own candidate words)")
    for concept in CONCEPTS:
        for lang in langs:
            prompts = prompt_rows(concept, lang)
            words = WORDS[concept][lang]
            scores = scorer.score(prompts, [words] * len(prompts))
            answers = torch.tensor([q["answer_idx"] for q in prompts])
            acc = float((scores.argmax(1).cpu() == answers).float().mean())
            first = [scorer.word_ids(w)[0] for w in words]
            last = [scorer.word_ids(w)[-1] for w in words]
            n_tokens = [len(scorer.word_ids(w)) for w in words]
            out.append(
                dict(
                    concept=concept,
                    lang=lang,
                    accuracy=acc,
                    chance=1 / len(words),
                    first_token_unique=len(set(first)) == len(first),
                    last_token_unique=len(set(last)) == len(last),
                    mean_tokens_per_word=sum(n_tokens) / len(n_tokens),
                )
            )
            flag = "" if acc >= 0.5 else "  (below 0.5)"
            print(
                f"  {concept:8s} {lang}: accuracy {acc:.2f} | "
                f"tokens/word {sum(n_tokens) / len(n_tokens):.1f}"
                f" | distinct last tokens {len(set(last))}/{len(words)}{flag}"
            )
            if max(n_tokens) > 1:
                pieces = [
                    "|".join(scorer.tok.convert_ids_to_tokens(scorer.word_ids(w)))
                    for w in words[:3]
                ]
                print(f"           split e.g. {'  '.join(pieces)}")
    write_csv(results / "task_check.csv", out)
    return {(r["concept"], r["lang"]): r["accuracy"] for r in out}


def geometry_row(concept, layer, lang, X, Xc, centroids, y, is_train, U, U2, V, device):
    circle, _ = circular_score(centroids[lang])
    train, test = is_train[lang], ~is_train[lang]
    within = logistic_acc(X[lang][train], y[lang][train], X[lang][test], y[lang][test])
    row = dict(concept=concept, layer=layer, lang=lang, circle=circle, probe_within=within)
    if lang == "en":
        return row
    row["probe_en_to_x_raw"] = logistic_acc(X["en"], y["en"], X[lang], y[lang])
    row["probe_en_to_x_centered"] = logistic_acc(Xc["en"], y["en"], Xc[lang], y[lang])
    row["subspace_overlap"] = float((U["en"] @ U[lang].T).pow(2).sum() / (V - 1))
    row["plane_overlap"] = float((U2["en"] @ U2[lang].T).pow(2).sum() / 2)
    sim = F.normalize(centroids[lang], dim=-1) @ F.normalize(centroids["en"], dim=-1).T
    match = sim.argmax(1) == torch.arange(V, device=device)
    row["centroid_match"] = float(match.float().mean())
    return row


def plot_geometry(out, langs, results):
    titles = [
        "EN-trained probe -> X (centred)",
        "subspace overlap with EN",
        "same value -> same point (centroid match)",
    ]
    keys = ["probe_en_to_x_centered", "subspace_overlap", "centroid_match"]
    for concept in CONCEPTS:
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        for lang in langs[1:]:
            picked = [r for r in out if r["concept"] == concept and r["lang"] == lang]
            layers = [r["layer"] for r in picked]
            for axis, key in zip(ax, keys):
                axis.plot(layers, [r[key] for r in picked], marker="o", ms=3, label=lang)
        for axis, title in zip(ax, titles):
            axis.set_title(title, fontsize=10)
            axis.set_xlabel("layer")
            axis.set_ylim(0, 1.02)
            axis.axhline(1 / len(WORDS[concept]["en"]), ls=":", c="gray")
            axis.legend(fontsize=8)
        fig.suptitle(concept)
        fig.tight_layout()
        fig.savefig(results / f"geometry_{concept}.png", dpi=130)
        plt.close(fig)


def geometry(acts, rows, langs, results, device):
    print("\n== 1. geometry across layers")
    out = []
    for concept in CONCEPTS:
        V = len(WORDS[concept]["en"])
        ids = {lang: concept_lang_ids(rows, concept, lang) for lang in langs}
        y = {
            lang: torch.tensor([rows[i]["value_idx"] for i in ids[lang]], device=device)
            for lang in langs
        }
        is_train = {
            lang: torch.tensor([rows[i]["split"] == "train" for i in ids[lang]], device=device)
            for lang in langs
        }
        for layer in range(acts.shape[1]):
            X = {lang: acts[ids[lang], layer].float() for lang in langs}
            Xc = {lang: X[lang] - X[lang].mean(0, keepdim=True) for lang in langs}
            centroids = {
                lang: torch.stack([Xc[lang][y[lang] == v].mean(0) for v in range(V)])
                for lang in langs
            }
            U = {lang: centroid_subspace(centroids[lang], V - 1) for lang in langs}
            U2 = {lang: centroid_subspace(centroids[lang], 2) for lang in langs}
            for lang in langs:
                out.append(
                    geometry_row(
                        concept, layer, lang, X, Xc, centroids, y, is_train, U, U2, V, device
                    )
                )
        best = max(
            (r for r in out if r["concept"] == concept and r["lang"] != "en"),
            key=lambda r: r["probe_en_to_x_centered"],
        )
        print(
            f"  {concept}: best EN->X centred probe transfer {best['probe_en_to_x_centered']:.2f} "
            f"({best['lang']}, layer {best['layer']}); chance {1 / V:.2f}"
        )
    write_csv(results / "geometry_layers.csv", out)
    plot_geometry(out, langs, results)
    return out


def centroids_at(acts, rows, concept, lang, layer, device):
    ids = concept_lang_ids(rows, concept, lang)
    X = acts[ids, layer].float()
    y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
    return concept_centroids(X, y, len(WORDS[concept][lang]))


def candidate_words(concept, base_lang, source_lang):
    words, word_value, word_lang = [], [], []
    for lang in [base_lang] if base_lang == source_lang else [base_lang, source_lang]:
        for v, word in enumerate(WORDS[concept][lang]):
            if word in words:
                word_lang[words.index(word)] = "both"
                continue
            words.append(word)
            word_value.append(v)
            word_lang.append(lang)
    return words, torch.tensor(word_value), word_lang


def shifted_pairs(concept, prompts, states, base_lang, source_lang, V):
    base, source_value, base_h, source_h = [], [], [], []
    for i, q in enumerate(prompts[base_lang]):
        for shift in SHIFTS[concept]:
            value = (q["value_idx"] + shift) % V
            j = next(
                k
                for k, r in enumerate(prompts[source_lang])
                if r["value_idx"] == value and r["template"] == q["template"]
            )
            base.append(q)
            source_value.append(value)
            base_h.append(states[base_lang][i])
            source_h.append(states[source_lang][j])
    return base, torch.tensor(source_value), torch.stack(base_h), torch.stack(source_h)


def flip_matrix(out, concept, layer, condition, langs):
    def flip(base_lang, source_lang):
        return next(
            r["value_flip"]
            for r in out
            if r["concept"] == concept
            and r["layer"] == layer
            and r["base_lang"] == base_lang
            and r["source_lang"] == source_lang
            and r["condition"] == condition
        )

    return [[flip(a, b) for b in langs] for a in langs]


def plot_patching(out, langs, layers, results):
    for concept in CONCEPTS:
        fig, axes = plt.subplots(len(layers), 2, figsize=(8, 3.6 * len(layers)), squeeze=False)
        for li, layer in enumerate(layers):
            for ci, condition in enumerate(MATRIX_CONDITIONS):
                matrix = flip_matrix(out, concept, layer, condition, langs)
                ax = axes[li][ci]
                ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
                for a in range(len(langs)):
                    for b in range(len(langs)):
                        label = f"{matrix[a][b]:.2f}"
                        ax.text(b, a, label, ha="center", va="center", color="w", fontsize=8)
                ax.set_xticks(range(len(langs)), langs)
                ax.set_yticks(range(len(langs)), langs)
                ax.set_xlabel("source language")
                ax.set_ylabel("base language")
                ax.set_title(f"{concept} L{layer}: {condition}", fontsize=9)
        fig.tight_layout()
        fig.savefig(results / f"patching_{concept}.png", dpi=130)
        plt.close(fig)


def patch_pair(scorer, concept, layer, prompts, states, U, base_lang, source_lang, V):
    words, word_value, word_lang = candidate_words(concept, base_lang, source_lang)
    base, source_value, base_h, source_h = shifted_pairs(
        concept, prompts, states, base_lang, source_lang, V
    )
    conditions = {
        "full": source_h,
        "subspace_base_lang": base_h + (source_h - base_h) @ U[base_lang].T @ U[base_lang],
        "subspace_source_lang": base_h + (source_h - base_h) @ U[source_lang].T @ U[source_lang],
    }
    out = []
    for name, h_new in conditions.items():
        scores = scorer.score(base, [words] * len(base), layer=layer, edit=h_new, mode="set").cpu()
        pred = scores.argmax(1)
        flip = (word_value[pred] == (source_value + 1) % V).float().mean()
        if base_lang != source_lang:
            switch = torch.tensor([word_lang[k] == source_lang for k in pred.tolist()])
            switch = switch.float().mean()
        else:
            switch = torch.tensor(0.0)
        out.append(
            dict(
                concept=concept,
                layer=layer,
                base_lang=base_lang,
                source_lang=source_lang,
                condition=name,
                value_flip=float(flip),
                lang_switch=float(switch),
                n=len(base),
            )
        )
    return out


def patching(model, tok, scorer, acts, rows, langs, layers, results, device):
    print("\n== 2. cross-lingual patching")
    out = []
    for concept in CONCEPTS:
        for layer in layers:
            prompts = {lang: prompt_rows(concept, lang) for lang in langs}
            states = {
                lang: concept_states(model, tok, prompts[lang], layer, device) for lang in langs
            }
            centroids = {
                lang: centroids_at(acts, rows, concept, lang, layer, device) for lang in langs
            }
            V = len(WORDS[concept]["en"])
            U = {lang: centroid_subspace(centroids[lang], V - 1) for lang in langs}
            for base_lang in langs:
                for source_lang in langs:
                    out += patch_pair(
                        scorer, concept, layer, prompts, states, U, base_lang, source_lang, V
                    )
            for condition in MATRIX_CONDITIONS:
                matrix = flip_matrix(out, concept, layer, condition, langs)
                print(
                    f"  {concept} L{layer} {condition:18s} value_flip (rows=base lang, "
                    f"cols=source lang {' '.join(langs)}):"
                )
                for lang, values in zip(langs, matrix):
                    print(f"     {lang}: " + " ".join(f"{x:.2f}" for x in values))
    write_csv(results / "patching.csv", out)
    plot_patching(out, langs, layers, results)
    return out


def steering(scorer, acts, rows, langs, layers, results, device, n_t=7):
    print("\n== 3. cross-lingual steering (spline fitted on language F, applied to language T)")
    out = []
    ts = torch.linspace(0, 1, n_t, device=device)
    for concept in CONCEPTS:
        V = len(WORDS[concept]["en"])
        shift = (V - 1) // 2
        for layer in layers:
            splines = {
                lang: periodic_spline(
                    centroids_at(acts, rows, concept, lang, layer, device), min(4, V - 1)
                )
                for lang in langs
            }
            for target in langs:
                prompts = prompt_rows(concept, target)
                src = torch.tensor([q["value_idx"] for q in prompts], device=device)
                tgt = (src + shift) % V
                words = [WORDS[concept][target]] * len(prompts)
                for fitted in [target] if target == "en" else [target, "en"]:
                    curve = splines[fitted]
                    probs = torch.zeros(len(prompts), n_t, V, device=device)
                    for ti, t in enumerate(ts):
                        delta = curve(src.float() + t * shift) - curve(src.float())
                        scores = scorer.score(prompts, words, layer=layer, edit=delta, mode="add")
                        probs[:, ti] = torch.softmax(scores, -1)
                    m = path_metrics(probs, src, tgt, V, shift)
                    out.append(
                        dict(
                            concept=concept,
                            layer=layer,
                            target_lang=target,
                            spline_from=fitted,
                            success=m["success"],
                            intermediate_coverage=m["intermediate_coverage"],
                            monotonic=m["monotonic"],
                        )
                    )
                    print(
                        f"  {concept} L{layer} {target} <- spline({fitted}): "
                        f"success {m['success']:.2f} coverage {m['intermediate_coverage']:.2f} "
                        f"monotonic {m['monotonic']:.2f}"
                    )
    write_csv(results / "steering.csv", out)
    return out


def language_fidelity(feat, acts, rows, layer, langs):
    out, labels = [], []
    for lang in langs:
        ids = [i for i, r in enumerate(rows) if r["lang"] == lang]
        x = feat.prep(acts[ids, layer].float())
        z, mask = feat.encode(x)
        x_hat = feat.decode(z)
        fvu = float((x_hat - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum())
        labels.append(f"{lang} {fvu:.2f}")
        l0 = float(mask.float().sum(1).mean())
        out.append(dict(sae=feat.name, layer=layer, lang=lang, fvu=fvu, l0=l0))
    print(f"  [fidelity] {feat.name}: FVU by language  " + " | ".join(labels))
    return out


def concept_atoms(feat, acts, rows, layer, concept, langs, bases, device):
    V = len(WORDS[concept]["en"])
    rate, centred = {}, {}
    for lang in langs:
        ids = concept_lang_ids(rows, concept, lang)
        y = torch.tensor([rows[i]["value_idx"] for i in ids], device=device)
        x = feat.prep(acts[ids, layer].float())
        _, mask = feat.encode(x)
        rate[lang] = torch.stack([mask[y == v].float().mean(0) for v in range(V)])
        C = concept_centroids(x, y, V)
        centred[lang] = C - C.mean(0, keepdim=True)

    en_atoms = value_atoms(rate["en"], V)
    Q_en, _ = torch.linalg.qr(bases[en_atoms, 0].T)
    out = []
    for lang in langs:
        own_atoms = value_atoms(rate[lang], V)
        same = rate[lang][torch.arange(V), en_atoms]
        other = torch.stack(
            [
                torch.cat([rate[lang][:v, en_atoms[v]], rate[lang][v + 1 :, en_atoms[v]]]).max()
                for v in range(V)
            ]
        )
        Q_own, _ = torch.linalg.qr(bases[own_atoms, 0].T)
        energy = centred[lang].pow(2).sum()
        row = dict(
            sae=feat.name,
            layer=layer,
            concept=concept,
            lang=lang,
            en_atom_fires_same_value=float(same.mean()),
            en_atom_fires_other_values=float(other.mean()),
            same_atom_as_en=float((own_atoms == en_atoms).float().mean()),
            capture_by_en_atoms=float((centred[lang] @ Q_en).pow(2).sum() / energy),
            capture_by_own_atoms=float((centred[lang] @ Q_own).pow(2).sum() / energy),
        )
        out.append(row)
        print(
            f"  {feat.name[:34]:34s} L{layer} {concept:8s} {lang}: EN atom fires same value "
            f"{row['en_atom_fires_same_value']:.2f} / other {row['en_atom_fires_other_values']:.2f}"
            f" | same atom {row['same_atom_as_en']:.2f} | capture EN-atoms "
            f"{row['capture_by_en_atoms']:.2f} own {row['capture_by_own_atoms']:.2f}"
        )
    return out


@torch.no_grad()
def sae_atoms(acts, rows, saes, langs, results, device):
    print("\n== 4. SAE atoms across languages")
    out, fidelity = [], []
    for layer, feat in saes:
        bases = feat.unit_bases().to(device).float()
        if hasattr(feat, "self_test"):
            fvu, l0 = feat.self_test(acts[:, layer].float())
            flag = "" if fvu < 0.5 else "  (above 0.5)"
            print(f"  [self-test] {feat.name}: FVU {fvu:.3f}, L0 {l0:.0f}{flag}")
        fidelity += language_fidelity(feat, acts, rows, layer, langs)
        for concept in CONCEPTS:
            out += concept_atoms(feat, acts, rows, layer, concept, langs, bases, device)
    write_csv(results / "sae_atoms.csv", out)
    write_csv(results / "sae_fidelity_by_lang.csv", fidelity)
    return out


def load_saes(args, cfg, model, device):
    saes = []
    run_root = resolve_path(cfg, "runs")
    for spec in args.sae:
        layer, name = spec.split(":", 1)
        if not (run_root / name / "model.pt").exists():
            print(f"[skip] SAE run {name} not found")
            continue
        saes.append((int(layer), load_featurizer(run_root / name, device)))
    for spec in args.gemmascope:
        layer, width = spec.split(":", 1)
        saes.append((int(layer), GemmaScopeSAE(int(layer), width, device)))
    if args.gs2:
        repo = args.gs2_repo if args.gs2_repo != "auto" else scope2_repo_for(cfg, model)
        for spec in args.gs2:
            width, l0 = (spec.split(":", 1) + ["medium"])[:2]
            for layer in args.layers:
                try:
                    d = model.config.hidden_size
                    saes.append((layer, GemmaScope2SAE(repo, layer, width, l0, d=d, device=device)))
                except Exception as e:
                    print(f"[skip] Gemma Scope 2 {repo} L{layer} {width}/{l0}: {e}")
    return saes


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 13])
    parser.add_argument("--layers_frac", type=float, nargs="*", default=None)
    parser.add_argument("--out_tag", default="")
    parser.add_argument("--gs2", nargs="*", default=[])
    parser.add_argument("--gs2_repo", default="auto")
    parser.add_argument("--sae", nargs="*", default=[])
    parser.add_argument("--gemmascope", nargs="*", default=[])
    parser.add_argument("--steps", default="0,1,2,3,4")
    parser.add_argument("--langs", nargs="+", default=languages.LANGS)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    langs = list(args.langs)
    if langs[0] != "en" or any(x not in languages.LANGS for x in langs):
        raise SystemExit(f"--langs must start with en and use {languages.LANGS}")
    cfg = load_config(args.config)
    set_seed(args.seed)
    device = cfg["device"]
    stages = set(args.steps.split(","))
    folder = f"xling_{args.out_tag}" if args.out_tag else "xling"
    results = resolve_path(cfg, "results") / folder
    results.mkdir(parents=True, exist_ok=True)
    model, tok = load_model(cfg)
    depth = n_layers(model)
    if args.layers_frac:
        args.layers = sorted({min(depth - 1, int(round(f * depth))) for f in args.layers_frac})
    print(
        f"model {cfg['model_path']} | layers {depth} | d {model.config.hidden_size} | "
        f"study layers {args.layers}"
    )
    scorer = AnswerScorer(model, tok, device)

    print(f"languages: {langs}")
    rows = [r for c in CONCEPTS for r in sentence_rows(c, langs)]
    acts = check_finite(all_layer_states(model, tok, rows, device))
    print(f"sentences: {len(rows)} | activations {tuple(acts.shape)} | {peak_memory(device)}")
    summary = {}
    if "0" in stages:
        accuracy = task_check(scorer, langs, results)
        summary["task_accuracy"] = {f"{c}/{lang}": a for (c, lang), a in accuracy.items()}
    if "1" in stages:
        geometry(acts, rows, langs, results, device)
    if "2" in stages:
        patching(model, tok, scorer, acts, rows, langs, args.layers, results, device)
    if "3" in stages:
        steering(scorer, acts, rows, langs, args.layers, results, device)
    if "4" in stages:
        saes = load_saes(args, cfg, model, device)
        if saes:
            sae_atoms(acts, rows, saes, langs, results, device)
    with open(results / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\ndone. results in {results} | {peak_memory(device)}")


if __name__ == "__main__":
    main()

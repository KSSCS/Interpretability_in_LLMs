import json
from collections import Counter

import torch

from .config import resolve_path
from .languages import WORDS

NAMES = (
    "Alice Bob Carlos Diana Elena Farid Grace Hiro Ivan Julia "
    "Kofi Lena Mateo Nora Omar Priya Quinn Rosa Sam Tara"
).split()
ACTS = "swimming hiking shopping running fishing dancing cycling skating".split()
PLACES = "park garden kitchen street market library yard station".split()
SINGULARS = "cat dog car tree house book bird chair apple horse boat flower key cup shoe lamp"
NOUNS = [(word, word + "s") for word in SINGULARS.split()]

WEEKDAYS = WORDS["weekday"]["en"]
MONTHS = WORDS["month"]["en"]
HUES = "red orange yellow green cyan blue purple magenta".split()

CONCEPTS = {
    "weekday": dict(
        geometry="circle",
        values=WEEKDAYS,
        templates=[
            "Let's meet on {X}.",
            "The shop is closed every {X}.",
            "{NAME} always goes {ACT} on {X}.",
            "I will see you next {X}.",
            "Our meeting was moved to {X} afternoon.",
            "The package should arrive by {X}.",
            "My favorite day of the week is {X}.",
            "The deadline is this {X} at noon.",
            "{NAME} called me last {X} from the {PLACE}.",
            "We usually go {ACT} on {X} mornings.",
            "The concert takes place on {X} night.",
            "Every {X}, {NAME} visits the {PLACE}.",
        ],
    ),
    "month": dict(
        geometry="circle",
        values=MONTHS,
        templates=[
            "{NAME} was born in {X}.",
            "The festival happens every {X}.",
            "It always rains a lot in {X}.",
            "The report is due at the end of {X}.",
            "My favorite month is {X}.",
            "The trip is planned for early {X}.",
            "In {X}, {NAME} started a new job.",
            "We went {ACT} near the {PLACE} in {X}.",
            "The store opened in {X} of that year.",
            "Prices went up again in {X}.",
            "The school year ends in {X}.",
            "Last {X}, {NAME} moved to a new city.",
        ],
    ),
    "year": dict(
        geometry="line",
        values=[str(y) for y in range(1950, 2021)],
        templates=[
            "{NAME} was born in {X}.",
            "The company was founded in {X}.",
            "The film came out in {X}.",
            "The book was first published in {X}.",
            "This photo was taken in {X}.",
            "The house near the {PLACE} was built in {X}.",
            "By {X}, the town had grown a lot.",
            "The law was passed in {X}.",
            "The team won the title in {X}.",
            "In {X}, {NAME} moved abroad.",
        ],
    ),
    "hue": dict(
        geometry="circle",
        values=HUES,
        templates=[
            "{NAME} painted the door {X}.",
            "The car was bright {X}.",
            "She wore {X} shoes to the party.",
            "The walls of the {PLACE} were {X}.",
            "My favorite color is {X}.",
            "He bought {X} paint for the fence.",
            "The flowers in the garden were {X}.",
            "The sign near the {PLACE} was painted {X}.",
            "The logo is mostly {X}.",
            "They chose {X} curtains for the room.",
        ],
    ),
    "number": dict(
        geometry="line",
        values=[str(n) for n in range(1, 101)],
        templates=[
            "There were {X} people at the party.",
            "The box contains {X} apples.",
            "{NAME} scored {X} points in the game.",
            "The book has {X} pages of notes.",
            "We counted {X} birds near the {PLACE}.",
            "The train was {X} minutes late.",
            "The recipe needs {X} grams of sugar.",
            "{NAME} ran {X} laps around the {PLACE}.",
            "The class has {X} students this year.",
            "I waited {X} days for the reply.",
        ],
    ),
    "plural": dict(
        geometry="binary",
        values=["singular", "plural"],
        templates=[
            "I saw the {X} in the {PLACE}.",
            "{NAME} talked about the {X} yesterday.",
            "We found the {X} near the {PLACE}.",
            "The story was about the {X} and the old man.",
            "{NAME} took a photo of the {X}.",
            "Nobody noticed the {X} at first.",
            "They cleaned the {X} before dinner.",
            "I wrote a poem about the {X}.",
            "The kids drew the {X} on paper.",
            "{NAME} pointed at the {X} and smiled.",
        ],
    ),
}


def fill(template, surface, rng):
    text = (
        template.replace("{NAME}", rng.choice(NAMES))
        .replace("{ACT}", rng.choice(ACTS))
        .replace("{PLACE}", rng.choice(PLACES))
    )
    pre, post = text.split("{X}")
    return pre + surface + post, len(pre), len(pre) + len(surface)


def build_rows(bench_cfg, concepts, rng):
    rows = []
    for name in concepts:
        spec = CONCEPTS[name]
        templates = spec["templates"]
        n_test = max(1, round(len(templates) * bench_cfg["test_template_frac"]))
        test_ids = set(range(len(templates) - n_test, len(templates)))
        for vi, value in enumerate(spec["values"]):
            numeric = float(value) if spec["geometry"] == "line" else float(vi)
            for ti, template in enumerate(templates):
                for _ in range(bench_cfg["n_fill"][name]):
                    surface = rng.choice(NOUNS)[vi] if name == "plural" else value
                    text, start, end = fill(template, surface, rng)
                    assert text[start:end] == surface
                    rows.append(
                        dict(
                            concept=name,
                            geometry=spec["geometry"],
                            value_idx=vi,
                            value=value,
                            numeric=numeric,
                            surface=surface,
                            template_id=ti,
                            split="test" if ti in test_ids else "train",
                            text=text,
                            start=start,
                            end=end,
                        )
                    )
    return rows


def write_benchmark(rows, path, concepts):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    counts = Counter((r["concept"], r["split"]) for r in rows)
    print(f"wrote {len(rows)} examples to {path}")
    for c in concepts:
        print(f"  {c:8s} train={counts[(c, 'train')]:5d}  test={counts[(c, 'test')]:5d}")


def load_bench(cfg, device=None):
    path = resolve_path(cfg, "data") / "benchmark_acts.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run run.layer_sweep first")
    bench = torch.load(path, weights_only=False)
    if device is not None:
        bench["acts"] = bench["acts"].to(device)
    return bench


def concept_ids(rows, concept, split=None):
    return [
        i
        for i, r in enumerate(rows)
        if r["concept"] == concept and (split is None or r["split"] == split)
    ]

import torch

from .concepts import CONCEPTS

TASKS = {
    "weekday": dict(
        train=["If today is {X}, then tomorrow is", "The day after {X} is"],
        test=["Today is {X}. Tomorrow will be", "Yesterday was {X}, so today is"],
    ),
    "month": dict(
        train=["The month after {X} is", "If this month is {X}, next month is"],
        test=["After {X} comes", "Last month was {X}, so this month is"],
    ),
}


def concept_values(concept):
    return CONCEPTS[concept]["values"]


def answer_token_ids(tok, concept):
    values = concept_values(concept)
    ids = [tok(" " + v, add_special_tokens=False)["input_ids"][0] for v in values]
    if len(set(ids)) != len(ids):
        clashes = [v for v, i in zip(values, ids) if ids.count(i) > 1]
        raise ValueError(f"{concept}: answers share a first token: {clashes}")
    return torch.tensor(ids)


def build_prompts(concept, split):
    values = concept_values(concept)
    V = len(values)
    prompts = []
    for ti, template in enumerate(TASKS[concept][split]):
        pre, post = template.split("{X}")
        for vi, value in enumerate(values):
            prompts.append(
                dict(
                    text=pre + value + post,
                    start=len(pre),
                    end=len(pre) + len(value),
                    value_idx=vi,
                    answer_idx=(vi + 1) % V,
                    template=ti,
                )
            )
    return prompts

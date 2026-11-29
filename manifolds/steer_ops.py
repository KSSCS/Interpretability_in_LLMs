import torch

from .geometry import centroid_subspace
from .model import ResidualPatch
from .patch_ops import encode_prompts
from .torch_fit import PeriodicSpline


@torch.no_grad()
def answer_probs(model, tok, prompts, layer, deltas, answer_ids, device, batch=256):
    out = []
    answer_ids = answer_ids.to(device)
    for i in range(0, len(prompts), batch):
        chunk = prompts[i : i + batch]
        enc, idx = encode_prompts(tok, chunk, device)
        rows = torch.arange(len(chunk), device=device)
        delta = deltas[i : i + batch].to(device)

        def shift(h):
            h = h.clone()
            h[rows, idx] += delta.to(h.dtype)
            return h

        with ResidualPatch(model, layer, shift):
            logits = model(**enc, use_cache=False).logits
        last = enc["attention_mask"].sum(1) - 1
        out.append(torch.softmax(logits[rows, last].float(), -1)[:, answer_ids])
    return torch.cat(out)


def periodic_spline(C, r):
    mu = C.mean(0)
    U = centroid_subspace(C, r)
    spline = PeriodicSpline((C - mu) @ U.t())

    def curve(theta):
        return mu + spline(theta) @ U

    return curve


def path_metrics(P, src, tgt, V, shift):
    n = P.shape[0]
    top = P.argmax(-1)
    start = (src + 1) % V
    progress = (top - start[:, None]) % V
    final_ok = top[:, -1] == (tgt + 1) % V
    steps = torch.arange(1, shift, device=P.device)
    between = (start[:, None] + steps[None]) % V
    if between.shape[1]:
        hit = (top[:, 1:-1, None] == between[:, None, :]).any(1).float()
        coverage = hit.mean(1)
    else:
        coverage = torch.ones(n, device=P.device)
    capped = progress.clamp(max=shift + 1)
    monotonic = (capped[:, 1:] >= capped[:, :-1]).float().mean(1)
    p_target = P[torch.arange(n, device=P.device), -1, (tgt + 1) % V].mean()
    mass = P.sum(-1)
    return dict(
        success=float(final_ok.float().mean()),
        p_target_t1=float(p_target),
        intermediate_coverage=float(coverage.mean()),
        monotonic=float(monotonic.mean()),
        concept_mass=float(mass.mean()),
        concept_mass_min_t=float(mass.mean(0).min()),
    )


def value_atoms(rate, V):
    best_other = torch.stack([torch.cat([rate[:v], rate[v + 1 :]]).max(0).values for v in range(V)])
    return (rate - best_other).argmax(-1)

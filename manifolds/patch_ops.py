import numpy as np
import torch

from .act_buffer import shard_files
from .model import ResidualPatch, ResidualRecorder, encode_with_spans


def make_pairs(prompts):
    pairs = []
    for i, base in enumerate(prompts):
        for j, source in enumerate(prompts):
            if base["template"] == source["template"] and base["value_idx"] != source["value_idx"]:
                pairs.append((i, j))
    return pairs


def encode_prompts(tok, prompts, device):
    return encode_with_spans(
        tok,
        [q["text"] for q in prompts],
        [q["start"] for q in prompts],
        [q["end"] for q in prompts],
        device,
    )


@torch.no_grad()
def concept_states(model, tok, prompts, layer, device):
    recorder = ResidualRecorder(model, [layer], stop_after=True)
    enc, idx = encode_prompts(tok, prompts, device)
    h = recorder.run(enc["input_ids"], enc["attention_mask"])[layer]
    recorder.remove()
    return h[torch.arange(len(prompts), device=device), idx].float()


def patched_logits(model, tok, prompts, layer, h_new, device, grad=False):
    enc, idx = encode_prompts(tok, prompts, device)
    rows = torch.arange(len(prompts), device=device)

    def replace(h):
        h = h.clone()
        h[rows, idx] = h_new.to(h.dtype)
        return h

    with torch.set_grad_enabled(grad), ResidualPatch(model, layer, replace):
        logits = model(**enc, use_cache=False).logits
    return logits[rows, enc["attention_mask"].sum(1) - 1].float()


def logit_diff(logits, answer_ids, source_answer, base_answer):
    answers = answer_ids.to(logits.device)
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, answers[source_answer]] - logits[rows, answers[base_answer]]


def pair_answers(prompts, batch_pairs):
    source = torch.tensor([prompts[j]["answer_idx"] for _, j in batch_pairs])
    base = torch.tensor([prompts[i]["answer_idx"] for i, _ in batch_pairs])
    return source, base


def patched_logit_diffs(model, tok, prompts, pairs, layer, h_new, answer_ids, device, batch=256):
    diffs, flips = [], []
    for k in range(0, len(pairs), batch):
        batch_pairs = pairs[k : k + batch]
        base_prompts = [prompts[i] for i, _ in batch_pairs]
        logits = patched_logits(model, tok, base_prompts, layer, h_new[k : k + batch], device)
        source_answer, base_answer = pair_answers(prompts, batch_pairs)
        diffs.append(logit_diff(logits, answer_ids, source_answer, base_answer))
        top = logits[:, answer_ids.to(device)].argmax(-1)
        flips.append((top == source_answer.to(device)).float())
    return torch.cat(diffs), torch.cat(flips)


def train_das(
    model,
    tok,
    prompts,
    pairs,
    base_h,
    source_h,
    layer,
    answer_ids,
    device,
    basis_in=None,
    basis_out=None,
    steps=150,
    lr=0.05,
    batch=64,
    seed=0,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dim = basis_in.shape[0] if basis_in is not None else base_h.shape[1]
    w = torch.randn(dim, generator=gen).to(device).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)

    def direction(w):
        u = w @ basis_in if basis_in is not None else w
        if basis_out is not None:
            u = u - (basis_out @ u) @ basis_out
        return u / u.norm()

    for _ in range(steps):
        picked = torch.randint(len(pairs), (min(batch, len(pairs)),), generator=gen)
        batch_pairs = [pairs[i] for i in picked]
        u = direction(w)
        base, source = base_h[picked], source_h[picked]
        h_new = base + ((source - base) @ u)[:, None] * u[None]
        base_prompts = [prompts[i] for i, _ in batch_pairs]
        logits = patched_logits(model, tok, base_prompts, layer, h_new, device, grad=True)
        source_answer, base_answer = pair_answers(prompts, batch_pairs)
        loss = -logit_diff(logits, answer_ids, source_answer, base_answer).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return direction(w).detach()


@torch.no_grad()
def activation_cov_eig(act_dir, device, max_tokens=2_000_000):
    second, first, n = None, None, 0
    for f in shard_files(act_dir / "train"):
        acts = torch.from_numpy(np.load(f)[: max_tokens - n])
        for i in range(0, acts.shape[0], 100_000):
            X = acts[i : i + 100_000].to(device).double()
            second = X.T @ X if second is None else second + X.T @ X
            first = X.sum(0) if first is None else first + X.sum(0)
            n += X.shape[0]
            del X
        if n >= max_tokens:
            break
    mu = first / n
    cov = second / n - torch.outer(mu, mu)
    evals, evecs = torch.linalg.eigh(cov)
    return evals.float(), evecs.float()


class PairPatcher:
    def __init__(self, model, tok, prompts, layer, answer_ids, device):
        self.model, self.tok, self.prompts = model, tok, prompts
        self.layer, self.answer_ids, self.device = layer, answer_ids, device
        self.pairs = make_pairs(prompts)
        self.h = concept_states(model, tok, prompts, layer, device)
        self.base_h = self.h[[i for i, _ in self.pairs]]
        self.source_h = self.h[[j for _, j in self.pairs]]

    def score(self, h_new):
        return patched_logit_diffs(
            self.model,
            self.tok,
            self.prompts,
            self.pairs,
            self.layer,
            h_new,
            self.answer_ids,
            self.device,
        )

    def through(self, U):
        return self.score(self.base_h + (self.source_h - self.base_h) @ U.T @ U)

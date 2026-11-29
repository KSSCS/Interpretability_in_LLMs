import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import ResidualPatch, ResidualRecorder, encode_with_spans, n_layers


@torch.no_grad()
def all_layer_states(model, tok, rows, device, batch=64, dtype=torch.float32, progress=False):
    depth, d = n_layers(model), model.config.hidden_size
    recorder = ResidualRecorder(model, list(range(depth)), stop_after=False)
    acts = torch.empty(len(rows), depth, d, dtype=dtype, device=device)
    starts = range(0, len(rows), batch)
    for i in tqdm(starts, desc="benchmark activations") if progress else starts:
        chunk = rows[i : i + batch]
        enc, idx = encode_with_spans(
            tok,
            [r["text"] for r in chunk],
            [r["start"] for r in chunk],
            [r["end"] for r in chunk],
            device,
        )
        store = recorder.run(enc["input_ids"], enc["attention_mask"])
        positions = torch.arange(len(chunk), device=device)
        for layer in range(depth):
            acts[i : i + len(chunk), layer] = store[layer][positions, idx].to(dtype)
    recorder.remove()
    return acts


def check_finite(acts):
    bad = (~torch.isfinite(acts)).sum().item()
    print(f"activation check: max |h| {acts.abs().max().item():.0f} | non-finite values {bad}")
    if bad:
        raise RuntimeError("non-finite activations from the model (check model_dtype)")
    return acts


class AnswerScorer:
    def __init__(self, model, tok, device, batch=128):
        self.model, self.tok, self.device, self.batch = model, tok, device, batch
        self._ids = {}

    def word_ids(self, word):
        if word not in self._ids:
            self._ids[word] = self.tok(" " + word, add_special_tokens=False)["input_ids"]
        return self._ids[word]

    def _sequences(self, prompts, candidates):
        prompt_ids = [self.tok(q["text"])["input_ids"] for q in prompts]
        seqs = []
        for i, (ids, words) in enumerate(zip(prompt_ids, candidates)):
            for j, word in enumerate(words):
                answer = self.word_ids(word)
                seqs.append((i, j, ids + answer, len(ids), answer))
        return seqs

    def _logits(self, chunk, positions, layer, edit, mode):
        device = self.device
        width = max(len(s[2]) for s in chunk)
        ids = torch.full((len(chunk), width), self.tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for r, seq in enumerate(chunk):
            ids[r, : len(seq[2])] = torch.tensor(seq[2])
            mask[r, : len(seq[2])] = 1
        ids, mask = ids.to(device), mask.to(device)
        if edit is None:
            return self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        prompt_index = torch.tensor([s[0] for s in chunk], device=device)
        pos = positions.to(device)[prompt_index]
        rows = torch.arange(len(chunk), device=device)
        values = edit.to(device)[prompt_index]

        def apply(h):
            h = h.clone()
            if mode == "set":
                h[rows, pos] = values.to(h.dtype)
            else:
                h[rows, pos] += values.to(h.dtype)
            return h

        with ResidualPatch(self.model, layer, apply):
            return self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits

    @torch.no_grad()
    def score(self, prompts, candidates, layer=None, edit=None, mode="set"):
        device = self.device
        _, positions = encode_with_spans(
            self.tok,
            [q["text"] for q in prompts],
            [q["start"] for q in prompts],
            [q["end"] for q in prompts],
        )
        seqs = self._sequences(prompts, candidates)
        out = torch.full((len(prompts), len(candidates[0])), -1e9, device=device)
        for k in range(0, len(seqs), self.batch):
            chunk = seqs[k : k + self.batch]
            logits = self._logits(chunk, positions, layer, edit, mode)
            for r, (i, j, _, n_prompt, answer) in enumerate(chunk):
                logp = F.log_softmax(
                    logits[r, n_prompt - 1 : n_prompt - 1 + len(answer)].float(), -1
                )
                picked = logp[
                    torch.arange(len(answer), device=device), torch.tensor(answer, device=device)
                ]
                out[i, j] = picked.sum()
        return out

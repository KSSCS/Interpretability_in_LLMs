from pathlib import Path

import torch


def dtype_kwargs(dtype):
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = cfg["model_path"]
    if not Path(path, "config.json").exists():
        raise FileNotFoundError(
            f"no config.json in {path}; set model_path in the config or export MODEL_PATH"
        )
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, cfg["model_dtype"])
    if cfg["device"] == "cpu" and dtype == torch.bfloat16:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        path, attn_implementation=cfg.get("attn_implementation", "eager"), **dtype_kwargs(dtype)
    ).to(cfg["device"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if not hasattr(model.config, "hidden_size"):
        model.config.hidden_size = text_decoder(model).config.hidden_size
    return model, tok


def text_decoder(model):
    inner = model.model
    if hasattr(inner, "layers"):
        return inner
    if hasattr(inner, "language_model"):
        return inner.language_model
    raise AttributeError("cannot find decoder layers in this model")


def decoder_layers(model):
    return text_decoder(model).layers


def n_layers(model):
    return len(decoder_layers(model))


class StopForward(Exception):
    pass


def hidden_of(output):
    return output[0] if isinstance(output, tuple) else output


def with_hidden(output, hidden):
    return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden


class ResidualRecorder:
    def __init__(self, model, layers, stop_after=True):
        self.model = model
        self.layers = sorted(layers)
        self.stop_after = stop_after
        self.store = {}
        blocks = decoder_layers(model)
        self.handles = [
            blocks[layer].register_forward_hook(self._hook(layer)) for layer in self.layers
        ]

    def _hook(self, layer):
        def fn(module, inputs, output):
            self.store[layer] = hidden_of(output).detach()
            if self.stop_after and layer == self.layers[-1]:
                raise StopForward

        return fn

    @torch.no_grad()
    def run(self, input_ids, attention_mask=None):
        self.store = {}
        try:
            text_decoder(self.model)(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            )
        except StopForward:
            pass
        return self.store

    def remove(self):
        for handle in self.handles:
            handle.remove()


class ResidualPatch:
    def __init__(self, model, layer, fn):
        self.model, self.layer, self.fn = model, layer, fn

    def __enter__(self):
        def hook(module, inputs, output):
            return with_hidden(output, self.fn(hidden_of(output)))

        self.handle = decoder_layers(self.model)[self.layer].register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def encode_with_spans(tok, texts, starts, ends, device=None):
    enc = tok(list(texts), return_offsets_mapping=True, padding=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")
    s = torch.tensor(list(starts))[:, None]
    e = torch.tensor(list(ends))[:, None]
    valid = (offsets[..., 1] > s) & (offsets[..., 0] < e) & enc["attention_mask"].bool()
    pos = torch.arange(offsets.shape[1]).expand_as(valid)
    idx = torch.where(valid, pos, torch.full_like(pos, -1)).max(1).values
    if (idx <= 0).any():
        bad = [texts[j] for j in torch.nonzero(idx <= 0).flatten().tolist()]
        raise RuntimeError(f"concept token not found for: {bad[:3]}")
    if device is not None:
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        idx = idx.to(device, non_blocking=True)
    return enc, idx

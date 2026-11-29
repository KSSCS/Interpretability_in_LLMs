import re
from pathlib import Path

import numpy as np
import torch

from .config import read_json

REPO = "google/gemma-scope-2b-pt-res"
WEIGHT_SUFFIXES = (".safetensors", ".npz", ".pt", ".pth")
PARAM_ALIASES = {
    "W_enc": ["w_enc", "encoder.weight", "enc.weight", "encoder_weight"],
    "W_dec": ["w_dec", "decoder.weight", "dec.weight", "decoder_weight"],
    "b_enc": ["b_enc", "encoder.bias", "enc.bias", "encoder_bias"],
    "b_dec": ["b_dec", "decoder.bias", "dec.bias", "decoder_bias"],
    "threshold": ["threshold", "thresholds"],
    "log_threshold": ["log_threshold", "log_thresholds"],
}


SCOPE2_SIZES = {640: "270m", 1152: "1b", 2560: "4b", 3840: "12b", 5376: "27b"}


def scope2_repo_for(cfg, model):
    size = SCOPE2_SIZES.get(model.config.hidden_size)
    if size is None:
        raise ValueError(f"unknown Gemma 3 width {model.config.hidden_size}; pass --gs2_repo")
    readme = Path(cfg["model_path"], "README.md")
    text = readme.read_text(errors="ignore").lower() if readme.exists() else ""
    is_it = f"gemma-3-{size}-it" in text and f"gemma-3-{size}-pt" not in text
    repo = f"google/gemma-scope-2-{size}-{'it' if is_it else 'pt'}"
    print(f"[GemmaScope2] using {repo}")
    return repo


def find_variant(layer, width, target_l0=64):
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(REPO)
    pattern = re.compile(rf"^layer_{layer}/width_{width}/average_l0_(\d+)/params\.npz$")
    options = sorted((int(m.group(1)), f) for f in files if (m := pattern.match(f)))
    if not options:
        raise FileNotFoundError(f"no Gemma Scope SAE for layer {layer}, width {width} in {REPO}")
    l0, path = min(options, key=lambda opt: abs(opt[0] - target_l0))
    print(
        f"[GemmaScope] layer {layer} width {width}: available L0 {[o[0] for o in options]}, "
        f"using {l0} (closest to {target_l0})"
    )
    return path, l0


class JumpReluSAE:
    def set_weights(self, W_enc, W_dec, b_enc, b_dec, threshold):
        self.W_enc, self.W_dec = W_enc, W_dec
        self.b_enc, self.b_dec, self.threshold = b_enc, b_dec, threshold
        self.G, self.bmax = W_dec.shape[0], 1
        self.sizes = torch.ones(self.G, dtype=torch.long, device=W_dec.device)
        self._bases = (W_dec / W_dec.norm(dim=-1, keepdim=True)).unsqueeze(1)

    def prep(self, x):
        return x.float()

    def unprep(self, x):
        return x

    @torch.no_grad()
    def encode(self, x):
        pre = x @ self.W_enc + self.b_enc
        mask = pre > self.threshold
        z = pre * mask
        return z.unsqueeze(-1), mask

    @torch.no_grad()
    def decode(self, z):
        return z.squeeze(-1) @ self.W_dec + self.b_dec

    def unit_bases(self):
        return self._bases

    @torch.no_grad()
    def block_delta(self, block, dz):
        return dz[:, :1].float() @ self.W_dec[block : block + 1]

    @torch.no_grad()
    def self_test(self, X):
        z, mask = self.encode(X.float())
        x_hat = self.decode(z)
        fvu = float((x_hat - X).pow(2).sum() / (X - X.mean(0)).pow(2).sum())
        return fvu, float(mask.float().sum(1).mean())


class GemmaScopeSAE(JumpReluSAE):
    def __init__(self, layer, width="16k", device="cuda", target_l0=64, local_npz=None):
        if local_npz is None:
            from huggingface_hub import hf_hub_download

            fname, l0 = find_variant(layer, width, target_l0)
            local_npz = hf_hub_download(REPO, fname)
        else:
            l0 = "local"
        params = np.load(local_npz)

        def tensor(key):
            return torch.from_numpy(params[key]).float().to(device)

        self.set_weights(
            tensor("W_enc"), tensor("W_dec"), tensor("b_enc"), tensor("b_dec"), tensor("threshold")
        )
        self.name = f"gemmascope_L{layer}_{width}_l0{l0}"
        print(f"[GemmaScope] loaded {Path(local_npz).name}: G={self.G}")


def load_params(path):
    path = str(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return {k: v.float() for k, v in load_file(path).items()}
    if path.endswith(".npz"):
        arrays = np.load(path)
        return {k: torch.from_numpy(arrays[k]).float() for k in arrays.files}
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.float() for k, v in obj.get("state_dict", obj).items()}


def pick_param(params, name):
    lowered = {k.lower(): k for k in params}
    for alias in PARAM_ALIASES[name]:
        if alias in lowered:
            return params[lowered[alias]]
    return None


def pick_weight_file(names):
    weights = [n for n in names if n.endswith(WEIGHT_SUFFIXES)]
    named_params = [n for n in weights if n.split("/")[-1].startswith("params")]
    if named_params:
        return named_params[0]
    return next((n for n in weights if "example" not in n.split("/")[-1]), None)


def find_hub_folder(files, layer, width, l0, sites):
    preferred = [l0] + [x for x in ("medium", "big", "large", "small") if x != l0]
    for site in sites:
        for tag in preferred:
            folder = f"{site}/layer_{layer}_width_{width}_l0_{tag}"
            if any(x.startswith(folder + "/") for x in files):
                return folder
    return None


def download_scope2(repo, layer, width, l0, sites):
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(repo)
    folder = find_hub_folder(files, layer, width, l0, sites)
    if folder is None:
        found = sorted({x.rsplit("/", 1)[0] for x in files if f"layer_{layer}_" in x})[:20]
        raise FileNotFoundError(f"no {width} SAE for layer {layer} in {repo}; found: {found}")
    inside = [x for x in files if x.startswith(folder + "/")]
    weight_file = pick_weight_file(inside)
    if weight_file is None:
        raise FileNotFoundError(f"no weight file in {folder}: {inside}")
    weight_path = hf_hub_download(repo, weight_file)
    config_file = next((x for x in inside if x.endswith("config.json")), None)
    cfg = read_json(hf_hub_download(repo, config_file)) if config_file else {}
    return weight_path, cfg, folder.split("/")[-1]


def read_local_scope2(local_dir):
    local_dir = Path(local_dir)
    weights = sorted(str(x) for x in local_dir.iterdir() if x.suffix in WEIGHT_SUFFIXES)
    weight_path = pick_weight_file(weights)
    config_path = local_dir / "config.json"
    cfg = read_json(config_path) if config_path.exists() else {}
    return weight_path, cfg, local_dir.name


class GemmaScope2SAE(JumpReluSAE):
    def __init__(
        self,
        repo,
        layer,
        width="16k",
        l0="medium",
        d=None,
        device="cuda",
        sites=("resid_post", "resid_post_all"),
        local_dir=None,
    ):
        width = {"64k": "65k", "256k": "262k"}.get(width, width)
        if local_dir is None:
            weight_path, cfg, tag = download_scope2(repo, layer, width, l0, sites)
        else:
            weight_path, cfg, tag = read_local_scope2(local_dir)
        params = load_params(weight_path)
        shapes = [(k, tuple(v.shape)) for k, v in params.items()]
        print(f"[GemmaScope2] {repo} {tag}: params {shapes}")
        if cfg:
            print(f"[GemmaScope2] config: {cfg}")
        W_enc, W_dec = pick_param(params, "W_enc"), pick_param(params, "W_dec")
        if W_enc is None or W_dec is None:
            raise KeyError(f"could not identify encoder/decoder weights among {list(params)}")
        d = d or min(W_enc.shape)
        if W_enc.shape[0] != d:
            W_enc = W_enc.T
        if W_dec.shape[1] != d:
            W_dec = W_dec.T
        G = W_dec.shape[0]
        b_enc = pick_param(params, "b_enc")
        b_dec = pick_param(params, "b_dec")
        threshold = pick_param(params, "threshold")
        log_threshold = pick_param(params, "log_threshold")
        if threshold is None:
            threshold = log_threshold.exp() if log_threshold is not None else torch.zeros(G)
        self.set_weights(
            W_enc.contiguous().to(device),
            W_dec.contiguous().to(device),
            (b_enc if b_enc is not None else torch.zeros(G)).to(device),
            (b_dec if b_dec is not None else torch.zeros(d)).to(device),
            threshold.to(device),
        )
        self.name = f"gemmascope2_L{layer}_{width}_{tag.split('_l0_')[-1]}"

import contextlib
import csv
import math
import time

import torch

from .block_sae import SELECT_RULES, make_featurizer
from .config import peak_memory, save_json

MODES = ("topk_sae", "vanilla", "grassmann", "grouplasso", "mixed", "anchored")
LOG_COLUMNS = [
    "step",
    "lr",
    "fvu",
    "aux",
    "l0_units",
    "l0_dims",
    "dead_frac",
    "lambda",
    "moves",
    "sec",
]


def scheduled_lr(step, total, train_cfg):
    if step < train_cfg["warmup_steps"]:
        return train_cfg["lr"] * (step + 1) / train_cfg["warmup_steps"]
    decay_start = int(total * (1 - train_cfg["decay_frac"]))
    if step >= decay_start:
        return train_cfg["lr"] * max(0.0, (total - step) / max(1, total - decay_start))
    return train_cfg["lr"]


def parse_spec(text, defaults):
    spec = dict(defaults)
    for pair in filter(None, text.split(",")):
        key, value = pair.split("=", 1)
        spec[key.strip()] = value.strip()
    spec["b"] = int(spec["b"])
    spec["seed"] = int(spec["seed"])
    spec["antilock"] = int(spec["antilock"])
    spec["sizes"] = [int(x) for x in str(spec["sizes"]).replace(",", "-").split("-")]
    spec["select"] = spec["select"] or None
    assert spec["mode"] in MODES, spec
    assert spec["select"] in (None,) + SELECT_RULES, spec
    return spec


def width_tag(total_dims):
    return f"{total_dims // 1024}k" if total_dims % 1024 == 0 else str(total_dims)


def run_name(layer, spec, width=None):
    if spec["mode"] == "mixed":
        sizes = "".join(map(str, spec["sizes"]))
        name = f"L{layer}_mixed{sizes}_{spec['select'] or 'calib_chi'}"
        if spec["antilock"]:
            name += "_al"
    else:
        b = 1 if spec["mode"] == "topk_sae" else spec["b"]
        name = f"L{layer}_{spec['mode']}_b{b}"
        if spec["select"] and spec["mode"] == "vanilla":
            name += f"_{spec['select']}"
    if width:
        name += f"_w{width}"
    return name + f"_s{spec['seed']}"


def apply_size_overrides(train_cfg, total_dims=None, active_dims=None):
    if total_dims:
        train_cfg["total_dims"] = total_dims
        train_cfg["_width_tag"] = width_tag(total_dims)
    if active_dims:
        train_cfg["active_dims"] = active_dims


def amp_context(train_cfg, device):
    if train_cfg.get("amp", "none") == "bf16" and str(device).startswith("cuda"):
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


class TrainingRun:
    def __init__(self, spec, cfg, layer, d, scale, device, total, run_root, meta):
        train_cfg = cfg["train"]
        self.spec, self.train_cfg, self.total = spec, train_cfg, total
        self.device, self.scale, self.layer = device, scale, layer
        self.name = spec.get("name") or run_name(layer, spec, train_cfg.get("_width_tag"))
        self.dir = run_root / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(spec["seed"])
        self.model = make_featurizer(
            d,
            spec["mode"],
            train_cfg["total_dims"],
            train_cfg["active_dims"],
            b=spec["b"],
            sizes=spec["sizes"],
            select=spec["select"],
            dead_steps=train_cfg["dead_steps"],
        ).to(device)
        self.model.calib_warmup = train_cfg.get("calib_warmup", 500)
        fused = str(device).startswith("cuda")
        self.opt = torch.optim.Adam(
            self.model.parameters(), lr=train_cfg["lr"], betas=(0.9, 0.999), fused=fused
        )
        self.lam, self.moves = train_cfg["grouplasso_lambda_init"], 0
        model = self.model
        self.size_weights = model.sizes.float()
        per_size = {s: int(len(i)) for s, i in model.size_groups.items()}
        print(
            f"  {self.name}: G={model.G} sizes={per_size} k={model.k} "
            f"select={model.select_rule} tied={model.tied}"
        )
        save_json(
            dict(spec=spec, cfg=cfg, meta=meta, blocks_per_size=per_size), self.dir / "args.json"
        )
        self.log_file = open(self.dir / "log.csv", "w", newline="")
        self.log = csv.writer(self.log_file)
        self.log.writerow(LOG_COLUMNS)

    def init_from_batch(self, x0):
        with torch.no_grad():
            self.model.b_dec.copy_(x0.mean(0))
            self.model.init_thresholds(x0)

    def adapt_lambda(self, mask):
        model = self.model
        l0 = mask.sum(-1).float().mean().item()
        change = self.train_cfg["grouplasso_adapt"] * (l0 - model.k) / model.k
        self.lam *= math.exp(max(-0.02, min(0.02, change)))
        self.lam = min(max(self.lam, 1e-6), 1.0)

    def antilock_due(self, step):
        every, train_cfg = self.spec["antilock"], self.train_cfg
        decay_start = int(self.total * (1 - train_cfg["decay_frac"]))
        return (
            every and step >= train_cfg["warmup_steps"] and step % every == 0 and step < decay_start
        )

    def step(self, x, step_index, amp_ctx, t0):
        model, train_cfg = self.model, self.train_cfg
        lr = scheduled_lr(step_index, self.total, train_cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        with amp_ctx():
            out = model(x, aux=True)
        var = (x - x.mean(0)).pow(2).sum(-1).mean()
        fvu = (out["x_hat"] - x).pow(2).sum(-1).mean() / var
        loss = fvu
        aux = torch.zeros((), device=self.device)
        if "e_hat" in out:
            residual = (x - out["x_hat"]).detach()
            aux = (out["e_hat"] - residual).pow(2).sum(-1).mean() / var
            loss = loss + train_cfg["aux_coef"] * aux
        if model.select_rule == "grouplasso":
            penalty = (out["z"].norm(dim=-1) * self.size_weights).sum(-1).mean() / var.sqrt()
            loss = loss + self.lam * penalty
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.opt.step()
        model.normalize_decoder()
        model.update_stats(out["pre"].detach(), out["z"].detach(), out["mask"])

        if model.select_rule == "grouplasso" and step_index % 10 == 0:
            self.adapt_lambda(out["mask"])
        if self.antilock_due(step_index):
            self.moves += model.relocate_lines(
                self.opt,
                pr_thresh=train_cfg.get("antilock_pr", 1.25),
                max_moves=train_cfg.get("antilock_max_moves", 256),
            )
        if step_index % train_cfg["log_every"] == 0 or step_index == self.total - 1:
            return self.write_log(step_index, lr, fvu, aux, out["mask"], t0)
        return None

    def write_log(self, step, lr, fvu, aux, mask, t0):
        with torch.no_grad():
            l0 = mask.sum(-1).float().mean().item()
            l0_dims = (mask.float() * self.size_weights).sum(-1).mean().item()
            dead = (self.model.since_fired > self.train_cfg["dead_steps"]).float().mean().item()
        fvu = fvu.item()
        self.log.writerow(
            [
                step,
                lr,
                fvu,
                aux.item(),
                l0,
                l0_dims,
                dead,
                self.lam,
                self.moves,
                round(time.time() - t0),
            ]
        )
        self.log_file.flush()
        return (
            f"{self.name[:34]:34s} fvu {fvu:.4f} | L0 {l0:6.1f} ({l0_dims:5.1f} dims) | "
            f"dead {dead:.3f} | moves {self.moves}"
        )

    def checkpoint(self, step=None, extra_meta=None, directory=None, name=None):
        directory = directory or self.dir
        meta = {
            "scale": self.scale,
            "layer": self.layer,
            "lam": self.lam,
            "name": name or self.name,
            "step": step,
        }
        meta.update(extra_meta or {})
        payload = {
            "state_dict": self.model.state_dict(),
            "config": self.model.config(),
            "meta": meta,
        }
        tmp = directory / "model.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(directory / "model.pt")

    def save(self):
        self.checkpoint(step=self.total)
        self.log_file.close()
        print(f"saved {self.dir / 'model.pt'}")


def profile_steps(runs, loader, amp_ctx, t0, device):
    if str(device).startswith("cuda"):
        sync = torch.cuda.synchronize
    else:

        def sync():
            pass

    times = {r.name: [] for r in runs}
    data_times = []
    for step in range(60):
        sync()
        start = time.time()
        x = next(loader)
        sync()
        data_times.append(time.time() - start)
        for run in runs:
            sync()
            start = time.time()
            run.step(x, step, amp_ctx, t0)
            sync()
            times[run.name].append(time.time() - start)
    total = sum(data_times[20:]) + sum(sum(ts[20:]) for ts in times.values())
    print("\nprofile (mean of steps 20-59):")
    print(f"  data batch            {1e3 * sum(data_times[20:]) / 40:8.1f} ms")
    for name, ts in times.items():
        print(f"  {name[:30]:30s} {1e3 * sum(ts[20:]) / 40:8.1f} ms")
    print(f"  total per step        {1e3 * total / 40:8.1f} ms")
    print(f"  {peak_memory(device)}")


def report_progress(step, total, batch_size, t0, device, messages):
    elapsed = time.time() - t0
    tok_s = (step + 1) * batch_size / max(elapsed, 1e-6)
    eta = (total - step - 1) * elapsed / (step + 1)
    print(
        f"step {step:6d}/{total} | {tok_s / 1e3:6.1f}k tok/s | {elapsed / (step + 1):.3f} s/step"
        f" | ETA {eta / 3600:.1f} h | {peak_memory(device)} | {round(elapsed)}s"
    )
    for message in messages:
        print("   " + message)

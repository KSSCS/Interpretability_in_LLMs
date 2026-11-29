import math

import torch


class ToyWorld:
    def __init__(
        self,
        d=64,
        n_line=24,
        n_circ=12,
        k_active=3,
        line_freq_ratio=1.0,
        noise=0.01,
        seed=0,
        device="cpu",
    ):
        gen = torch.Generator().manual_seed(seed)
        self.d, self.k_active, self.noise = d, k_active, noise
        self.n_line, self.n_circ = n_line, n_circ
        self.device = device
        self.kind = ["line"] * n_line + ["circle"] * n_circ
        self.frames = [
            torch.linalg.qr(torch.randn(d, 1 if k == "line" else 2, generator=gen))[0]
            .t()
            .to(device)
            for k in self.kind
        ]
        weights = torch.tensor([line_freq_ratio if k == "line" else 1.0 for k in self.kind])
        self.logits = (weights / weights.sum()).log().to(device)
        self.n_features = len(self.kind)

    def sample(self, n, keep_contribs=False):
        device = self.device
        u = torch.rand(n, self.n_features, device=device).clamp(1e-9, 1 - 1e-9)
        gumbel = -torch.log(-torch.log(u))
        idx = (self.logits + gumbel).topk(self.k_active, dim=1).indices
        active = torch.zeros(n, self.n_features, dtype=torch.bool, device=device)
        active.scatter_(1, idx, True)
        x = torch.zeros(n, self.d, device=device)
        contribs = []
        for f, (kind, frame) in enumerate(zip(self.kind, self.frames)):
            if kind == "circle":
                angle = torch.rand(n, device=device) * 2 * math.pi
                radius = 0.8 + 0.4 * torch.rand(n, device=device)
                coords = torch.stack([radius * angle.cos(), radius * angle.sin()], 1)
            else:
                coords = (0.2 + 1.3 * torch.rand(n, device=device)).unsqueeze(1)
            part = (coords @ frame) * active[:, f : f + 1]
            x += part
            if keep_contribs:
                contribs.append(part)
        return x + self.noise * torch.randn_like(x), active, contribs


def lr_at(step, steps, lr):
    warmup = min(1.0, (step + 1) / 300)
    decay = 1.0 if step < 0.8 * steps else (steps - step) / (0.2 * steps)
    return lr * warmup * decay


def train_toy(
    model,
    world,
    steps,
    batch_size=1024,
    lr=1e-3,
    aux_coef=1 / 32,
    antilock_every=0,
    antilock_start=1000,
    gl_lambda=1e-3,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x0, _, _ = world.sample(batch_size)
    with torch.no_grad():
        model.b_dec.copy_(x0.mean(0))
        model.init_thresholds(x0)
    moves, lam = 0, gl_lambda
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr)
        x, _, _ = world.sample(batch_size)
        out = model(x, aux=True)
        var = (x - x.mean(0)).pow(2).sum(-1).mean()
        loss = (out["x_hat"] - x).pow(2).sum(-1).mean() / var
        fvu = float(loss.detach())
        if "e_hat" in out:
            residual = (x - out["x_hat"]).detach()
            loss = loss + aux_coef * (out["e_hat"] - residual).pow(2).sum(-1).mean() / var
        if model.select_rule == "grouplasso":
            loss = loss + lam * out["z"].norm(dim=-1).sum(-1).mean() / var.sqrt()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.normalize_decoder()
        model.update_stats(out["pre"].detach(), out["z"].detach(), out["mask"])
        if model.select_rule == "grouplasso":
            l0 = out["mask"].sum(-1).float().mean().item()
            step_size = max(-0.02, min(0.02, 0.01 * (l0 - model.k) / model.k))
            lam = min(max(lam * math.exp(step_size), 1e-6), 1.0)
        in_window = antilock_start <= step < 0.8 * steps
        if antilock_every and in_window and step % antilock_every == 0:
            moves += model.relocate_lines(opt)
    return fvu, moves


def mean(values):
    return sum(values) / max(len(values), 1)


@torch.no_grad()
def assess(model, world, n=8000):
    x, active, contribs = world.sample(n, keep_contribs=True)
    z, mask = model.encode(x)
    fired = mask.float()
    fired_c, fired_sd = fired - fired.mean(0), fired.std(0) + 1e-8
    sizes = model.sizes
    found = []
    for f, kind in enumerate(world.kind):
        on = active[:, f]
        on_f = on.float()
        corr = ((on_f - on_f.mean()) @ fired_c) / (on_f.std() * fired_sd * n + 1e-8)
        target = contribs[f][on]
        best_r2, best_unit = -1.0, -1
        for unit in corr.topk(5).indices.tolist():
            recon = z[on][:, unit, :] @ model.W_dec[unit]
            r2 = 1 - (target - recon).pow(2).sum() / (target - target.mean(0)).pow(2).sum()
            if float(r2) > best_r2:
                best_r2, best_unit = float(r2), unit
        found.append(dict(kind=kind, unit=best_unit, size=int(sizes[best_unit]), r2=best_r2))
    lines = [r for r in found if r["kind"] == "line"]
    circles = [r for r in found if r["kind"] == "circle"]
    line_units = [r["unit"] for r in lines]
    return dict(
        circle_r2=mean([r["r2"] for r in circles]),
        line_r2=mean([r["r2"] for r in lines]),
        line_in_big=mean([r["size"] >= 2 for r in lines]),
        circle_in_1d=mean([r["size"] == 1 for r in circles]),
        line_merge=1 - len(set(line_units)) / max(len(line_units), 1),
    )

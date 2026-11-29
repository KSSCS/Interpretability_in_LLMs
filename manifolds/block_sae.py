from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SELECT_RULES = ("relu_topk", "raw", "sqrt", "calib_z", "calib_chi", "grouplasso", "anchored")


class BlockSAE(nn.Module):
    def __init__(
        self,
        d,
        sizes,
        k,
        select="raw",
        tied=False,
        dead_steps=2000,
        aux_k=None,
        stat_ema=0.999,
        calib_warmup=500,
    ):
        super().__init__()
        assert select in SELECT_RULES, select
        sizes = torch.as_tensor(list(sizes), dtype=torch.long)
        if select == "relu_topk":
            assert int(sizes.max()) == 1, "relu_topk needs every block to have size 1"
        G, bmax = len(sizes), int(sizes.max())
        self.d, self.G, self.bmax, self.k = d, G, bmax, k
        self.select_rule, self.tied = select, tied
        self.dead_steps, self.stat_ema, self.calib_warmup = dead_steps, stat_ema, calib_warmup
        self.aux_k = aux_k or min(G // 2, 4 * k)

        self.register_buffer("sizes", sizes)
        self.register_buffer("dim_mask", (torch.arange(bmax)[None, :] < sizes[:, None]).float())
        W = torch.randn(G, bmax, d) * self.dim_mask[..., None]
        W = W / W.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.W_dec = nn.Parameter(W)
        self.b_dec = nn.Parameter(torch.zeros(d))
        if tied:
            self.log_gamma = nn.Parameter(torch.zeros(()))
        else:
            self.W_enc = nn.Parameter(W.reshape(G * bmax, d).t().clone())
            self.b_enc = nn.Parameter(torch.zeros(G * bmax))
        if select == "grouplasso":
            self.theta_raw = nn.Parameter(torch.full((G,), -2.0))

        self.register_buffer("since_fired", torch.zeros(G, dtype=torch.long))
        self.register_buffer("fire_ema", torch.zeros(G))
        self.register_buffer("norm_mu", torch.zeros(G))
        self.register_buffer("norm_m2", torch.ones(G))
        self.register_buffer("code_cov", torch.zeros(G, bmax, bmax))
        self.register_buffer("n_updates", torch.zeros((), dtype=torch.long))
        self._steps = 0
        self._n_dead = 0
        self.dead_check_every = 50
        if tied:
            self.normalize_decoder()

    @property
    def size_groups(self):
        return {int(s): torch.nonzero(self.sizes == s).flatten() for s in self.sizes.unique()}

    def pre(self, x):
        xc = x - self.b_dec
        if self.tied:
            h = torch.exp(self.log_gamma) * (xc @ self.W_dec.reshape(-1, self.d).t())
        else:
            h = xc @ self.W_enc + self.b_enc
        return h.float().view(-1, self.G, self.bmax) * self.dim_mask

    def scores(self, pre):
        rule = self.select_rule
        if rule in ("relu_topk", "anchored"):
            return F.relu(pre[..., 0])
        norms = pre.norm(dim=-1)
        s = self.sizes.float()
        warming_up = self._steps < self.calib_warmup
        if rule in ("raw", "grouplasso"):
            return norms
        if rule == "sqrt" or (rule.startswith("calib") and warming_up):
            return norms / s.sqrt()
        if rule == "calib_z":
            var = (self.norm_m2 - self.norm_mu**2).clamp_min(1e-6)
            return (norms - self.norm_mu) / var.sqrt()
        if rule == "calib_chi":
            sigma2 = (self.norm_m2 / s).clamp_min(1e-8)
            t = (norms**2 / (s * sigma2)).clamp_min(1e-12)
            c = 2.0 / (9.0 * s)
            return (t.pow(1 / 3) - (1 - c)) / c.sqrt()
        raise ValueError(rule)

    def select(self, pre):
        if self.select_rule == "grouplasso":
            norms = pre.norm(dim=-1)
            theta = F.softplus(self.theta_raw) * self.sizes.float().sqrt()
            shrink = F.relu(1 - theta / (norms + 1e-8))
            return pre * shrink.unsqueeze(-1), shrink > 0
        score = self.scores(pre)
        idx = score.topk(self.k, dim=-1).indices
        mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, idx, True)
        if self.select_rule == "relu_topk":
            mask = mask & (score > 0)
            act = F.relu(pre)
        elif self.select_rule == "anchored":
            mask = mask & (score > 0)
            act = self.anchored_act(pre)
        else:
            act = pre
        return act * mask.unsqueeze(-1), mask

    @staticmethod
    def anchored_act(pre):
        return torch.cat([F.relu(pre[..., :1]), pre[..., 1:]], dim=-1)

    def activation(self, pre):
        if self.select_rule == "relu_topk":
            return F.relu(pre)
        if self.select_rule == "anchored":
            return self.anchored_act(pre)
        return pre

    def encode(self, x):
        return self.select(self.pre(x))

    def decode(self, z, bias=True):
        out = (z.reshape(z.shape[0], -1) @ self.W_dec.reshape(-1, self.d)).float()
        return out + self.b_dec if bias else out

    def forward(self, x, aux=False):
        pre = self.pre(x)
        z, mask = self.select(pre)
        out = {"z": z, "mask": mask, "x_hat": self.decode(z), "pre": pre}
        if aux and self._n_dead > 0:
            dead = self.since_fired > self.dead_steps
            score = self.scores(pre).masked_fill(~dead, -float("inf"))
            idx = score.topk(min(self.aux_k, self._n_dead), dim=-1).indices
            revive = torch.zeros_like(score, dtype=torch.bool).scatter_(1, idx, True) & dead
            out["e_hat"] = self.decode(self.activation(pre) * revive.unsqueeze(-1), bias=False)
        return out

    @torch.no_grad()
    def init_thresholds(self, x):
        if self.select_rule != "grouplasso":
            return
        norms = self.pre(x).norm(dim=-1)
        q = torch.quantile(norms.float(), 1 - self.k / self.G, dim=0)
        theta = (q / self.sizes.float().sqrt()).clamp_min(1e-4)
        self.theta_raw.copy_(theta + torch.log(-torch.expm1(-theta)))

    @torch.no_grad()
    def update_stats(self, pre, z, mask):
        rate = max(1.0 - self.stat_ema, 1.0 / (self._steps + 1))
        fired = mask.any(0)
        self.since_fired += 1
        self.since_fired[fired] = 0
        self.fire_ema.mul_(1 - rate).add_(rate * mask.float().mean(0))
        norms = pre.norm(dim=-1)
        self.norm_mu.mul_(1 - rate).add_(rate * norms.mean(0))
        self.norm_m2.mul_(1 - rate).add_(rate * norms.pow(2).mean(0))
        if self.bmax > 1:
            zm = z * mask.unsqueeze(-1)
            S = torch.bmm(zm.permute(1, 2, 0), zm.permute(1, 0, 2))
            count = mask.sum(0).float()
            weight = ((count > 0).float() * 0.05)[:, None, None]
            self.code_cov.mul_(1 - weight).add_(weight * S / count.clamp_min(1)[:, None, None])
        self.n_updates += 1
        self._steps += 1
        if self._steps % self.dead_check_every == 0:
            self._n_dead = int((self.since_fired > self.dead_steps).sum())

    @torch.no_grad()
    def normalize_decoder(self):
        if self.tied:
            for s, idx in self.size_groups.items():
                W = self.W_dec[idx, :s].float()
                for i in range(s):
                    v = W[:, i]
                    for j in range(i):
                        v = v - (v * W[:, j]).sum(-1, keepdim=True) * W[:, j]
                    W[:, i] = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                self.W_dec[idx, :s] = W.to(self.W_dec.dtype)
        else:
            self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        self.W_dec.mul_(self.dim_mask[..., None])

    @torch.no_grad()
    def unit_bases(self):
        out = torch.zeros_like(self.W_dec, dtype=torch.float32)
        for s, idx in self.size_groups.items():
            Q, _ = torch.linalg.qr(self.W_dec[idx, :s].float().transpose(1, 2))
            out[idx, :s] = Q.transpose(1, 2)
        return out

    def code_participation(self):
        ev = torch.linalg.eigvalsh(self.code_cov.float()).clamp_min(0)
        return ev.sum(-1) ** 2 / (ev.pow(2).sum(-1) + 1e-12)

    @torch.no_grad()
    def relocate_lines(self, opt=None, pr_thresh=1.25, max_moves=64, min_fire=1e-4):
        groups = self.size_groups
        if 1 not in groups or self.bmax < 2:
            return 0
        pr = self.code_participation()
        alive = (self.fire_ema > min_fire) & (self.since_fired < self.dead_steps)
        big = (self.sizes >= 2) & alive
        cand = torch.nonzero(big & (pr < pr_thresh)).flatten()
        if cand.numel() == 0:
            return 0
        cand = cand[pr[cand].argsort()][:max_moves]
        ones = groups[1]
        targets = ones[self.fire_ema[ones].argsort()][: cand.numel()]
        for src, dst in zip(cand.tolist(), targets.tolist()):
            self._move_line(src, dst, groups, opt)
        if self.tied:
            self.normalize_decoder()
        return int(cand.numel())

    def _move_line(self, g, t, groups, opt):
        b = self.bmax
        s = int(self.sizes[g])
        C = self.code_cov[g, :s, :s].float()
        v1 = torch.linalg.eigh(C).eigenvectors[:, -1]
        u = v1 @ self.W_dec[g, :s].float()
        un = u.norm().clamp_min(1e-8)
        self.W_dec[t] = 0
        self.W_dec[t, 0] = (u / un).to(self.W_dec.dtype)
        if not self.tied:
            e = self.W_enc[:, g * b : g * b + s].float() @ v1
            be = self.b_enc[g * b : g * b + s].float() @ v1
            self.W_enc[:, t * b : (t + 1) * b] = 0
            self.W_enc[:, t * b] = (e * un).to(self.W_enc.dtype)
            self.b_enc[t * b : (t + 1) * b] = 0
            self.b_enc[t * b] = (be * un).to(self.b_enc.dtype)
        fresh = torch.randn(s, self.d, device=self.W_dec.device)
        fresh = fresh / fresh.norm(dim=-1, keepdim=True)
        self.W_dec[g] = 0
        self.W_dec[g, :s] = fresh.to(self.W_dec.dtype)
        if not self.tied:
            self.W_enc[:, g * b : (g + 1) * b] = 0
            self.W_enc[:, g * b : g * b + s] = fresh.t().to(self.W_enc.dtype)
            self.b_enc[g * b : (g + 1) * b] = 0
        self.fire_ema[t] = self.fire_ema[g]
        self.code_cov[t] = 0
        self.code_cov[t, 0, 0] = v1 @ C @ v1 * un**2
        for blk in (g, t):
            group = groups[int(self.sizes[blk])]
            self.norm_mu[blk] = self.norm_mu[group].mean()
            self.norm_m2[blk] = self.norm_m2[group].mean()
        self.code_cov[g] = 0
        self.since_fired[g] = 0
        self.since_fired[t] = 0
        if opt is not None:
            self._reset_adam(opt, g, t)

    def _reset_adam(self, opt, *blocks):
        b = self.bmax
        params = [self.W_dec] + ([] if self.tied else [self.W_enc, self.b_enc])
        for param in params:
            state = opt.state.get(param, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in state:
                    continue
                for g in blocks:
                    if param is self.W_dec:
                        state[key][g] = 0
                    elif param is self.W_enc:
                        state[key][:, g * b : (g + 1) * b] = 0
                    else:
                        state[key][g * b : (g + 1) * b] = 0

    def config(self):
        return dict(
            d=self.d,
            sizes=self.sizes.tolist(),
            k=self.k,
            select=self.select_rule,
            tied=self.tied,
            dead_steps=self.dead_steps,
            aux_k=self.aux_k,
            stat_ema=self.stat_ema,
            calib_warmup=self.calib_warmup,
        )


def make_featurizer(
    d, mode, total_dims, active_dims, b=1, sizes=None, select=None, dead_steps=2000
):
    if mode == "topk_sae":
        block_sizes, rule, tied = [1] * total_dims, "relu_topk", False
    elif mode in ("vanilla", "grassmann", "grouplasso"):
        block_sizes = [b] * (total_dims // b)
        rule = "grouplasso" if mode == "grouplasso" else (select or "raw")
        tied = mode == "grassmann"
    elif mode == "anchored":
        block_sizes, rule, tied = [b + 1] * (total_dims // (b + 1)), "anchored", False
    elif mode == "mixed":
        sizes = sizes or [1, 2, 3]
        per_size = total_dims // len(sizes)
        block_sizes = [s for s in sizes for _ in range(per_size // s)]
        rule, tied = select or "calib_chi", False
    else:
        raise ValueError(mode)
    mean_size = sum(block_sizes) / len(block_sizes)
    k = max(1, round(active_dims / mean_size))
    return BlockSAE(d, block_sizes, k, select=rule, tied=tied, dead_steps=dead_steps)


class LoadedFeaturizer:
    def __init__(self, sae, scale, name):
        self.sae, self.scale, self.name = sae, scale, name
        self.G, self.bmax = sae.G, sae.bmax
        self.sizes = sae.sizes

    def prep(self, x_raw):
        return x_raw.float() * self.scale

    def unprep(self, x):
        return x / self.scale

    @torch.no_grad()
    def encode(self, x):
        return self.sae.encode(x)

    @torch.no_grad()
    def decode(self, z):
        return self.sae.decode(z)

    def unit_bases(self):
        return self.sae.unit_bases()

    @torch.no_grad()
    def block_delta(self, block, dz):
        return self.unprep(dz.float() @ self.sae.W_dec[block].float())

    @torch.no_grad()
    def dict_project(self, h_new, h_ref):
        z_new, _ = self.encode(self.prep(h_new))
        z_ref, _ = self.encode(self.prep(h_ref))
        return h_ref + self.unprep(self.decode(z_new) - self.decode(z_ref))


def load_featurizer(run_dir, device):
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    c = ckpt["config"]
    sae = BlockSAE(
        c["d"],
        c["sizes"],
        c["k"],
        select=c["select"],
        tied=c["tied"],
        dead_steps=c["dead_steps"],
        aux_k=c["aux_k"],
        stat_ema=c["stat_ema"],
        calib_warmup=c["calib_warmup"],
    ).to(device)
    sae.load_state_dict(ckpt["state_dict"])
    sae._steps = int(sae.n_updates)
    sae._n_dead = int((sae.since_fired > sae.dead_steps).sum())
    sae.eval()
    return LoadedFeaturizer(sae, ckpt["meta"]["scale"], run_dir.name)

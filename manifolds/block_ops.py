import numpy as np
import torch

from .act_buffer import shard_files
from .geometry import concept_centroids


def unit_capture(M, bases):
    return torch.einsum("vd,gbd->gvb", M, bases).pow(2).sum((1, 2)) / M.pow(2).sum()


def selective_units(rate, general_rate):
    return (rate >= 0.05) & (rate / (general_rate + 1e-6) >= 5)


@torch.no_grad()
def find_concept_block(feat, X_raw, y, device, min_size=1):
    x = feat.prep(X_raw.to(device))
    y = y.to(device)
    C = concept_centroids(x, y, int(y.max()) + 1)
    M = C - C.mean(0, keepdim=True)
    capture = unit_capture(M, feat.unit_bases().to(device).float())
    _, mask = feat.encode(x)
    fire_rate = mask.float().mean(0)
    score = capture * fire_rate
    score[feat.sizes.to(device) < min_size] = -1
    block = int(score.argmax())
    info = dict(
        capture=float(capture[block]),
        fire_rate=float(fire_rate[block]),
        size=int(feat.sizes[block]),
    )
    return block, info


@torch.no_grad()
def block_codes(feat, X_raw, block, device, batch=8192):
    codes, fired = [], []
    size = int(feat.sizes[block])
    for i in range(0, X_raw.shape[0], batch):
        x = feat.prep(X_raw[i : i + batch].to(device, non_blocking=True))
        pre = feat.sae.pre(x)
        _, mask = feat.sae.select(pre)
        codes.append(pre[:, block, :size].clone())
        fired.append(mask[:, block].clone())
        del pre, mask, x
    return torch.cat(codes), torch.cat(fired)


@torch.no_grad()
def code_cloud(
    feat, block, act_dir, device, extra_codes=None, max_tokens=2_000_000, max_points=30_000, seed=0
):
    points, seen = [], 0
    for f in shard_files(act_dir / "train"):
        acts = torch.from_numpy(np.load(f))
        z, fired = block_codes(feat, acts, block, device)
        points.append(z[fired])
        seen += acts.shape[0]
        if seen >= max_tokens:
            break
    if points:
        cloud = torch.cat(points)
    else:
        cloud = torch.zeros(0, int(feat.sizes[block]), device=device)
    if extra_codes is not None:
        cloud = torch.cat([cloud, extra_codes.to(device)])
    if cloud.shape[0] > max_points:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        cloud = cloud[torch.randperm(cloud.shape[0], generator=gen)[:max_points].to(device)]
    return cloud.float()


def concept_block_setup(feat, X, y, act_dir, device):
    min_size = 2 if int(feat.sizes.max()) >= 2 else 1
    block, info = find_concept_block(feat, X, y, device, min_size=min_size)
    bench_z, _ = block_codes(feat, X, block, device)
    cloud = code_cloud(feat, block, act_dir, device, extra_codes=bench_z)
    return block, info, int(feat.sizes[block]), bench_z, cloud

import numpy as np
import torch


def concept_centroids(X, y, V):
    return torch.stack([X[y == v].mean(0) for v in range(V)])


def centroid_subspace(C, r):
    Cc = C - C.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(Cc.float(), full_matrices=False)
    return Vt[:r]


def as_float(x, device=None):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return x.float() if device is None else x.float().to(device)


def centroid_pcs(C, n):
    Cc = C - C.mean(0, keepdim=True)
    _, S, Vt = torch.linalg.svd(Cc, full_matrices=False)
    n = min(n, Vt.shape[0])
    return Cc @ Vt[:n].T, S


def circular_score(C, n_pcs=4):
    C = as_float(C)
    pcs, _ = centroid_pcs(C, n_pcs)
    V = C.shape[0]
    phase = 2 * torch.pi * torch.arange(V, device=C.device) / V
    best, pair = 0.0, (0, 1)
    for i in range(pcs.shape[1]):
        for j in range(i + 1, pcs.shape[1]):
            angle = torch.atan2(pcs[:, j], pcs[:, i])
            score = 0.0
            for sign in (1, -1):
                d = sign * angle - phase
                score = max(score, float(torch.sqrt(d.cos().mean() ** 2 + d.sin().mean() ** 2)))
            if score > best:
                best, pair = score, (i, j)
    return best, pair


def ranks(x):
    return x.argsort().argsort().float()


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-12))


def linear_score(C, values, n_pcs=3):
    C = as_float(C)
    values = as_float(values, C.device)
    pcs, _ = centroid_pcs(C, n_pcs)
    best, idx = 0.0, 0
    for i in range(pcs.shape[1]):
        r = abs(spearman(pcs[:, i], values))
        if r > best:
            best, idx = r, i
    return best, idx


def top_var_frac(C, n):
    _, S = centroid_pcs(as_float(C), n)
    s2 = S**2
    return float(s2[:n].sum() / s2.sum().clamp_min(1e-12))


def participation_ratio(Z):
    Z = as_float(Z)
    Z = Z - Z.mean(0, keepdim=True)
    s2 = torch.linalg.svdvals(Z) ** 2
    return float(s2.sum() ** 2 / (s2**2).sum().clamp_min(1e-12))

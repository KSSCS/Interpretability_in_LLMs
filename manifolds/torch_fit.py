import torch
import torch.nn.functional as F


def standardize(X_train, X_test):
    mu, sd = X_train.mean(0), X_train.std(0).clamp_min(1e-6)
    return (X_train - mu) / sd, (X_test - mu) / sd


def ridge_r2(X_train, y_train, X_test, y_test, alpha=10.0):
    X_train, X_test = standardize(X_train.double(), X_test.double())
    y_train, y_test = y_train.double(), y_test.double()
    y_mean = y_train.mean()
    d = X_train.shape[1]
    A = X_train.T @ X_train + alpha * torch.eye(d, device=X_train.device, dtype=X_train.dtype)
    w = torch.linalg.solve(A, X_train.T @ (y_train - y_mean))
    pred = X_test @ w + y_mean
    resid = ((y_test - pred) ** 2).sum()
    return float(1 - resid / ((y_test - y_test.mean()) ** 2).sum().clamp_min(1e-12))


def logistic_acc(X_train, y_train, X_test, y_test, C=0.1, max_iter=200):
    X_train, X_test = standardize(X_train.float(), X_test.float())
    n, d = X_train.shape
    n_classes = int(max(y_train.max(), y_test.max())) + 1
    W = torch.zeros(d, n_classes, device=X_train.device, requires_grad=True)
    b = torch.zeros(n_classes, device=X_train.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe")
    reg = 0.5 / (C * n)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X_train @ W + b, y_train) + reg * (W**2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        return float(((X_test @ W + b).argmax(-1) == y_test).float().mean())


class PeriodicSpline:
    def __init__(self, y):
        V = y.shape[0]
        self.y, self.V = y, V
        A = 4 * torch.eye(V, device=y.device, dtype=y.dtype)
        i = torch.arange(V, device=y.device)
        A[i, (i + 1) % V] += 1
        A[i, (i - 1) % V] += 1
        rhs = 6 * (y.roll(-1, 0) - 2 * y + y.roll(1, 0))
        self.M = torch.linalg.solve(A, rhs)

    def __call__(self, theta):
        theta = torch.as_tensor(theta, dtype=self.y.dtype, device=self.y.device)
        theta = torch.remainder(theta, self.V)
        i = theta.floor().long() % self.V
        j = (i + 1) % self.V
        t = (theta - theta.floor()).unsqueeze(-1)
        u = 1 - t
        return (
            self.y[i] * u + self.y[j] * t + self.M[i] * (u**3 - u) / 6 + self.M[j] * (t**3 - t) / 6
        )


@torch.no_grad()
def knn(queries, points, k, chunk=8192, exclude_self=False):
    dists, ids = [], []
    for i in range(0, queries.shape[0], chunk):
        D = torch.cdist(queries[i : i + chunk].float(), points.float())
        if exclude_self:
            rows = torch.arange(i, min(i + chunk, queries.shape[0]), device=queries.device)
            D[torch.arange(len(rows), device=queries.device), rows] = float("inf")
        d, j = D.topk(k, dim=1, largest=False)
        dists.append(d)
        ids.append(j)
    return torch.cat(dists), torch.cat(ids)


@torch.no_grad()
def knn_mean(cloud, Z, k=8):
    _, idx = knn(Z, cloud, min(k, cloud.shape[0]))
    return cloud[idx].mean(1)


@torch.no_grad()
def knn_graph_edges(points, k):
    n = points.shape[0]
    d, j = knn(points, points, min(k, n - 1), exclude_self=True)
    src = torch.arange(n, device=points.device).repeat_interleave(j.shape[1])
    dst, w = j.flatten(), d.flatten() + 1e-9
    return torch.cat([src, dst]), torch.cat([dst, src]), torch.cat([w, w])


@torch.no_grad()
def shortest_path(n, src, dst, w, a, b, max_iter=None):
    device = w.device
    dist = torch.full((n,), float("inf"), device=device)
    dist[a] = 0
    prev = torch.full((n,), -1, dtype=torch.long, device=device)
    for _ in range(max_iter or n):
        cand = dist[src] + w
        new = torch.full((n,), float("inf"), device=device).scatter_reduce(
            0, dst, cand, reduce="amin", include_self=True
        )
        improved = new < dist
        if not bool(improved.any()):
            break
        dist = torch.minimum(dist, new)
        edge = improved[dst] & (cand == dist[dst])
        prev[dst[edge]] = src[edge]
    if not torch.isfinite(dist[b]):
        return None
    path, j, steps = [b], b, 0
    prev = prev.tolist()
    while j != a and steps < n:
        j = prev[j]
        path.append(j)
        steps += 1
    return path[::-1] if j == a else None


@torch.no_grad()
def geodesic(cloud, a, b, n_out, k=10, smooth=3):
    points = torch.cat([cloud.float(), a[None].float(), b[None].float()])
    n = points.shape[0]
    src, dst, w = knn_graph_edges(points, k)
    path = shortest_path(n, src, dst, w, n - 2, n - 1)
    if path is None:
        t = torch.linspace(0, 1, n_out, device=points.device)[:, None]
        return a[None] + t * (b - a)[None]
    P = points[path]
    if smooth > 1 and P.shape[0] > smooth + 2:
        kernel = torch.ones(1, 1, smooth, device=P.device) / smooth
        Q = F.conv1d(P.T[:, None], kernel, padding=smooth // 2)[:, 0, : P.shape[0]].T
        Q[0], Q[-1] = P[0], P[-1]
        P = Q
    seg = (P[1:] - P[:-1]).norm(dim=1)
    arc = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
    if arc[-1] <= 0:
        return a[None].repeat(n_out, 1)
    ts = torch.linspace(0, float(arc[-1]), n_out, device=P.device)
    i = torch.searchsorted(arc, ts).clamp(1, P.shape[0] - 1)
    frac = ((ts - arc[i - 1]) / (arc[i] - arc[i - 1]).clamp_min(1e-12)).unsqueeze(-1)
    return P[i - 1] + frac * (P[i] - P[i - 1])

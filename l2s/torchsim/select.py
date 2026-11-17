"""Batched batch proposals for torchsim. Every function takes the BatchCore `c` and returns a LongTensor (N, B)
of pool positions. Picks are untested and unique within each campaign."""
import math

import numpy as np
import torch

NEG = float("-inf")


def _pick_top(score, c):
    """Top-B pool positions by score, measured positions excluded."""
    return score.masked_fill(c.lab, NEG).topk(c.B, dim=1).indices


def ucb(c, beta):
    return _pick_top(c.mu.abs() + beta * c.sigma, c)


def most_uncertain(c):
    return _pick_top(c.sigma, c)


def random(c):
    untested = c.untested().cpu().numpy()
    rows = [c.select_rng(i).choice(np.flatnonzero(untested[i]), c.B, replace=False) for i in range(c.N)]
    return torch.as_tensor(np.stack(rows), dtype=torch.long, device=c.idx.device)


def _assign(X, xx, C):
    # squared distance |x|^2 - 2 x.c + |c|^2, shape (N, K, B)
    dist = xx - 2 * X @ C.transpose(1, 2) + (C * C).sum(-1)[:, None, :]
    return dist.argmin(-1)


def kmeans(c, beta=1.0, iters=10):
    B, K = c.B, 10 * c.B
    score = c.mu.abs() + beta * c.sigma
    cs, cand = score.masked_fill(c.lab, NEG).topk(K, dim=1)  # (N, K) candidate scores and pool positions
    X = c.Xg[c.idx.gather(1, cand)]  # (N, K, d)
    init = np.stack([c.select_rng(i).choice(K, B, replace=False) for i in range(c.N)])
    init = torch.as_tensor(init, dtype=torch.long, device=c.idx.device)
    C = X.gather(1, init[:, :, None].expand(-1, -1, X.shape[-1]))  # (N, B, d)
    xx = (X * X).sum(-1, keepdim=True)  # (N, K, 1)
    for _ in range(iters):
        onehot = torch.nn.functional.one_hot(_assign(X, xx, C), B).to(X.dtype)  # (N, K, B)
        cnt = onehot.sum(1)  # (N, B)
        sums = onehot.transpose(1, 2) @ X  # (N, B, d)
        C = torch.where(cnt[..., None] > 0, sums / cnt.clamp(min=1)[..., None], C)  # empty cluster keeps centroid
    member = _assign(X, xx, C)[:, :, None] == torch.arange(B, device=c.idx.device)  # (N, K, B)
    best = cs[:, :, None].masked_fill(~member, NEG).argmax(1)  # (N, B) highest-score member per cluster
    valid = member.any(1).float()  # (N, B) 1 where the cluster is non-empty
    # each candidate sits in one cluster, so cluster bests are already distinct; no dedupe loop needed
    taken = torch.zeros_like(cs).scatter_add_(1, best, valid) > 0  # (N, K)
    # cluster bests first (infinite key), then the rest by score: fills empty-cluster slots
    idx = torch.where(taken, torch.full_like(cs, float("inf")), cs).topk(B, dim=1).indices
    return cand.gather(1, idx)


def hitrank(c):
    v = c.members.abs()  # (N, M, P)
    v = torch.where(c.lab[:, None, :], c.Yp.abs()[:, None, :], v)  # measured genes use their measured |y|
    kk = math.ceil(c.hit_frac * c.P)
    thr = v.topk(kk, dim=-1).values[..., -1:]  # (N, M, 1) kk-th largest per member
    h = (v >= thr).float().mean(1)  # (N, P) fraction of members in which the gene is a hit
    mu_abs = c.mu.abs()
    comp = h + 0.1 * mu_abs / (mu_abs.amax(1, keepdim=True) + 1e-12)
    return _pick_top(comp, c)


def _knn_mean(c, k):
    """Similarity-weighted neighbour mean of measured y over ALL measured genes (no bootstrap)."""
    N, P, n = c.N, c.P, c.n
    Y = c.Yp.gather(1, c.order[:, :n])  # (N, n)
    kk = min(k, n)
    vals, nb = c.S.topk(kk, dim=-1)  # (N, P, kk)
    w = vals.clamp(min=0)
    ws = w.sum(-1)  # (N, P)
    Yn = Y.gather(1, nb.reshape(N, -1)).reshape(N, P, kk)
    pred = (w * Yn).sum(-1) / ws.clamp(min=1e-12)
    return torch.where(ws <= 1e-12, Y.mean(1, keepdim=True), pred)  # no positive neighbour: measured mean


def local(c, k=16):
    return _pick_top(_knn_mean(c, k).abs(), c)


def proposals(c):
    """(N, 9, B) in action order: random, ucb 0, ucb 0.5, ucb 1, ucb 2, ucb 4, kmeans 1.0, hitrank, local 16."""
    out = [random(c), ucb(c, 0.0), ucb(c, 0.5), ucb(c, 1.0), ucb(c, 2.0), ucb(c, 4.0),
           kmeans(c, 1.0), hitrank(c), local(c, 16)]
    return torch.stack(out, dim=1)

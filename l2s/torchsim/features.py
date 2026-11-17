"""Batched schema-3 observation features (torch port of l2s/envs/features.py: featurize_v3, featurize_round).

Same entries, order and formulas as the NumPy reference for readout 0. Population std (unbiased=False).
"""
from __future__ import annotations

import torch


def _rank_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise Pearson correlation of ranks (N,B). 0 where a row of a or b has zero variance."""
    ra = a.argsort(1).argsort(1).to(a.dtype)
    rb = b.argsort(1).argsort(1).to(b.dtype)
    ra = ra - ra.mean(1, keepdim=True)
    rb = rb - rb.mean(1, keepdim=True)
    den = ra.norm(dim=1) * rb.norm(dim=1)
    ok = (a.std(1, unbiased=False) > 0) & (b.std(1, unbiased=False) > 0)
    rho = (ra * rb).sum(1) / den.clamp_min(1e-30)
    return torch.where(ok, rho, torch.zeros_like(rho))


def featurize_v3(c, props: torch.LongTensor) -> torch.Tensor:
    """Schema-3 features for readout 0.

    props: (N, A, B) pool positions of each action's batch.
    Returns (N, 15 + (predictor == "hybrid") + 2*A) float32.
    """
    N, P, B = c.mu.shape[0], c.P, c.B
    m = c.untested()                                   # (N,P) bool, True = untested
    mu, sd = c.mu.abs(), c.sigma
    ylab = c.Yp[c.lab].reshape(N, -1)                  # measured outcomes (N,n)
    tau = torch.as_tensor(c.tau, dtype=mu.dtype, device=mu.device).reshape(-1, 1)
    sy = ylab.std(1, unbiased=False) + 1e-9
    ay = ylab.abs().mean(1) + 1e-9
    mu_u = mu[m].reshape(N, -1)
    sd_u = sd[m].reshape(N, -1)

    def topb(x):
        s = torch.where(m, x, torch.full_like(x, float("-inf")))
        return s.topk(B, dim=1).indices                # (N,B) positions

    it_mu, it_sd = topb(mu), topb(sd)
    mask_mu = torch.zeros_like(m).scatter_(1, it_mu, True)
    mask_sd = torch.zeros_like(m).scatter_(1, it_sd, True)
    inter = (mask_mu & mask_sd).sum(1).to(mu.dtype) / B

    r2 = c.insample_r2().to(mu.dtype).clamp(0.0, 1.0)
    last_y = c.Yp.gather(1, c.last_pick)               # (N,B)
    if c.pre_mu is None:
        mae = mu.new_zeros(N)
        rc = mu.new_zeros(N)
    else:
        mae = (last_y - c.pre_mu).abs().mean(1) / sy
        rc = _rank_corr(c.pre_mu.abs(), last_y.abs())
    support = c.S.max(2).values.gather(1, it_mu).mean(1)

    def const(v):
        return mu.new_full((N,), float(v))

    cols = [
        const(c.t / c.T),
        const((c.T - c.t) / c.T),
        ((last_y.abs() >= tau).to(mu.dtype).mean(1) / 0.25).clamp(max=1.0),
        ((ylab.abs() >= tau).to(mu.dtype).mean(1) / 0.25).clamp(max=1.0),
        (ylab.abs() >= tau).to(mu.dtype).sum(1) / (c.hit_frac * P),
        mu_u.mean(1) / ay,
        mu_u.std(1, unbiased=False) / sy,
        sd_u.mean(1) / sy,
        mu.gather(1, it_mu).mean(1) / (mu_u.mean(1) + 1e-9),
        sd.gather(1, it_sd).mean(1) / (sd_u.mean(1) + 1e-9),
        inter,
        r2,
        mae,
        rc,
        support,
    ]
    if c.predictor == "hybrid":
        cols.append(c.corr.abs().gather(1, it_mu).mean(1) / sy)

    gnorm = c.gnorm
    A = props.shape[1]
    for a in range(A):
        b = props[:, a]                                # (N,B)
        cols.append(mu.gather(1, b).mean(1) / (mu_u.mean(1) + 1e-9))
        gid = c.idx.gather(1, b)                       # (N,B) global gene ids
        Gb = c.G[gid[:, :, None], gid[:, None, :]]     # (N,B,B)
        cos = Gb / (gnorm[gid][:, :, None] * gnorm[gid][:, None, :])
        diag = cos.diagonal(dim1=1, dim2=2).sum(1)
        cols.append((cos.sum((1, 2)) - diag) / (B * (B - 1)))
    return torch.stack(cols, 1).to(torch.float32)


def featurize_round(c) -> torch.Tensor:
    """Round-only control: [t/T, (T-t)/T] for every campaign, (N,2) float32."""
    v = torch.tensor([c.t / c.T, (c.T - c.t) / c.T], dtype=torch.float32, device=c.mu.device)
    return v.expand(c.N, 2).clone()

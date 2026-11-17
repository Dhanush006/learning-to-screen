"""Batched campaign state for the torch simulator. Same semantics as l2s/envs/core.py + l2s/surrogate.py."""
from __future__ import annotations

import numpy as np
import torch


def build_shared(Xg_numpy, y_numpy, device="cpu"):
    """Move features and labels to device; G = Xg @ Xg.T computed in row chunks of 2048."""
    Xg = torch.as_tensor(np.asarray(Xg_numpy), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(y_numpy).reshape(-1), dtype=torch.float32, device=device)
    Ng = Xg.shape[0]
    G = torch.empty(Ng, Ng, dtype=torch.float32, device=device)
    for s in range(0, Ng, 2048):
        G[s:s + 2048] = Xg[s:s + 2048] @ Xg.T
    gnorm = G.diagonal().sqrt() + 1e-12
    return Xg, G, gnorm, y


class BatchCore:
    def __init__(self, Xg, G, gnorm, y, tau: float, pool=3000, T=10, B=32, members=5, lam=3000.0, hit_frac=0.05,
                 predictor="hybrid", k=16, shrink=2.0, n_folds=5, device="cpu"):
        if predictor not in ("ridge", "knn", "hybrid"):
            raise ValueError("predictor must be ridge, knn or hybrid")
        self.Xg, self.G, self.gnorm, self.y = Xg, G, gnorm, y
        self.tau = float(tau)
        self.P, self.T, self.B, self.M = int(pool), int(T), int(B), int(members)
        self.lam, self.hit_frac, self.predictor = float(lam), float(hit_frac), predictor
        self.k, self.shrink, self.n_folds = int(k), float(shrink), int(n_folds)
        self.device = device
        self.t = 0

    @property
    def done(self) -> bool:
        return self.t >= self.T

    # ----- reset / refit -----------------------------------------------------------------------------------------
    def reset(self, pool_seeds, gene_idx):
        dev, B, P = self.device, self.B, self.P
        self.pool_seeds = [int(s) for s in pool_seeds]
        self.N = N = len(self.pool_seeds)
        idx = np.stack([np.random.default_rng([s, 0, 0]).choice(gene_idx, P, replace=False)
                        for s in self.pool_seeds])
        self.idx = torch.as_tensor(idx, dtype=torch.long, device=dev)
        self.Yp = self.y[self.idx]                                              # (N,P)
        thr = torch.quantile(self.Yp.abs(), 1 - self.hit_frac, dim=1, keepdim=True)
        self.hits = self.Yp.abs() >= thr                                        # evaluator only
        self.n_hits = self.hits.sum(1).float()
        self.lab = torch.zeros(N, P, dtype=torch.bool, device=dev)
        self.order = torch.zeros(N, B * (self.T + 1), dtype=torch.long, device=dev)
        self.n, self.t = 0, 0
        first = np.stack([np.random.default_rng([s, 0, 2]).choice(P, B, replace=False)
                          for s in self.pool_seeds])
        first = torch.as_tensor(first, dtype=torch.long, device=dev)
        self.found = self.hits.gather(1, first).sum(1).float()                  # evaluator only
        self.last_pick, self.pre_mu, self.corr = first, None, None
        self._add(first)
        self.refit()

    def _add(self, pick):
        self.lab[torch.arange(self.N, device=self.device)[:, None], pick] = True
        self.order[:, self.n:self.n + pick.shape[1]] = pick
        self.n += pick.shape[1]

    def refit(self):
        N, n, P, dev = self.N, self.n, self.P, self.device
        L = self.order[:, :n]
        gl = self.idx.gather(1, L)                                              # (N,n) global ids
        Kpl = self.G[self.idx[:, :, None], gl[:, None, :]]                      # (N,P,n)
        Kll = self.G[gl[:, :, None], gl[:, None, :]]                            # (N,n,n)
        Ylab = self.Yp.gather(1, L)                                             # (N,n)
        S = Kpl / (self.gnorm[self.idx][:, :, None] * self.gnorm[gl][:, None, :])
        self.S = S

        boot = self._boot(n)                                                    # (N,M,n)
        self.corr = None
        if self.predictor == "hybrid":
            res = self._residuals(Kll, Ylab)
            kk = min(self.k, n)
            vals, nb = S.topk(kk, dim=2)
            w = vals.clamp(min=0)
            rnb = res[:, None, :].expand(-1, P, -1).gather(2, nb)
            self.corr = (w * rnb).sum(2) / (w.sum(2) + self.shrink)             # (N,P)

        ar = torch.arange(N, device=dev)[:, None, None]
        preds = []
        for m in range(self.M):
            bi = boot[:, m]                                                     # (N,n)
            Yi = Ylab.gather(1, bi)
            if self.predictor == "knn":
                Sb = S.gather(2, bi[:, None, :].expand(-1, P, -1))
                preds.append(self._knn(Sb, Yi))
            else:
                Kx = Kpl.gather(2, bi[:, None, :].expand(-1, P, -1))            # (N,P,n)
                Ki = Kll[ar, bi[:, :, None], bi[:, None, :]]                    # (N,n,n)
                p = self._ridge(Kx, Ki, Yi)
                preds.append(p + self.corr if self.corr is not None else p)
        members = torch.stack(preds, 1)                                         # (N,M,P)
        self.members = members
        self.mu = members.mean(1)
        self.sigma = members.std(1, unbiased=False)

    def _boot(self, n):
        boot = np.empty((self.N, self.M, n), dtype=np.int64)
        for i, s in enumerate(self.pool_seeds):
            rng = np.random.default_rng([s, self.t, 1])
            for m in range(self.M):
                boot[i, m] = rng.integers(0, n, n)
        return torch.as_tensor(boot, device=self.device)

    def _ridge(self, Kx, Kfit, Yfit):
        """Dual ridge with float64 solve. Kx (N,Q,n), Kfit (N,n,n), Yfit (N,n) -> (N,Q) float32."""
        n = Yfit.shape[1]
        Yd = Yfit.double()
        ybar = Yd.mean(1, keepdim=True)
        A = Kfit.double() + self.lam * torch.eye(n, dtype=torch.float64, device=Kfit.device)
        a = torch.linalg.solve(A, (Yd - ybar).unsqueeze(2))                    # (N,n,1)
        return (Kx @ a.float()).squeeze(2) + ybar.float()

    def _knn(self, Sb, Yb):
        """Similarity-weighted mean of the k most similar. Sb (N,P,n), Yb (N,n) -> (N,P)."""
        k = min(self.k, Sb.shape[2])
        vals, nb = Sb.topk(k, dim=2)
        w = vals.clamp(min=0)
        ynb = Yb[:, None, :].expand(-1, Sb.shape[1], -1).gather(2, nb)
        ws = w.sum(2)
        pred = (w * ynb).sum(2) / ws.clamp(min=1e-12)
        return torch.where(ws > 1e-12, pred, Yb.mean(1, keepdim=True))

    def _residuals(self, Kll, Ylab):
        """Cross-fitted ridge residuals of the measured genes. Kll (N,n,n), Ylab (N,n) -> (N,n)."""
        n = Ylab.shape[1]
        folds = torch.arange(n, device=self.device) % self.n_folds
        res = torch.zeros_like(Ylab)
        for f in range(self.n_folds):
            te, tr = folds == f, folds != f
            if int(te.sum()) == 0 or int(tr.sum()) < 2:
                continue
            pred = self._ridge(Kll[:, te][:, :, tr], Kll[:, tr][:, :, tr], Ylab[:, tr])
            res[:, te] = Ylab[:, te] - pred
        return res

    # ----- public API ----------------------------------------------------------------------------------------------
    def select_rng(self, i: int) -> np.random.Generator:
        return np.random.default_rng([self.pool_seeds[i], self.t + 1, 2])

    def untested(self):
        return ~self.lab

    def proxy_hits(self, pick):
        return (self.Yp.gather(1, pick).abs() >= self.tau).sum(1).float()

    def apply_batch(self, pick):
        self.pre_mu = self.mu.gather(1, pick)
        new = self.hits.gather(1, pick).sum(1).float()
        self._add(pick)
        self.found = self.found + new
        self.last_pick = pick
        self.t += 1
        self.refit()
        return new

    def insample_r2(self):
        """R^2 of the full-data ridge fit (no bootstrap) on the measured genes, per campaign."""
        n = self.n
        L = self.order[:, :n]
        gl = self.idx.gather(1, L)
        Kll = self.G[gl[:, :, None], gl[:, None, :]]
        Y = self.Yp.gather(1, L)
        pred = self._ridge(Kll, Kll, Y)
        ss_res = ((Y - pred) ** 2).sum(1)
        ss_tot = ((Y - Y.mean(1, keepdim=True)) ** 2).sum(1) + 1e-12
        return 1 - ss_res / ss_tot

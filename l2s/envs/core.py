"""Readout-agnostic state machine of one screening campaign (shared by env v1 and v2).

Information boundary (schema 3):
- EVALUATOR-ONLY: `hits`, `n_hits`, `found`, `last_hits`. They use the pool-relative top-5% cutoff, which depends on
  unmeasured outcomes. They feed rewards and metrics only, never observations, actions or online policy updates.
- OBSERVABLE: measured outcomes `Yp[lab]`, surrogate predictions, the training-fixed proxy threshold `tau`, proxy-hit
  counts (|measured y| >= tau), and premeasurement predictions of the last batch.
Ties at the pool percentile count as hits (|y| >= cutoff), so a pool can have slightly more than hit_frac * pool hits.
"""
from __future__ import annotations

import numpy as np

from l2s.surrogate import KernelRidgeEnsemble


def round_rng(pool_seed: int, t: int, stream: int) -> np.random.Generator:
    """Per-round generator that depends only on (pool, round, stream), never on the action history."""
    return np.random.default_rng([int(pool_seed), int(t), int(stream)])


class ScreenCore:
    BOOT, SELECT = 1, 2  # rng streams

    def __init__(self, X: np.ndarray, Y: np.ndarray, pool: int = 3000, T: int = 10, B: int = 32,
                 members: int = 5, lam: float = 3000.0, hit_frac: float = 0.05, tau=None, init_batch=True,
                 predictor: str = "ridge", k: int = 16, shrink: float = 2.0):
        if init_batch is not True:
            raise ValueError("init_batch must be true: every campaign starts with one common random batch of B genes "
                             "(352 assays = 32 initial + 10 x 32 chosen). Other initialisations are not supported.")
        if not (0.0 < float(hit_frac) < 1.0):
            raise ValueError("hit_frac must be in (0, 1)")
        self.X, self.Y = X, Y.reshape(len(X), -1)
        self.R = self.Y.shape[1]
        self.pool, self.T, self.B, self.hit_frac = int(pool), int(T), int(B), float(hit_frac)
        self.tau = None if tau is None else np.asarray(tau, dtype=float).reshape(self.R)
        self.sur = KernelRidgeEnsemble(members=members, lam=lam, max_labels=B * (T + 1), predictor=predictor,
                                       k=k, shrink=shrink)

    def reset(self, pool_seed: int, gene_idx: np.ndarray) -> None:
        self.pool_seed = int(pool_seed)
        idx = np.random.default_rng([self.pool_seed, 0, 0]).choice(gene_idx, self.pool, replace=False)
        self.Xp, self.Yp = self.X[idx], self.Y[idx]
        norm = np.linalg.norm(self.Xp, axis=1, keepdims=True) + 1e-9
        self.Xn = (self.Xp / norm).astype(np.float32)
        self.evaluate_truth()
        self.lab = np.zeros(self.pool, bool)
        self.sur.begin_episode(self.Xp, self.R)
        self.t = 0
        first = round_rng(self.pool_seed, 0, self.SELECT).choice(self.pool, self.B, replace=False)
        self._label(first)
        self.found = self.hits[first].sum(0).astype(float)
        self.last_hits = self.hits[first].mean(0)
        self.last_pick, self.pre_mu = first, None           # no model before the initial batch
        self._refit()

    def evaluate_truth(self) -> None:
        """Evaluator-only: pool-relative hits from ALL outcomes of the pool."""
        thr = np.quantile(np.abs(self.Yp), 1 - self.hit_frac, axis=0)
        self.hits = np.abs(self.Yp) >= thr                      # (P, R)
        self.n_hits = self.hits.sum(0).astype(float)

    def _label(self, pick: np.ndarray) -> None:
        self.lab[pick] = True
        self.sur.add_labels(pick, self.Yp[pick])

    def _refit(self) -> None:
        self.mu, self.sigma, self.members = self.sur.fit_predict(round_rng(self.pool_seed, self.t, self.BOOT),
                                                                 return_members=True)

    @property
    def untested(self) -> np.ndarray:
        return ~self.lab

    def select_rng(self) -> np.random.Generator:
        return round_rng(self.pool_seed, self.t + 1, self.SELECT)

    # ----- observable quantities -------------------------------------------------------------------------------
    def proxy_hits(self, pick: np.ndarray) -> np.ndarray:
        """Observable: measured genes in `pick` with |y| >= the training-fixed threshold tau, per readout."""
        if self.tau is None:
            raise RuntimeError("tau (training-fixed proxy threshold) is required for observable hit proxies")
        return (np.abs(self.Yp[pick]) >= self.tau).sum(0).astype(float)

    def apply_batch(self, pick: np.ndarray) -> np.ndarray:
        """Measure a whole batch at once (no feedback inside a batch). Returns evaluator-only new hits."""
        pick = np.asarray(pick)
        assert not self.lab[pick].any(), "gene selected twice"
        assert len(set(pick.tolist())) == len(pick) == self.B
        self.pre_mu = self.mu[pick].copy()                      # premeasurement predictions (observable)
        new = self.hits[pick].sum(0).astype(float)
        self._label(pick)
        self.found += new
        self.last_hits = self.hits[pick].mean(0)
        self.last_pick = pick
        self.t += 1
        self._refit()
        return new

    @property
    def done(self) -> bool:
        return self.t >= self.T

"""Readout-agnostic state machine of one screening campaign (shared by env v1 and v2)."""
from __future__ import annotations

import numpy as np

from l2s.surrogate import KernelRidgeEnsemble


def round_rng(pool_seed: int, t: int, stream: int) -> np.random.Generator:
    """Per-round generator that depends only on (pool, round, stream), never on the action history."""
    return np.random.default_rng([int(pool_seed), int(t), int(stream)])


class ScreenCore:
    BOOT, SELECT = 1, 2  # rng streams

    def __init__(self, X: np.ndarray, Y: np.ndarray, pool: int = 3000, T: int = 10, B: int = 32,
                 members: int = 5, lam: float = 3000.0, hit_frac: float = 0.05):
        self.X, self.Y = X, Y.reshape(len(X), -1)
        self.R = self.Y.shape[1]
        self.pool, self.T, self.B, self.hit_frac = pool, T, B, hit_frac
        self.sur = KernelRidgeEnsemble(members=members, lam=lam, max_labels=B * (T + 1))

    def reset(self, pool_seed: int, gene_idx: np.ndarray) -> None:
        self.pool_seed = int(pool_seed)
        idx = np.random.default_rng([self.pool_seed, 0, 0]).choice(gene_idx, self.pool, replace=False)
        self.Xp, self.Yp = self.X[idx], self.Y[idx]
        norm = np.linalg.norm(self.Xp, axis=1, keepdims=True) + 1e-9
        self.Xn = (self.Xp / norm).astype(np.float32)
        thr = np.quantile(np.abs(self.Yp), 1 - self.hit_frac, axis=0)
        self.hits = np.abs(self.Yp) >= thr                      # (P, R)
        self.n_hits = self.hits.sum(0).astype(float)
        self.lab = np.zeros(self.pool, bool)
        self.sur.begin_episode(self.Xp, self.R)
        self.t = 0
        first = round_rng(self.pool_seed, 0, self.SELECT).choice(self.pool, self.B, replace=False)
        self._label(first)
        self.found = self.hits[first].sum(0).astype(float)
        self.last_hits = self.hits[first].mean(0)
        self._refit()

    def _label(self, pick: np.ndarray) -> None:
        self.lab[pick] = True
        self.sur.add_labels(pick, self.Yp[pick])

    def _refit(self) -> None:
        self.mu, self.sigma = self.sur.fit_predict(round_rng(self.pool_seed, self.t, self.BOOT))

    @property
    def untested(self) -> np.ndarray:
        return ~self.lab

    def select_rng(self) -> np.random.Generator:
        return round_rng(self.pool_seed, self.t + 1, self.SELECT)

    def apply_batch(self, pick: np.ndarray) -> np.ndarray:
        assert not self.lab[pick].any(), "gene selected twice"
        assert len(set(pick.tolist())) == len(pick) == self.B
        new = self.hits[pick].sum(0).astype(float)
        self._label(pick)
        self.found += new
        self.last_hits = self.hits[pick].mean(0)
        self.t += 1
        self._refit()
        return new

    @property
    def done(self) -> bool:
        return self.t >= self.T

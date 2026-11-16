"""Bootstrap ensemble of dual-form linear-kernel ridge regressors with incremental Gram columns."""
from __future__ import annotations

import numpy as np


class KernelRidgeEnsemble:
    def __init__(self, members: int = 5, lam: float = 3000.0, max_labels: int = 512, bootstrap: bool = True):
        self.members, self.lam, self.max_labels, self.bootstrap = members, lam, max_labels, bootstrap

    def begin_episode(self, Xp: np.ndarray, n_readouts: int = 1) -> None:
        self.Xp = Xp.astype(np.float64, copy=False)
        P = len(Xp)
        self.Kcols = np.zeros((P, self.max_labels))
        self.lab_idx = np.zeros(self.max_labels, dtype=np.int64)
        self.Y = np.zeros((self.max_labels, n_readouts))
        self.n_lab = 0

    def add_labels(self, idx: np.ndarray, Y: np.ndarray) -> None:
        idx = np.asarray(idx)
        Y = np.asarray(Y, dtype=np.float64).reshape(len(idx), -1)
        m, a = len(idx), self.n_lab
        assert a + m <= self.max_labels, "label buffer full"
        self.Kcols[:, a:a + m] = self.Xp @ self.Xp[idx].T
        self.lab_idx[a:a + m] = idx
        self.Y[a:a + m] = Y
        self.n_lab += m

    def fit_predict(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n = self.n_lab
        L = self.lab_idx[:n]
        Y = self.Y[:n]
        preds = []
        for _ in range(self.members):
            i = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            Ki = self.Kcols[L[i]][:, i]
            Yi = Y[i]
            ybar = Yi.mean(axis=0)
            a = np.linalg.solve(Ki + self.lam * np.eye(n), Yi - ybar)
            preds.append(self.Kcols[:, i] @ a + ybar)
        P = np.stack(preds)
        return P.mean(0), P.std(0)

    def insample_r2(self) -> np.ndarray:
        """R^2 of the full-data (no bootstrap) fit on the labelled genes, per readout."""
        n = self.n_lab
        L = self.lab_idx[:n]
        Y = self.Y[:n]
        K = self.Kcols[L][:, :n]
        ybar = Y.mean(0)
        a = np.linalg.solve(K + self.lam * np.eye(n), Y - ybar)
        pred = K @ a + ybar
        ss_tot = ((Y - ybar) ** 2).sum(0) + 1e-12
        return 1 - ((Y - pred) ** 2).sum(0) / ss_tot

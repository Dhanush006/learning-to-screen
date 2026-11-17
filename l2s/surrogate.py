"""Bootstrap ensemble surrogate over the measured genes of one campaign.

predictor = "ridge"  : linear ridge in dual form (dot-product kernel on the standardised features), the original model.
predictor = "knn"    : similarity-weighted mean of the k most cosine-similar measured genes (weights = max(cos, 0)).
predictor = "hybrid" : ridge + a shrunken, similarity-weighted mean of the neighbours' HONEST residuals.
                       Residuals are cross-fitted (5 folds over the measured set), so no gene's residual uses its own
                       label. Correction = sum(w r) / (sum(w) + shrink): it fades to 0 when neighbours are few or far.

Every member is fitted on a bootstrap resample of the measured genes. The member spread is a heuristic uncertainty,
not a calibrated posterior. Only measured labels enter the model.
"""
from __future__ import annotations

import numpy as np

PREDICTORS = ("ridge", "knn", "hybrid")


class KernelRidgeEnsemble:
    def __init__(self, members: int = 5, lam: float = 3000.0, max_labels: int = 512, bootstrap: bool = True,
                 predictor: str = "ridge", k: int = 16, shrink: float = 2.0, n_folds: int = 5):
        if predictor not in PREDICTORS:
            raise ValueError(f"predictor must be one of {PREDICTORS}")
        self.members, self.lam, self.max_labels, self.bootstrap = members, lam, max_labels, bootstrap
        self.predictor, self.k, self.shrink, self.n_folds = predictor, k, shrink, n_folds

    def begin_episode(self, Xp: np.ndarray, n_readouts: int = 1) -> None:
        self.Xp = Xp.astype(np.float64, copy=False)
        P = len(Xp)
        self.norm = np.linalg.norm(self.Xp, axis=1) + 1e-12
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

    # ----- building blocks -------------------------------------------------------------------------------------
    def _ridge(self, rows: np.ndarray, Kfit: np.ndarray, Yfit: np.ndarray) -> np.ndarray:
        ybar = Yfit.mean(axis=0)
        a = np.linalg.solve(Kfit + self.lam * np.eye(len(Yfit)), Yfit - ybar)
        return rows @ a + ybar

    def cosine(self) -> np.ndarray:
        """(P, n) cosine similarity of every pool gene to every measured gene (derived from the Gram columns)."""
        n = self.n_lab
        L = self.lab_idx[:n]
        return self.Kcols[:, :n] / (self.norm[:, None] * self.norm[L][None, :])

    def _knn(self, S: np.ndarray, Y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Similarity-weighted neighbour mean. Returns (prediction (P,R), weight sum (P,))."""
        k = min(k, S.shape[1])
        nb = np.argpartition(-S, k - 1, axis=1)[:, :k]
        w = np.maximum(np.take_along_axis(S, nb, axis=1), 0.0)
        ws = w.sum(1)
        pred = np.einsum("pk,pkr->pr", w, Y[nb]) / np.maximum(ws, 1e-12)[:, None]
        empty = ws <= 1e-12
        if empty.any():  # no positively similar neighbour: fall back to the measured mean
            pred[empty] = Y.mean(axis=0)
        return pred, ws

    def honest_residuals(self) -> np.ndarray:
        """Cross-fitted ridge residuals of the measured genes: y_j - m^(-fold(j))(x_j)."""
        n = self.n_lab
        L, Y = self.lab_idx[:n], self.Y[:n]
        K = self.Kcols[L][:, :n]
        folds = np.arange(n) % self.n_folds
        res = np.zeros_like(Y)
        for f in range(self.n_folds):
            te, tr = folds == f, folds != f
            if te.sum() == 0 or tr.sum() < 2:
                continue
            res[te] = Y[te] - self._ridge(K[np.ix_(te, tr)], K[np.ix_(tr, tr)], Y[tr])
        return res

    # ----- main entry ------------------------------------------------------------------------------------------
    def fit_predict(self, rng: np.random.Generator, return_members: bool = False):
        n = self.n_lab
        L = self.lab_idx[:n]
        Y = self.Y[:n]
        S = self.cosine() if self.predictor in ("knn", "hybrid") else None
        corr = None
        if self.predictor == "hybrid":
            r = self.honest_residuals()
            k = min(self.k, n)
            nb = np.argpartition(-S, k - 1, axis=1)[:, :k]
            w = np.maximum(np.take_along_axis(S, nb, axis=1), 0.0)
            corr = np.einsum("pk,pkr->pr", w, r[nb]) / (w.sum(1)[:, None] + self.shrink)
            self.last_correction = corr
        preds = []
        for _ in range(self.members):
            i = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            if self.predictor == "knn":
                preds.append(self._knn(S[:, i], Y[i], self.k)[0])
            else:
                p = self._ridge(self.Kcols[:, i], self.Kcols[L[i]][:, i], Y[i])
                preds.append(p + corr if corr is not None else p)
        P = np.stack(preds)
        if return_members:
            return P.mean(0), P.std(0), P
        return P.mean(0), P.std(0)

    def insample_r2(self) -> np.ndarray:
        """R^2 of the full-data (no bootstrap) ridge fit on the measured genes, per readout."""
        n = self.n_lab
        L = self.lab_idx[:n]
        Y = self.Y[:n]
        K = self.Kcols[L][:, :n]
        pred = self._ridge(K, K, Y)
        ybar = Y.mean(0)
        ss_tot = ((Y - ybar) ** 2).sum(0) + 1e-12
        return 1 - ((Y - pred) ** 2).sum(0) / ss_tot

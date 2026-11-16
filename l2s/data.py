"""Data rebuild from raw files (never uses the genedisco package loaders, which misalign genes)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

READOUTS = ("ifng", "il2")
DEFAULT_RAW = Path("data/raw")
DEFAULT_CACHE = Path("data/cache/schmidt_string.npz")


@dataclass
class Dataset:
    X: np.ndarray                 # (N, 799) float32
    y: dict[str, np.ndarray]      # readout -> (N,) float32
    genes: np.ndarray             # (N,) str


def _schmidt(raw_dir: Path, tag: str) -> pd.Series:
    df = pd.concat(
        [pd.read_csv(raw_dir / f"schmidt_{tag}_d{i}.gene_summary.txt", sep="\t", index_col="id") for i in (1, 2)]
    )
    return df.groupby(df.index)["pos|lfc"].mean()


def build_cache(raw_dir: Path = DEFAULT_RAW, cache_path: Path = DEFAULT_CACHE) -> Path:
    raw_dir, cache_path = Path(raw_dir), Path(cache_path)
    names = pd.read_csv(raw_dir / "string_human_genes.txt", header=None)[0].astype(str).tolist()
    V = pd.read_csv(raw_dir / "string_human_mashup_vectors_d800.txt", header=None, sep="\t").values[:, 1:]
    feat = pd.DataFrame(V.astype(np.float32), index=names)
    feat = feat[~feat.index.duplicated()]
    screens = {r: _schmidt(raw_dir, r) for r in READOUTS}
    common = sorted(set(feat.index).intersection(*[set(s.index) for s in screens.values()]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X=feat.loc[common].values.astype(np.float32),
        y_ifng=screens["ifng"].loc[common].values.astype(np.float32),
        y_il2=screens["il2"].loc[common].values.astype(np.float32),
        genes=np.array(common),
    )
    return cache_path


def load(cache_path: Path = DEFAULT_CACHE) -> Dataset:
    z = np.load(cache_path, allow_pickle=False)
    return Dataset(X=z["X"], y={"ifng": z["y_ifng"], "il2": z["y_il2"]}, genes=z["genes"])


def split(n: int, test_frac: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(n * test_frac))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def standardize(X: np.ndarray, fit_idx: np.ndarray):
    mean = X[fit_idx].mean(axis=0)
    std = X[fit_idx].std(axis=0) + 1e-8
    return ((X - mean) / std).astype(np.float32), mean, std


def sanity_checks(ds: Dataset) -> dict:
    out = {"n": len(ds.genes)}
    assert out["n"] == 15483, f"expected 15483 genes, got {out['n']}"
    assert not np.isnan(ds.X).any() and all(not np.isnan(v).any() for v in ds.y.values()), "NaN found"
    idx = {g: i for i, g in enumerate(ds.genes)}
    Xn = ds.X / (np.linalg.norm(ds.X, axis=1, keepdims=True) + 1e-9)
    nn = [str(ds.genes[j]) for j in np.argsort(-(Xn @ Xn[idx["CD3E"]]))[1:7]]
    assert {"CD3G", "CD247", "CD3D"} <= set(nn), f"CD3E neighbours wrong: {nn}"
    top = [str(g) for g in ds.genes[np.argsort(ds.y["ifng"])[:8]]]
    hit = {"ZAP70", "VAV1", "CD3G", "CD3D", "LCP2"} & set(top)
    assert len(hit) >= 3, f"IFN-g top genes wrong: {top}"
    out.update(cd3e_neighbours=nn, ifng_most_negative=top)
    return out


def signal_check(ds: Dataset, split_idx: tuple[np.ndarray, np.ndarray]) -> dict:
    from sklearn.linear_model import RidgeCV

    tr, te = split_idx
    Xs, _, _ = standardize(ds.X, tr)
    res = {}
    for r in READOUTS:
        y = ds.y[r]
        m = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(Xs[tr], y[tr])
        p = m.predict(Xs[te])
        r2 = 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
        thr = np.quantile(np.abs(y), 0.95)
        k = int(0.05 * len(te))
        top = np.argsort(-np.abs(p - y[tr].mean()))[:k]
        res[r] = {"alpha": float(m.alpha_), "r2": float(r2), "top5_precision": float((np.abs(y[te][top]) >= thr).mean()), "base_rate": 0.05}
    return res


def standardized_dataset(ds: Dataset, train_idx: np.ndarray) -> Dataset:
    """Copy of ds whose features are z-scored with statistics from the training genes only."""
    Xs, _, _ = standardize(ds.X, train_idx)
    return Dataset(X=Xs, y=ds.y, genes=ds.genes)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        p = build_cache()
        ds = load(p)
        print("N =", len(ds.genes), "X", ds.X.shape)
        print(sanity_checks(ds))
        print(signal_check(ds, split(len(ds.genes))))

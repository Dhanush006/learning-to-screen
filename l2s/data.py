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


FEATURE_SETS = ("string", "genept", "both")
GENEPT_PICKLE = "genept/GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle"
D_REF = 799  # kernel scale of STRING-only; combined features are weighted to match it


@dataclass
class Dataset:
    X: np.ndarray                 # (N, d) float32
    y: dict[str, np.ndarray]      # readout -> (N,) float32
    genes: np.ndarray             # (N,) str
    blocks: tuple = ()            # feature block sizes when several sources are concatenated


def common_cache_path(features: str) -> Path:
    return Path(f"data/cache/common_{features}.npz")


def _schmidt(raw_dir: Path, tag: str) -> pd.Series:
    df = pd.concat(
        [pd.read_csv(raw_dir / f"schmidt_{tag}_d{i}.gene_summary.txt", sep="\t", index_col="id") for i in (1, 2)]
    )
    return df.groupby(df.index)["pos|lfc"].mean()


def _string_features(raw_dir: Path) -> pd.DataFrame:
    names = pd.read_csv(raw_dir / "string_human_genes.txt", header=None)[0].astype(str).tolist()
    V = pd.read_csv(raw_dir / "string_human_mashup_vectors_d800.txt", header=None, sep="\t").values[:, 1:]
    feat = pd.DataFrame(V.astype(np.float32), index=names)
    return feat[~feat.index.duplicated()]


def _genept_features(raw_dir: Path) -> pd.DataFrame:
    """GenePT ada-002 text embeddings (1536-d). The pickle was checked to hold only a dict of float lists."""
    import pickle

    d = pickle.load(open(raw_dir / GENEPT_PICKLE, "rb"))
    keys = list(d)
    return pd.DataFrame(np.asarray([d[k] for k in keys], dtype=np.float32), index=keys)


def build_common_caches(raw_dir: Path = DEFAULT_RAW) -> dict[str, Path]:
    """Three caches (string, genept, both) on ONE gene set: STRING ∩ GenePT ∩ both screens."""
    raw_dir = Path(raw_dir)
    fs, fg = _string_features(raw_dir), _genept_features(raw_dir)
    screens = {r: _schmidt(raw_dir, r) for r in READOUTS}
    common = sorted(set(fs.index) & set(fg.index) & set(screens["ifng"].index) & set(screens["il2"].index))
    y = {f"y_{r}": screens[r].loc[common].values.astype(np.float32) for r in READOUTS}
    Xs, Xg = fs.loc[common].values, fg.loc[common].values
    out = {}
    for f, X, blocks in (("string", Xs, [Xs.shape[1]]), ("genept", Xg, [Xg.shape[1]]),
                         ("both", np.hstack([Xs, Xg]), [Xs.shape[1], Xg.shape[1]])):
        p = common_cache_path(f)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, X=X.astype(np.float32), genes=np.array(common), blocks=np.array(blocks), **y)
        out[f] = p
    return out


def build_cache(raw_dir: Path = DEFAULT_RAW, cache_path: Path = DEFAULT_CACHE) -> Path:
    """Legacy STRING-only cache on 15,483 genes (used by the first core runs)."""
    raw_dir, cache_path = Path(raw_dir), Path(cache_path)
    feat = _string_features(raw_dir)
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
    blocks = tuple(int(b) for b in z["blocks"]) if "blocks" in z.files else ()
    return Dataset(X=z["X"], y={"ifng": z["y_ifng"], "il2": z["y_il2"]}, genes=z["genes"], blocks=blocks)


def split(n: int, test_frac: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(n * test_frac))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


MANIFEST_DIR = Path("data/manifests")


def split3(n: int, test_frac: float = 0.3, val_frac: float = 0.25, seed: int = 0):
    """Split version 2: (train, val, test). Test = exactly the split() test genes (unchanged since cycle 1, so already
    inspected); validation genes are carved out of the old training genes and never used to train policies."""
    tr_old, te = split(n, test_frac, seed)
    perm = np.random.default_rng([seed, 2]).permutation(tr_old)
    n_val = int(round(n * val_frac))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val]), te


def file_md5(path: Path) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifests(ds: Dataset, parts: dict, tag: str, tau: dict, extra: dict) -> Path:
    """Gene-ID manifests (one gene per line) plus a JSON record with sizes, tau and fingerprints."""
    import json

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, idx in parts.items():
        (MANIFEST_DIR / f"{tag}_{name}.txt").write_text("\n".join(map(str, ds.genes[idx])) + "\n")
    rec = {"tag": tag, "sizes": {k: int(len(v)) for k, v in parts.items()}, "tau": tau, **extra}
    p = MANIFEST_DIR / f"{tag}.json"
    p.write_text(json.dumps(rec, indent=2))
    return p


def proxy_threshold(y: np.ndarray, train_idx: np.ndarray, hit_frac: float = 0.05) -> float:
    """Training-fixed |y| threshold for observable 'proxy hits' (never computed from a campaign's unmeasured pool)."""
    return float(np.quantile(np.abs(y[train_idx]), 1 - hit_frac))


# ----- reserved independent screens (evaluated once, with frozen choices) -------------------------------------------
INDEPENDENT = {
    # name: (csv inside the GeneDisco 1.0.5 wheel, gene column, value transform as in the GeneDisco loader)
    "tau": ("sanchezetal2021_21days.csv", "Symbol", lambda df: -df["RSA_Down"].astype(float)),
    "sars": ("zhu_2021_sarscov2_host_factors.csv", "id", lambda df: -np.log(df["pos|score"].astype(float))),
}


def independent_cache_path(name: str) -> Path:
    return Path(f"data/cache/indep_{name}.npz")


def build_independent(name: str, raw_dir: Path = DEFAULT_RAW, calib_frac: float = 0.1, seed: int = 0) -> Path:
    """Cache one reserved screen on STRING ∩ GenePT ∩ screen genes. A calib_frac subset of genes is set aside to fix
    the proxy threshold tau and never enters a campaign pool."""
    import glob
    import zipfile

    fname, gcol, fn = INDEPENDENT[name]
    whl = glob.glob(str(Path(raw_dir) / "genedisco_wheel" / "genedisco-1.0.5-*.whl"))[0]
    with zipfile.ZipFile(whl) as z:
        raw = z.read(f"genedisco/datasets/screens/{fname}").decode("utf-8-sig")
    import io

    df = pd.read_csv(io.StringIO(raw))
    y = pd.Series(fn(df).values, index=df[gcol].astype(str)).groupby(level=0).mean().dropna()
    fs, fg = _string_features(Path(raw_dir)), _genept_features(Path(raw_dir))
    common = sorted(set(fs.index) & set(fg.index) & set(y.index))
    X = np.hstack([fs.loc[common].values, fg.loc[common].values]).astype(np.float32)
    perm = np.random.default_rng([seed, 7]).permutation(len(common))
    n_cal = int(round(calib_frac * len(common)))
    p = independent_cache_path(name)
    np.savez(p, X=X, genes=np.array(common), blocks=np.array([fs.shape[1], fg.shape[1]]),
             **{f"y_{name}": y.loc[common].values.astype(np.float32)}, calib=np.sort(perm[:n_cal]),
             pool_genes=np.sort(perm[n_cal:]))
    return p


def load_independent(name: str):
    z = np.load(independent_cache_path(name), allow_pickle=False)
    ds = Dataset(X=z["X"], y={name: z[f"y_{name}"]}, genes=z["genes"], blocks=tuple(int(b) for b in z["blocks"]))
    return ds, z["calib"], z["pool_genes"]


def standardize_with_reference(ds_new: Dataset, ds_ref: Dataset, ref_train_idx: np.ndarray) -> Dataset:
    """Standardise a new screen's features with the reference (training-gene) statistics and block weights."""
    mean = ds_ref.X[ref_train_idx].mean(axis=0)
    std = ds_ref.X[ref_train_idx].std(axis=0) + 1e-8
    Xs = ((ds_new.X - mean) / std).astype(np.float32)
    if len(ds_ref.blocks) > 1:
        start = 0
        for d in ds_ref.blocks:
            Xs[:, start:start + d] *= np.sqrt(D_REF / (len(ds_ref.blocks) * d))
            start += d
    return Dataset(X=Xs, y=ds_new.y, genes=ds_new.genes, blocks=ds_new.blocks)


def standardize(X: np.ndarray, fit_idx: np.ndarray):
    mean = X[fit_idx].mean(axis=0)
    std = X[fit_idx].std(axis=0) + 1e-8
    return ((X - mean) / std).astype(np.float32), mean, std


def sanity_checks(ds: Dataset, expected_n: int = 15483, min_cd3_neighbours: int = 3) -> dict:
    out = {"n": len(ds.genes)}
    assert out["n"] == expected_n, f"expected {expected_n} genes, got {out['n']}"
    assert not np.isnan(ds.X).any() and all(not np.isnan(v).any() for v in ds.y.values()), "NaN found"
    idx = {g: i for i, g in enumerate(ds.genes)}
    Xn = ds.X / (np.linalg.norm(ds.X, axis=1, keepdims=True) + 1e-9)
    nn = [str(ds.genes[j]) for j in np.argsort(-(Xn @ Xn[idx["CD3E"]]))[1:7]]
    assert len({"CD3G", "CD247", "CD3D"} & set(nn)) >= min_cd3_neighbours, f"CD3E neighbours wrong: {nn}"
    top = [str(g) for g in ds.genes[np.argsort(ds.y["ifng"])[:8]]]
    hit = {"ZAP70", "VAV1", "CD3G", "CD3D", "LCP2"} & set(top)
    assert len(hit) >= 3, f"IFN-g top genes wrong: {top}"
    out.update(cd3e_neighbours=nn, ifng_most_negative=top)
    return out


def signal_check(ds: Dataset, split_idx: tuple[np.ndarray, np.ndarray]) -> dict:
    from sklearn.linear_model import RidgeCV

    tr, te = split_idx
    Xs = standardized_dataset(ds, tr).X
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
    """Copy of ds whose features are z-scored with statistics from the training genes only.

    With several blocks, block b is weighted by sqrt(D_REF / (n_blocks * d_b)), so every source contributes the
    same share to the linear kernel and the total kernel scale matches STRING-only (λ grids stay comparable)."""
    Xs, _, _ = standardize(ds.X, train_idx)
    if len(ds.blocks) > 1:
        start = 0
        for d in ds.blocks:
            Xs[:, start:start + d] *= np.sqrt(D_REF / (len(ds.blocks) * d))
            start += d
    return Dataset(X=Xs, y=ds.y, genes=ds.genes, blocks=ds.blocks)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build-independent":
        for nm in INDEPENDENT:
            p = build_independent(nm)
            ds, cal, pg = load_independent(nm)
            print(nm, "genes", len(ds.genes), "calibration", len(cal), "pool genes", len(pg), "md5", file_md5(p))
    if cmd == "build-common":
        paths = build_common_caches()
        for f, p in paths.items():
            ds = load(p)
            need = {"string": 3, "genept": 1, "both": 2}[f]
            print(f, "N =", len(ds.genes), "X", ds.X.shape, sanity_checks(ds, len(ds.genes), need))
            print("  signal", signal_check(ds, split(len(ds.genes))))
    if cmd == "build":
        p = build_cache()
        ds = load(p)
        print("N =", len(ds.genes), "X", ds.X.shape)
        print(sanity_checks(ds))
        print(signal_check(ds, split(len(ds.genes))))

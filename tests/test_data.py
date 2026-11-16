import numpy as np
import pytest

from l2s import data

pytestmark = pytest.mark.skipif(not data.DEFAULT_CACHE.exists(), reason="run `python -m l2s.data build` first")


@pytest.fixture(scope="module")
def ds():
    return data.load()


def test_shapes_and_sanity(ds):
    out = data.sanity_checks(ds)
    assert out["n"] == 15483
    assert ds.X.shape == (15483, 799)


def test_split_deterministic_disjoint():
    a, b = data.split(1000), data.split(1000)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    assert not set(a[0]) & set(a[1]) and len(a[0]) + len(a[1]) == 1000


def test_standardize_uses_fit_idx_only():
    X = np.random.default_rng(0).normal(size=(100, 5)).astype(np.float32)
    idx = np.arange(50)
    _, m, s = data.standardize(X, idx)
    assert np.allclose(m, X[:50].mean(0)) and np.allclose(s, X[:50].std(0) + 1e-8)


def test_block_weighting_matches_kernel_scale():
    X = np.random.default_rng(0).normal(size=(200, 30)).astype(np.float32)
    ds2 = data.Dataset(X=X, y={}, genes=np.arange(200).astype(str), blocks=(10, 20))
    Xs = data.standardized_dataset(ds2, np.arange(200)).X
    a = (Xs[:, :10] ** 2).sum(1).mean()
    b = (Xs[:, 10:] ** 2).sum(1).mean()
    assert np.isclose(a, data.D_REF / 2, rtol=1e-3) and np.isclose(b, data.D_REF / 2, rtol=1e-3)


@pytest.mark.skipif(not data.common_cache_path("both").exists(), reason="run `python -m l2s.data build-common`")
def test_common_caches_share_genes():
    g = [data.load(data.common_cache_path(f)).genes for f in data.FEATURE_SETS]
    assert all((x == g[0]).all() for x in g)

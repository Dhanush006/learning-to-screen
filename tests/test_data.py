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

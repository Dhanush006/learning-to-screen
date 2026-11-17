import time

import numpy as np
from sklearn.linear_model import Ridge

from l2s.surrogate import KernelRidgeEnsemble


def _toy(P=300, d=40, seed=0):
    r = np.random.default_rng(seed)
    return r.normal(size=(P, d)), r.normal(size=(P, 2))


def test_matches_sklearn_ridge():
    X, Y = _toy()
    lab = np.arange(0, 60)
    s = KernelRidgeEnsemble(members=1, lam=5.0, bootstrap=False)
    s.begin_episode(X, 2)
    s.add_labels(lab[:30], Y[lab[:30]])
    s.add_labels(lab[30:], Y[lab[30:]])
    mu, sd = s.fit_predict(np.random.default_rng(0))
    # sklearn centres X; kernel form with an un-centred linear kernel has no intercept on X,
    # so compare against Ridge(fit_intercept=False) on y-centred targets.
    ybar = Y[lab].mean(0)
    ref = Ridge(alpha=5.0, fit_intercept=False).fit(X[lab], Y[lab] - ybar).predict(X) + ybar
    assert np.allclose(mu, ref, atol=1e-4)
    assert np.allclose(sd, 0)


def test_incremental_gram():
    X, Y = _toy()
    s = KernelRidgeEnsemble()
    s.begin_episode(X, 2)
    a, b = np.array([3, 7, 9]), np.array([1, 2])
    s.add_labels(a, Y[a]); s.add_labels(b, Y[b])
    lab = np.concatenate([a, b])
    assert np.allclose(s.Kcols[:, :5], X @ X[lab].T)


def test_multi_rhs_equals_single():
    X, Y = _toy()
    lab = np.arange(50)
    both = KernelRidgeEnsemble(members=1, bootstrap=False)
    both.begin_episode(X, 2); both.add_labels(lab, Y[lab])
    mu2, _ = both.fit_predict(np.random.default_rng(0))
    for r in range(2):
        one = KernelRidgeEnsemble(members=1, bootstrap=False)
        one.begin_episode(X, 1); one.add_labels(lab, Y[lab][:, [r]])
        mu1, _ = one.fit_predict(np.random.default_rng(0))
        assert np.allclose(mu1[:, 0], mu2[:, r])


def test_speed_and_shapes():
    r = np.random.default_rng(0)
    X = r.normal(size=(3000, 799)).astype(np.float32)
    Y = r.normal(size=(352, 2))
    s = KernelRidgeEnsemble()
    s.begin_episode(X, 2)
    s.add_labels(np.arange(352), Y)
    t = time.perf_counter()
    mu, sd = s.fit_predict(np.random.default_rng(1))
    dt = time.perf_counter() - t
    assert mu.shape == sd.shape == (3000, 2)
    limit = 0.05 * float(__import__("os").environ.get("L2S_SPEED_FACTOR", 1))  # laptop target; scale on slow nodes
    assert dt < limit, f"fit_predict took {dt*1000:.1f} ms"
    print(f"fit_predict {dt*1000:.1f} ms")

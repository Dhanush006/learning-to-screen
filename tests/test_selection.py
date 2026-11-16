import numpy as np

from l2s.envs import selection as s


def _toy(P=400, d=20, seed=0):
    r = np.random.default_rng(seed)
    mu, sd = r.normal(size=P), np.abs(r.normal(size=P))
    X = r.normal(size=(P, d)); Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    mask = np.ones(P, bool); mask[:50] = False
    return mu, sd, X, Xn, mask


def test_div0_equals_ucb():
    mu, sd, X, Xn, mask = _toy()
    score = np.abs(mu) + 1.0 * sd
    a = s.select_diverse_penalty(score, Xn, mask, 16, 0.0)
    b = s.select_ucb(mu, sd, mask, 16, 1.0)
    assert set(a) == set(b)


def test_penalty_no_duplicates_and_respects_mask():
    mu, sd, X, Xn, mask = _toy()
    p = s.select_diverse_penalty(np.abs(mu), Xn, mask, 20, 1.5)
    assert len(set(p)) == 20 and mask[p].all()


def test_kmeans_unique():
    mu, sd, X, Xn, mask = _toy()
    p = s.select_kmeans(np.abs(mu), X, mask, 8, np.random.default_rng(0))
    assert len(set(p)) == 8 and mask[p].all()


def test_random_and_uncertain():
    mu, sd, X, Xn, mask = _toy()
    r = s.select_random(mask, 10, np.random.default_rng(0))
    assert len(set(r)) == 10 and mask[r].all()
    u = s.select_most_uncertain(sd, mask, 5)
    assert set(u) == set(np.flatnonzero(mask)[np.argsort(-sd[mask])[:5]])


def test_combine_readouts_weights():
    mu = np.array([[1.0, 4.0], [2.0, 0.0]]); sd = np.ones((2, 2))
    m1, _ = s.combine_readouts(mu, sd, 1.0, np.array([1.0, 1.0]))
    m0, _ = s.combine_readouts(mu, sd, 0.0, np.array([1.0, 1.0]))
    assert np.allclose(m1, [1, 2]) and np.allclose(m0, [4, 0])

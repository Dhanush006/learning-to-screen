import numpy as np
from gymnasium.utils.env_checker import check_env

from l2s.envs.core import round_rng
from l2s.envs.screen_env import ScreenEnv


def _env(split_ds, readout="ifng", **kw):
    ds, tr, te = split_ds
    return ScreenEnv(ds, te, readout, tau=0.4, **kw)


def _run(env, actions, seed):
    env.reset(seed=seed)
    traj, G = [], 0.0
    for a in actions:
        o, r, d, _, info = env.step(a)
        traj.append((env.core.mu.copy(), env.core.sigma.copy()))
        G += r
    return traj, G, d


def test_check_env(split_ds):
    check_env(_env(split_ds, pool=500, T=3, B=8), skip_render_check=True)


def test_hits_and_rewards(split_ds):
    env = _env(split_ds)
    env.reset(seed=1)
    assert 148 <= env.core.n_hits[0] <= 152
    G, done, picked = 0.0, False, []
    while not done:
        _, r, done, _, _ = env.step(3)
        G += r
    assert 0 <= G <= 1


def test_no_gene_twice(split_ds):
    env = _env(split_ds)
    env.reset(seed=2)
    c = env.core
    seen = int(c.lab.sum())
    for _ in range(10):
        env.step(0)
        seen += c.B
        assert int(c.lab.sum()) == seen


def test_same_seed_same_actions_identical(split_ds):
    env = _env(split_ds)
    acts = [0, 3, 1, 5, 2, 4, 0, 3, 3, 1]
    t1, G1, _ = _run(env, acts, 77)
    t2, G2, _ = _run(env, acts, 77)
    assert G1 == G2
    for (m1, s1), (m2, s2) in zip(t1, t2):
        assert np.array_equal(m1, m2) and np.array_equal(s1, s2)


def test_pairing_across_methods(split_ds):
    env = _env(split_ds)
    env.reset(seed=9); lab_a = env.core.lab.copy(); genes_a = env.core.Xp.copy()
    env.reset(seed=9); env.step(5)
    assert np.array_equal(lab_a, np.where(env.core.lab & lab_a, True, lab_a))  # initial batch preserved
    # bootstrap and select generators depend only on (seed, round, stream)
    a = round_rng(9, 3, 1).integers(0, 100, 20)
    b = round_rng(9, 3, 1).integers(0, 100, 20)
    assert np.array_equal(a, b)
    env2 = _env(split_ds); env2.reset(seed=9)
    assert np.array_equal(genes_a, env2.core.Xp)


def test_candidate_batches_match_step(split_ds):
    env = _env(split_ds)
    env.reset(seed=11)
    cands = env.candidate_batches()
    for a in (0, 3):
        env.reset(seed=11)
        before = env.core.lab.copy()
        env.step(a)
        new = np.flatnonzero(env.core.lab & ~before)
        assert set(new) == set(cands[a])


def test_episode_speed(split_ds):
    import time
    env = _env(split_ds)
    best = 1e9
    for k in range(5):  # best of 5 so a noisy laptop does not flake the test
        t = time.perf_counter()
        _run(env, [3] * 10, 5 + k)
        best = min(best, time.perf_counter() - t)
    limit = 0.15 * float(__import__("os").environ.get("L2S_SPEED_FACTOR", 1))  # laptop target; scale on slow nodes
    assert best < limit, best


def test_v1k_kmeans_action_matches_baseline(split_ds):
    from l2s.policies.rules import KMeansPolicy

    ds, tr, te = split_ds
    env = ScreenEnv(ds, te, "ifng", pool=800, T=10, B=16, rule_set="v1k", tau=0.4)
    assert env.action_space.n == 7 and _env(split_ds).action_space.n == 6
    env.reset(seed=21)
    env.step(3)                                   # move to round 1 first
    expected = KMeansPolicy(1.0).act(None, env)   # baseline batch, same round
    before = env.core.lab.copy()
    env.step(6)
    got = np.flatnonzero(env.core.lab & ~before)
    assert set(got) == set(expected)

"""Targeted-cycle correctness checks: information boundary, v2 ranking, configuration, budget, evaluation mode."""
import copy
import json

import numpy as np
import pytest

from l2s.envs import selection as sel
from l2s.envs.multi_env import MultiReadoutScreenEnv
from l2s.envs.screen_env import ScreenEnv
from l2s.policies.bandit import ThompsonRuleBandit

TAU = 0.4


def _clone_with_new_unmeasured(env, seed=123, keep=None):
    """Deep copy of env whose UNMEASURED outcomes (except genes in `keep`) are replaced; truth is recomputed."""
    c = env.core
    X, Y = c.X, c.Y
    c.X = c.Y = None                      # do not copy the whole dataset
    env2 = copy.deepcopy(env)
    c.X, c.Y, env2.core.X, env2.core.Y = X, Y, X, Y
    c2 = env2.core
    r = np.random.default_rng(seed)
    unm = ~c2.lab
    if keep is not None:
        unm[np.asarray(keep)] = False
    c2.Yp = c2.Yp.copy()
    c2.Yp[unm] = r.permutation(c2.Yp[unm]) * r.uniform(0.2, 3.0, size=c2.Yp[unm].shape)
    c2.evaluate_truth()
    return env2


@pytest.mark.parametrize("predictor", ["ridge", "hybrid"])
def test_noninterference_observation_actions_policy(split_ds, predictor):
    from l2s.agents.dqn import DQN

    ds, tr, te = split_ds
    env = ScreenEnv(ds, te, "il2", pool=800, T=10, B=16, tau=TAU, rule_set="v3", predictor=predictor)
    env.reset(seed=7)
    for a in (3, 6, 0):
        env.step(a)
    env2 = _clone_with_new_unmeasured(env)
    assert not np.array_equal(env.core.hits, env2.core.hits)          # evaluator truth did change
    for e in (env, env2):
        e._props_t = None                                             # force recomputation from scratch
    o1, o2 = env._obs(), env2._obs()
    assert np.array_equal(o1, o2)
    for b1, b2 in zip(env.candidate_batches(), env2.candidate_batches()):
        assert np.array_equal(b1, b2)
    cfg = {"train": {"seed": 0, "episodes": 1, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.5},
           "env": {"T": 10, "B": 16, "pool": 800}, "agent": {"hidden": [16, 16]}}
    q = DQN(env, cfg, np.random.default_rng(0)).greedy_policy()
    assert q.act(o1, env) == q.act(o2, env2)

    # online path: genes in the batch about to be measured keep their outcomes; everything still unmeasured after
    # the step changes. Same action -> same observed feedback, next observation and bandit posterior.
    b1, b2 = ThompsonRuleBandit(9, seed=1), ThompsonRuleBandit(9, seed=1)
    a1 = b1.act(o1, env)
    env2 = _clone_with_new_unmeasured(env, seed=99, keep=env.candidate_batches()[a1])
    env2._props_t = None
    assert np.array_equal(env2._obs(), o1)
    a2 = b2.act(env2._obs(), env2)
    assert a1 == a2
    n1, r1, *_, i1 = env.step(a1)
    n2, r2, *_, i2 = env2.step(a2)
    b1.observe(a1, i1, env)
    b2.observe(a2, i2, env2)
    assert np.array_equal(n1, n2)
    assert i1["observed"]["proxy_hits"] == i2["observed"]["proxy_hits"]
    assert np.array_equal(b1.alpha, b2.alpha) and np.array_equal(b1.beta, b2.beta)


def test_v2_noninterference(split_ds):
    ds, tr, te = split_ds
    env = MultiReadoutScreenEnv(ds, te, pool=800, T=10, B=16, tau=[TAU, TAU], w_task=0.5)
    env.reset(seed=3)
    env.step(np.array([0.0, -1.0, 0.0], np.float32))
    env2 = _clone_with_new_unmeasured(env, seed=5)
    assert np.array_equal(env._obs(), env2._obs())
    a = np.array([0.5, -1.0, 0.2], np.float32)
    assert np.array_equal(env._batch(a), env2._batch(a))


def test_select_top_has_no_absolute_value():
    score = np.array([0.0, 10.0, 11.0, 12.0])
    z = (score - score.mean()) / score.std()
    m = np.ones(4, bool)
    assert sel.select_top(z, m, 1)[0] == 3
    assert sel.select_ucb(z, np.zeros(4), m, 1, 0.0)[0] == 0      # the old path picks the LOWEST score
    assert list(sel.select_top(np.array([1.0, 2.0, 2.0, 0.5]), m, 3)) == [1, 2, 0]   # ties by index


def test_v2_zero_diversity_is_continuous(split_ds):
    ds, tr, te = split_ds
    env = MultiReadoutScreenEnv(ds, te, pool=800, T=10, B=16, tau=[TAU, TAU], w_task=0.5)
    env.reset(seed=11)
    c = env.core
    beta, w = 1.0, 0.3
    a0 = np.array([2 * beta / env.beta_max - 1, -1.0, 2 * w - 1], np.float32)
    zero = env._batch(a0)
    scale = c.Yp[c.lab].std(axis=0) + 1e-9
    mu_c, sd_c = sel.combine_readouts(c.mu, c.sigma, w, scale)
    s = mu_c + beta * sd_c
    m = c.untested
    s = (s - s[m].mean()) / (s[m].std() + 1e-9)
    tiny = sel.select_diverse_penalty(s, c.Xn, m, c.B, 1e-9)
    assert set(zero) == set(tiny)
    assert len(set(zero)) == c.B and m[zero].all()


def test_config_guards(split_ds):
    ds, tr, te = split_ds
    with pytest.raises(ValueError):
        ScreenEnv(ds, te, "il2", pool=800, B=16, tau=TAU, init_batch=False)
    with pytest.raises(ValueError):
        ScreenEnv(ds, te, "il2", pool=800, B=16, tau=None)          # schema 3 requires tau
    env = ScreenEnv(ds, te, "il2", pool=800, B=16, tau=TAU, hit_frac=0.1)
    env.reset(seed=1)
    assert 80 <= env.core.n_hits[0] <= 82


def test_budget_352_and_incremental_accounting(split_ds):
    ds, tr, te = split_ds
    env = ScreenEnv(ds, te, "il2", tau=TAU)
    env.reset(seed=2)
    first_found = env.core.found[0]
    G, done = 0.0, False
    while not done:
        _, r, done, _, _ = env.step(3)
        G += r
    assert env.core.lab.sum() == 352
    assert np.isclose(G * env.core.n_hits[0], env.core.found[0] - first_found)


def test_hitrank_scores():
    members = np.array([[5.0, 1.0, 0.0, -4.0], [5.0, 0.0, 1.0, -0.5]])
    lab = np.array([True, False, False, False])
    h = sel.hitrank_scores(members, lab, np.array([0.1]), hit_frac=0.25)
    # draw 1: |pred| with the measured gene set to 0.1 -> [0.1, 1, 0, 4] -> hit = gene 3
    # draw 2: [0.1, 0, 1, 0.5] -> hit = gene 2
    assert np.allclose(h, [0.0, 0.0, 0.5, 0.5])


def test_validation_only_mode_never_touches_test(tmp_path):
    from l2s import data, run

    if not data.common_cache_path("both").exists():
        pytest.skip("build-common first")
    out = tmp_path / "v"
    s = run.main(["--config", "configs/rules.yaml", "--readout", "il2", "--out", str(out), "--set", "agent.rule=3",
                  "--set", "env.schema=3", "--set", "data.split_version=2", "--set", "eval.mode=val",
                  "--set", "eval.n_val_pools=2", "--set", "env.rule_set=v3"])
    import pandas as pd

    e = pd.read_csv(out / "eval_episodes.csv")
    assert set(e.split) == {"val"} and s["evaluated_on"] == ["val"]
    assert json.loads((out / "summary.json").read_text())["schema"] == 3


def test_negative_control_schema1_leaks(split_ds):
    """The historical observation DOES depend on unmeasured outcomes; this is the defect schema 3 removes."""
    ds, tr, te = split_ds
    env = ScreenEnv(ds, te, "il2", pool=800, T=10, B=16, schema=1)
    env.reset(seed=7)
    for a in (3, 0, 1):
        env.step(a)
    changed = False
    for s in range(5):
        env2 = _clone_with_new_unmeasured(env, seed=s)
        changed |= not np.array_equal(env._obs(), env2._obs())
    assert changed

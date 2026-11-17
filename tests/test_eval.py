import numpy as np

from l2s import evaluation as ev
from l2s.envs.screen_env import ScreenEnv
from l2s.policies.bandit import ThompsonRuleBandit
from l2s.policies.rules import FixedRulePolicy


def _factory(split_ds):
    ds, tr, te = split_ds
    return lambda: ScreenEnv(ds, te, "ifng", pool=800, T=10, B=16, tau=0.4)


def test_pairing_and_summary(split_ds):
    f = _factory(split_ds)
    seeds = ev.make_pool_seeds("test", 4)
    a = ev.evaluate(FixedRulePolicy(0), f, seeds)
    b = ev.evaluate(FixedRulePolicy(3), f, seeds)
    a0, b0 = a[a.t == 0].reset_index(drop=True), b[b.t == 0].reset_index(drop=True)
    assert (a0.pool_seed == b0.pool_seed).all() and np.allclose(a0.cum_found_ifng, b0.cum_found_ifng)
    s = ev.summarize(a)
    assert len(s["curve"]) == 11 and 0 <= s["auc"] <= 1
    d = ev.paired_diff(b, a)
    assert d["ci95"][0] <= d["mean"] <= d["ci95"][1]


def test_bootstrap_reproducible():
    x = np.random.default_rng(0).normal(size=50)
    assert ev.bootstrap_se(x) == ev.bootstrap_se(x)


def test_bandit_updates(split_ds):
    f = _factory(split_ds)
    pol = ThompsonRuleBandit(seed=0)
    ev.evaluate(pol, f, ev.make_pool_seeds("test", 1))
    assert (pol.alpha + pol.beta).sum() > 12

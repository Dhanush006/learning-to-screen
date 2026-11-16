import numpy as np
import pytest

from l2s.agents.tabular import TabularQ, discretize
from l2s.envs.screen_env import ScreenEnv

CFG = {"train": {"seed": 0, "episodes": 3, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.5},
       "env": {"T": 10, "B": 16, "pool": 800}, "agent": {"scheme": "proto"}}


@pytest.mark.parametrize("scheme,n", [("proto", 2), ("rich", 4)])
def test_discretize_hashable_in_range(scheme, n):
    r = np.random.default_rng(0)
    for _ in range(50):
        raw = r.uniform(0, 1, 12).astype(np.float32)
        raw[0] = r.integers(0, 11) / 10
        s = discretize(raw, scheme, T=10, B=16, pool=800)
        hash(s)
        assert len(s) == n and 0 <= s[0] <= 10 and 0 <= s[1] <= 3
        if scheme == "rich":
            assert 0 <= s[2] <= 2 and 0 <= s[3] <= 2


@pytest.mark.parametrize("on_policy", [False, True])
def test_tabular_trains_and_acts(split_ds, on_policy):
    ds, tr, te = split_ds
    env = ScreenEnv(ds, tr, "ifng", pool=800, T=10, B=16)
    cfg = {**CFG, "agent": {"scheme": "proto"}}
    ag = TabularQ(env, cfg, np.random.default_rng(0), on_policy=on_policy)
    logs = [ag.train_episode() for _ in range(3)]
    assert len(logs) == 3 and all(0 <= l["return"] <= 1 for l in logs)
    pol = ag.greedy_policy()
    env.reset(seed=1)
    assert pol.act(None, env) in range(6)


def test_dqn_trains_acts_and_roundtrips(split_ds, tmp_path):
    from l2s.agents.dqn import DQN

    ds, tr, te = split_ds
    env = ScreenEnv(ds, tr, "ifng", pool=800, T=10, B=16)
    cfg = {**CFG, "agent": {"learning_starts": 20, "batch": 16, "target_every": 10, "hidden": [16, 16]}}
    ag = DQN(env, cfg, np.random.default_rng(0))
    logs = [ag.train_episode() for _ in range(4)]
    assert all(0 <= l["return"] <= 1 for l in logs) and np.isfinite(logs[-1]["loss"])
    obs, _ = env.reset(seed=3)
    a = ag.greedy_policy().act(obs, env)
    assert a in range(6)
    ag.save(tmp_path / "p.pkl")
    ag2 = DQN(env, cfg, np.random.default_rng(1))
    ag2.load(tmp_path / "p.pkl")
    assert ag2.act(obs) == a

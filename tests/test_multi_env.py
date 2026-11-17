import numpy as np
from gymnasium.utils.env_checker import check_env

from l2s.envs.multi_env import MultiReadoutScreenEnv
from l2s.policies.rules import FixedV2Policy


def _env(split_ds, **kw):
    ds, tr, te = split_ds
    return MultiReadoutScreenEnv(ds, te, tau=[0.4, 0.4], **kw)


def test_check_env(split_ds):
    check_env(_env(split_ds, pool=500, T=3, B=8), skip_render_check=True)


def test_rewards_bounded_and_w_constant(split_ds):
    env = _env(split_ds)
    env.reset(seed=4)
    w0, G, per = env.w_task, 0.0, np.zeros(2)
    done = False
    while not done:
        _, r, done, _, info = env.step(np.array([0.0, -1.0, 0.0], np.float32))
        assert env.w_task == w0
        G += r
        per += np.array(info["new_hits_r"]) / env.core.n_hits
    assert 0 <= G <= 1 and (per <= 1).all()
    assert np.isclose(G, w0 * per[0] + (1 - w0) * per[1])


def test_w_task_options_and_uniform_is_seeded(split_ds):
    env = _env(split_ds)
    env.reset(seed=5, options={"w_task": 0.25})
    assert env.w_task == 0.25
    env.reset(seed=6); a = env.w_task
    env.reset(seed=6); assert env.w_task == a


def test_decode_bounds_and_fixed_policy_roundtrip(split_ds):
    env = _env(split_ds)
    assert env.decode([-1, -1, -1]) == (0.0, 0.0, 0.0)
    assert env.decode([1, 1, 1]) == (env.beta_max, env.div_max, 1.0)
    env.reset(seed=1, options={"w_task": 0.3})
    b, d, w = env.decode(FixedV2Policy(2.0, 0.5, "task").act(None, env))
    assert np.allclose([b, d, w], [2.0, 0.5, 0.3])

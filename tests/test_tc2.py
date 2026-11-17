"""TC2 checks for the on-policy learners: information boundary, action mapping, round numbering, targets,
detached advantages, valid probabilities, finite gradients, reward accounting, and a toy delayed-reward problem.
The toy problem is an implementation check only, not evidence about screening."""
import copy

import numpy as np
import pytest
import torch

from l2s.torchsim import core, pg, select, vec

ACTIONS = [0, 1, 2, 3, 4, 5, 6, 8]


@pytest.fixture(scope="module")
def small():
    r = np.random.default_rng(0)
    X = r.normal(size=(500, 24)).astype(np.float32)
    y = (X[:, :3].sum(1) + r.normal(size=500)).astype(np.float32)
    return core.build_shared(X, y, "cpu"), np.arange(500)


def _env(small):
    (Xg, G, gn, y), genes = small
    bc = core.BatchCore(Xg, G, gn, y, tau=1.5, pool=300, T=4, B=8, members=3, predictor="hybrid", k=16, shrink=2.0)
    return vec.BatchScreenEnv(bc, "full", None, None, actions=ACTIONS), genes


def _clone_unmeasured(env, seed=5):
    c = env.core
    shared = {k: getattr(c, k) for k in ("Xg", "G", "gnorm", "y") if hasattr(c, k)}
    for k in shared:
        setattr(c, k, None)
    env2 = copy.deepcopy(env)
    for k, v in shared.items():
        setattr(c, k, v)
        setattr(env2.core, k, v)
    c2 = env2.core
    g = torch.Generator().manual_seed(seed)
    unm = ~c2.lab
    c2.Yp = c2.Yp.clone()
    c2.Yp[unm] = c2.Yp[unm][torch.randperm(int(unm.sum()), generator=g)] * 3
    thr = torch.quantile(c2.Yp.abs(), 1 - c2.hit_frac, dim=1)
    c2.hits = c2.Yp.abs() >= thr[:, None]
    return env2


@pytest.mark.parametrize("algo,mask", [("reinforce", "full"), ("a2c", "full"), ("a2c", "clock")])
def test_noninterference_actor_critic_teacher(small, algo, mask):
    env, genes = _env(small)
    env.reset([1, 2, 3], genes)
    for a in (0, 3):
        env.step(torch.full((3,), a))
    env2 = _clone_unmeasured(env)
    assert not torch.equal(env.core.hits, env2.core.hits)               # evaluator truth changed
    o1, o2 = env._obs(), env2._obs()
    assert torch.equal(o1, o2) and torch.equal(env.props, env2.props)
    ag = pg.PGAgent(o1.shape[-1], 8, algo, 1e-3, 1.0, mask, seed=3)
    assert torch.equal(ag.logits(o1), ag.logits(o2)) and torch.equal(ag.value(o1), ag.value(o2))
    ag.gen.manual_seed(11)
    s1 = ag.act(o1, greedy=False)
    ag.gen.manual_seed(11)
    s2 = ag.act(o2, greedy=False)
    assert torch.equal(s1, s2)                                           # fixed-RNG sampled actions
    sch = vec.schedule(0, 2, 3)
    assert torch.equal(sch(o1, env), sch(o2, env2))                      # teacher labels depend on the round only


def test_action_index_mapping(small):
    env, genes = _env(small)
    env.reset([4, 5], genes)
    full = select.proposals(env.core)
    assert env.A == 8 and env.actions == ACTIONS
    for i, p in enumerate(ACTIONS):
        assert torch.equal(env.props[:, i], full[:, p])
    assert torch.equal(env.props[:, 7], select.local(env.core, 16))     # policy index 7 = local16


def test_schedule_round_numbering(small):
    env, genes = _env(small)
    obs = env.reset([6], genes)
    sch, seen = vec.schedule(0, 2, 3), []
    done = False
    while not done:
        seen.append((env.core.t, int(sch(obs, env)[0])))
        obs, _, done, _ = env.step(sch(obs, env))
    # the initial random batch is not a decision: decisions are core.t = 0..T-1, the first two are random (0)
    assert seen == [(0, 0), (1, 0), (2, 3), (3, 3)]


def test_targets_terminal_mask_and_gamma():
    R = torch.tensor([[1.0], [2.0], [3.0]])
    D = torch.tensor([[0.0], [0.0], [1.0]])
    V2 = torch.tensor([[10.0], [20.0], [99.0]])
    assert torch.allclose(pg.compute_targets(R, V2, D, "reinforce", 1.0), torch.tensor([[6.0], [5.0], [3.0]]))
    assert torch.allclose(pg.compute_targets(R, V2, D, "reinforce", 0.0), R)
    assert torch.allclose(pg.compute_targets(R, V2, D, "a2c", 1.0), torch.tensor([[11.0], [22.0], [3.0]]))
    assert torch.allclose(pg.compute_targets(R, V2, D, "a2c", 0.0), R)


@pytest.mark.parametrize("algo", ["reinforce", "a2c"])
def test_update_detached_probabilities_finite(small, algo):
    env, genes = _env(small)
    ag = pg.PGAgent(32 if env.raw is None else env.raw.shape[-1], 8, algo, 1e-3, 1.0, seed=1, n_envs=4)
    env.reset([0], genes)
    ag = pg.PGAgent(env.raw.shape[-1], 8, algo, 1e-3, 1.0, seed=1, n_envs=4)
    O, A, R, O2, D = ag.rollout(env, genes, [10, 11, 12, 13])
    p = torch.softmax(ag.logits(O.reshape(-1, O.shape[-1])), -1)
    assert torch.allclose(p.sum(-1), torch.ones(len(p))) and (p >= 0).all()
    info = ag.update(O, A, R, O2, D)
    assert ag.last_adv_requires_grad is False
    assert np.isfinite(info["grad_norm_actor"]) and np.isfinite(info["grad_norm_critic"])
    assert ag.updates == 1 and float(D[-1].min()) == 1.0 and float(D[:-1].max()) == 0.0


def test_gamma1_return_equals_incremental_hits(small):
    env, genes = _env(small)
    ag = pg.PGAgent(32, 8, "reinforce", 1e-3, 1.0, seed=0)
    env.reset([0], genes)
    ag = pg.PGAgent(env.raw.shape[-1], 8, "reinforce", 1e-3, 1.0, seed=0)
    found0 = None
    obs = env.reset([7, 8], genes)
    found0 = env.core.found.clone()
    O, A, R, O2, D = ag.rollout(env, genes, [7, 8])
    G0 = pg.discounted_returns(R * 100.0, 1.0)[0] / 100.0              # undo the reward scale
    assert torch.allclose(G0 * env.core.n_hits, env.core.found - found0, atol=1e-4)


class ToyDelayed:
    """Two steps. At step 1 action 0 pays nothing now but unlocks reward 1 at step 2; other actions pay 0.2 now
    and nothing later. Optimal under gamma=1: action 0 first (return 1 > 0.2). Under gamma=0: any other action.
    The step-2 observation records whether action 0 was taken (Markov state), so a one-step TD critic can credit it.
    (Without that flag a bootstrapped critic cannot tell the two histories apart; Monte Carlo returns still can.)"""

    def __init__(self, n):
        self.n, self.dev = n, torch.device("cpu")

    def reset(self, seeds, genes):
        self.t, self.first = 0, None
        return self._obs()

    def _obs(self):
        o = torch.zeros(self.n, 4)
        o[:, 0] = self.t / 2
        o[:, 1] = (2 - self.t) / 2
        if self.first is not None:
            o[:, 2] = (self.first == 0).float()
        return o

    def step(self, a):
        if self.t == 0:
            self.first = a.clone()
            r = torch.where(a == 0, 0.0, 0.002)
        else:
            r = torch.where(self.first == 0, 0.01, 0.0)
        self.t += 1
        return self._obs(), r, self.t >= 2, {}


@pytest.mark.parametrize("algo", ["reinforce", "a2c"])
def test_toy_delayed_reward(algo):
    res = {}
    for gamma in (1.0, 0.0):
        ag = pg.PGAgent(4, 3, algo, 3e-3, gamma, seed=0, n_envs=64)
        env = ToyDelayed(64)
        for _ in range(300):
            ag.update(*ag.rollout(env, None, list(range(64))))
        env.reset(None, None)
        res[gamma] = float(torch.softmax(ag.logits(env._obs()), -1)[0, 0])
    assert res[1.0] > 0.8          # delayed credit learned with gamma = 1
    assert res[0.0] < 0.2          # immediate reward only with gamma = 0

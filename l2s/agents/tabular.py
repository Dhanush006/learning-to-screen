"""Tabular Q-learning and SARSA on a discretised version of the 12-d state."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from l2s.agents.base import BaseAgent
from l2s.policies.rules import CallablePolicy

# indices into the raw 12-d observation (see envs/features.featurize_v1)
I_LAST_HR, I_FOUND, I_OVERLAP = 2, 4, 10


def discretize(raw: np.ndarray, scheme: str = "proto", T: int = 10, B: int = 32, pool: int = 3000) -> tuple:
    t = int(round(raw[0] * T))
    last = int(np.digitize(raw[I_LAST_HR] * 0.25, [0.04, 0.10, 0.20]))   # 4 buckets of last-batch hit rate
    if scheme == "proto":
        return (t, last)
    ratio = raw[I_FOUND] / ((t + 1) * B / pool)                          # found hits vs a random campaign
    found = int(np.digitize(ratio, [1.0, 1.5]))                          # <random, 1-1.5x, >1.5x
    overlap = int(np.digitize(raw[I_OVERLAP], [0.25, 0.6]))
    return (t, last, found, overlap)


class TabularQ(BaseAgent):
    def __init__(self, env, cfg, rng, on_policy: bool = False):
        super().__init__(env, cfg, rng)
        a = cfg["agent"]
        self.on_policy = on_policy
        self.scheme, self.gamma = a.get("scheme", "proto"), a.get("gamma", 1.0)
        self.alpha, self.alpha_min = a.get("alpha"), a.get("alpha_min", 0.05)
        self.nA = env.action_space.n
        self.Q: dict[tuple, np.ndarray] = {}
        self.N: dict[tuple, np.ndarray] = {}
        e = cfg["env"]
        self._d = dict(T=e["T"], B=e["B"], pool=e["pool"])

    def _s(self, raw) -> tuple:
        s = discretize(raw, self.scheme, **self._d)
        self.Q.setdefault(s, np.zeros(self.nA))
        self.N.setdefault(s, np.zeros(self.nA))
        return s

    def act_state(self, s: tuple, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.nA))
        return int(np.argmax(self.Q[s]))

    def train_episode(self) -> dict:
        n_ep = self.cfg["train"]["episodes"]
        eps = self.epsilon(n_ep)
        env = self.env
        env.reset(seed=self.episode_seed())
        s = self._s(env.raw_obs)
        a = self.act_state(s, eps)
        done, G = False, 0.0
        while not done:
            _, r, done, _, _ = env.step(a)
            s2 = self._s(env.raw_obs)
            a2 = self.act_state(s2, eps)                      # SARSA needs the next action before the update
            if done:
                target = r
            elif self.on_policy:
                target = r + self.gamma * self.Q[s2][a2]
            else:
                target = r + self.gamma * self.Q[s2].max()
            self.N[s][a] += 1
            alpha = self.alpha if self.alpha else max(self.alpha_min, 1.0 / self.N[s][a])
            self.Q[s][a] += alpha * (target - self.Q[s][a])
            s, a = s2, a2
            G += r
        self.episode += 1
        return {"episode": self.episode, "return": G, "epsilon": eps, "n_states": len(self.Q)}

    def greedy_policy(self):
        def fn(obs, env):
            s = discretize(env.raw_obs, self.scheme, **self._d)
            return int(np.argmax(self.Q[s])) if s in self.Q else 0
        return CallablePolicy(fn)

    def save(self, path: Path) -> None:
        pickle.dump({"Q": self.Q, "N": self.N, "scheme": self.scheme, "on_policy": self.on_policy,
                     "episode": self.episode}, open(path, "wb"))

    def load(self, path: Path) -> None:
        d = pickle.load(open(path, "rb"))
        self.Q, self.N, self.scheme, self.episode = d["Q"], d["N"], d["scheme"], d["episode"]

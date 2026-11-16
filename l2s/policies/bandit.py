"""Thompson-sampling bandit over the discrete rules: the simplest adaptive, non-RL policy."""
from __future__ import annotations

import numpy as np


class ThompsonRuleBandit:
    returns_batch = False

    def __init__(self, n_rules: int = 6, persistent: bool = False, seed: int = 0):
        self.n, self.persistent = n_rules, persistent
        self.rng = np.random.default_rng(seed)
        self._init()

    def _init(self) -> None:
        self.alpha = np.ones(self.n)
        self.beta = np.ones(self.n)

    def reset(self) -> None:
        if not self.persistent:
            self._init()

    def act(self, obs, env) -> int:
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def observe(self, action: int, info: dict, env) -> None:
        B = env.core.B
        h = info["new_hits"]
        self.alpha[action] += h
        self.beta[action] += B - h

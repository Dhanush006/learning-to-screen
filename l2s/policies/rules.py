"""Fixed (non-learning) policies. A policy has reset() and act(obs, env) -> action.

If `returns_batch` is True, act() returns an array of gene indices and the evaluator calls env.step_batch."""
from __future__ import annotations

import numpy as np

from l2s.envs import selection as sel


class FixedRulePolicy:
    returns_batch = False

    def __init__(self, action: int):
        self.action = int(action)

    def reset(self) -> None: ...

    def act(self, obs, env):
        return self.action


class MostUncertainPolicy:
    returns_batch = True

    def reset(self) -> None: ...

    def act(self, obs, env):
        c = env.core
        return sel.select_most_uncertain(c.sigma[:, 0], c.untested, c.B)


class KMeansPolicy:
    """UCB(beta) score, then k-means diversity over the top-scored genes (GeneDisco-style)."""
    returns_batch = True

    def __init__(self, beta: float = 1.0):
        self.beta = beta

    def reset(self) -> None: ...

    def act(self, obs, env):
        c = env.core
        score = np.abs(c.mu[:, 0]) + self.beta * c.sigma[:, 0]
        return sel.select_kmeans(score, c.Xp, c.untested, c.B, c.select_rng())


class FixedV2Policy:
    """Fixed action for the two-readout env. w_sel="task" uses the episode's w_task (the matched rule)."""
    returns_batch = False

    def __init__(self, beta: float = 1.0, div: float = 0.0, w_sel="task", beta_max: float = 4.0, div_max: float = 2.0):
        self.beta, self.div, self.w_sel, self.beta_max, self.div_max = beta, div, w_sel, beta_max, div_max

    def reset(self) -> None: ...

    def act(self, obs, env):
        w = env.w_task if self.w_sel == "task" else float(self.w_sel)
        return np.array([2 * self.beta / self.beta_max - 1, 2 * self.div / self.div_max - 1, 2 * w - 1], np.float32)


class RandomBatchPolicy:
    """Uniformly random batch, using the environment's per-round selection generator (paired across methods)."""
    returns_batch = True

    def reset(self) -> None: ...

    def act(self, obs, env):
        c = env.core
        return sel.select_random(c.untested, c.B, c.select_rng())


class SchedulePolicy:
    """Fixed schedule: action `early` for the first `switch` chosen batches, then action `late`."""
    returns_batch = False

    def __init__(self, early: int, switch: int, late: int):
        self.early, self.switch, self.late = int(early), int(switch), int(late)

    def reset(self) -> None: ...

    def act(self, obs, env):
        return self.early if env.core.t < self.switch else self.late


class CallablePolicy:
    """Adapter: wraps fn(obs, env) -> action (used for learned agents)."""
    returns_batch = False

    def __init__(self, fn):
        self.fn = fn

    def reset(self) -> None: ...

    def act(self, obs, env):
        return self.fn(obs, env)

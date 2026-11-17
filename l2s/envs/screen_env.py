"""Environment v1: one screening campaign, Discrete(6) choice of selection rule per round."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from l2s.envs import selection as sel
from l2s.envs.core import ScreenCore
from l2s.envs.features import ObsStats, featurize_v1


class ScreenEnv(gym.Env):
    name = "ScreenEnv-v1"

    def __init__(self, ds, gene_idx, readout: str = "ifng", pool: int = 3000, T: int = 10, B: int = 32,
                 members: int = 5, lam: float = 3000.0, obs_stats: ObsStats | None = None,
                 rule_set: str = "v1"):
        """ds.X must already be standardised (see data.standardized_dataset)."""
        self.readout = readout
        self.readout_names = [readout]
        self.gene_idx = np.asarray(gene_idx)
        self.core = ScreenCore(ds.X, ds.y[readout], pool, T, B, members, lam)
        self.obs_stats = obs_stats
        self.rule_set, self.rule_names = sel.RULE_SETS[rule_set]
        self.action_space = spaces.Discrete(len(self.rule_set))
        self.observation_space = spaces.Box(-np.inf, np.inf, (12,), np.float32)

    def _obs(self) -> np.ndarray:
        self.raw_obs = featurize_v1(self.core)
        return self.obs_stats.normalize(self.raw_obs) if self.obs_stats else self.raw_obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        pool_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        self.core.reset(pool_seed, self.gene_idx)
        return self._obs(), {}

    def _batch(self, a: int) -> np.ndarray:
        c, (kind, beta) = self.core, self.rule_set[a]
        if kind == "random":
            return sel.select_random(c.untested, c.B, c.select_rng())
        if kind == "kmeans":  # identical to policies.rules.KMeansPolicy (same score, same rng)
            score = np.abs(c.mu[:, 0]) + beta * c.sigma[:, 0]
            return sel.select_kmeans(score, c.Xp, c.untested, c.B, c.select_rng())
        return sel.select_ucb(c.mu[:, 0], c.sigma[:, 0], c.untested, c.B, beta)

    def candidate_batches(self) -> list[np.ndarray]:
        """The batch each rule would pick right now (same randomness as step would use)."""
        return [self._batch(a) for a in range(len(self.rule_set))]

    def step(self, action):
        return self.step_batch(self._batch(int(action)), rule=self.rule_names[int(action)])

    def step_batch(self, pick: np.ndarray, rule: str = "custom"):
        """Apply an explicit batch of gene indices (used by rules that are not in the discrete action set)."""
        c = self.core
        new = c.apply_batch(np.asarray(pick))
        reward = float(new[0] / c.n_hits[0])
        obs = self._obs()
        info = {"new_hits": float(new[0]), "cum_found": float(c.found[0]), "batch_hit_rate": float(c.last_hits[0]),
                "rule": rule, "raw_obs": self.raw_obs}
        return obs, reward, c.done, False, info

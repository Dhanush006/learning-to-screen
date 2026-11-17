"""Environment v1: one screening campaign; each round the action chooses one batch proposal (a selection rule).

schema=3 (default): legal observations (envs/features.featurize_v3); obs_mode="round" gives the clock-only control.
schema=1: the historical PRIVILEGED observation (featurize_v1), kept only to reproduce earlier results.

Policies may read the observation and info["observed"]. info["eval"] (and the legacy top-level keys) carry
evaluator-only truth for logging and metrics.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from l2s.envs import selection as sel
from l2s.envs.core import ScreenCore
from l2s.envs.features import ObsStats, featurize_round, featurize_v1, featurize_v3

SCHEMA = 3


class ScreenEnv(gym.Env):
    name = "ScreenEnv-v1"

    def __init__(self, ds, gene_idx, readout: str = "ifng", pool: int = 3000, T: int = 10, B: int = 32,
                 members: int = 5, lam: float = 3000.0, obs_stats: ObsStats | None = None, rule_set: str = "v1",
                 hit_frac: float = 0.05, init_batch=True, tau=None, predictor: str = "ridge", k: int = 16,
                 shrink: float = 2.0, schema: int = SCHEMA, obs_mode: str = "full"):
        """ds.X must already be standardised (see data.standardized_dataset). tau: training-fixed |y| threshold."""
        if schema not in (1, 3):
            raise ValueError("schema must be 1 (historical, privileged) or 3")
        if schema == 3 and tau is None:
            raise ValueError("schema 3 needs tau, the training-fixed proxy-hit threshold for this readout")
        if obs_mode not in ("full", "round"):
            raise ValueError("obs_mode must be 'full' or 'round'")
        self.readout, self.readout_names = readout, [readout]
        self.gene_idx = np.asarray(gene_idx)
        self.core = ScreenCore(ds.X, ds.y[readout], pool, T, B, members, lam, hit_frac, tau, init_batch,
                               predictor, k, shrink)
        self.obs_stats, self.schema, self.obs_mode = obs_stats, schema, obs_mode
        self.rule_set, self.rule_names = sel.RULE_SETS[rule_set]
        self.action_space = spaces.Discrete(len(self.rule_set))
        self._props_t = None
        dim = self._feature_dim()
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)

    def _feature_dim(self) -> int:
        if self.schema == 1:
            return 12
        if self.obs_mode == "round":
            return 2
        return 15 + (self.core.sur.predictor == "hybrid") + 2 * len(self.rule_set)

    # ----- proposals (computed once per round) ---------------------------------------------------------------
    def _compute(self, a: int) -> np.ndarray:
        c, (kind, p) = self.core, self.rule_set[a]
        if kind == "random":
            return sel.select_random(c.untested, c.B, c.select_rng())
        if kind == "kmeans":  # identical to policies.rules.KMeansPolicy (same score, same rng)
            score = np.abs(c.mu[:, 0]) + p * c.sigma[:, 0]
            return sel.select_kmeans(score, c.Xp, c.untested, c.B, c.select_rng())
        if kind == "hitrank":
            return sel.select_hitrank(c.members[:, :, 0], c.mu[:, 0], c.lab, np.abs(c.Yp[c.lab, 0]), c.untested,
                                      c.B, c.hit_frac)
        if kind == "local":
            n = c.sur.n_lab
            pred, _ = c.sur._knn(c.sur.cosine(), c.sur.Y[:n], p)
            return sel.select_top(np.abs(pred[:, 0]), c.untested, c.B)
        return sel.select_ucb(c.mu[:, 0], c.sigma[:, 0], c.untested, c.B, p)

    def candidate_batches(self) -> list[np.ndarray]:
        """The batch each action would pick right now (same randomness as step would use)."""
        if self._props_t != (self.core.pool_seed, self.core.t):
            self._props = [self._compute(a) for a in range(len(self.rule_set))]
            self._props_t = (self.core.pool_seed, self.core.t)
        return self._props

    def _obs(self) -> np.ndarray:
        c = self.core
        if self.schema == 1:
            self.raw_obs = featurize_v1(c)
        elif self.obs_mode == "round":
            self.raw_obs = featurize_round(c)
        else:
            self.raw_obs = featurize_v3(c, 0, self.candidate_batches())
        return self.obs_stats.normalize(self.raw_obs) if self.obs_stats else self.raw_obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        pool_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        self._props_t = None
        self.core.reset(pool_seed, self.gene_idx)
        return self._obs(), {}

    def step(self, action):
        a = int(action)
        return self.step_batch(self.candidate_batches()[a], rule=self.rule_names[a])

    def step_batch(self, pick: np.ndarray, rule: str = "custom"):
        """Apply an explicit batch of gene indices (also used by rules outside the discrete action set)."""
        c = self.core
        pick = np.asarray(pick)
        new = c.apply_batch(pick)
        reward = float(new[0] / c.n_hits[0])
        obs = self._obs()
        observed = {"proxy_hits": float(c.proxy_hits(pick)[0]) if c.tau is not None else None, "rule": rule,
                    "raw_obs": self.raw_obs, "batch": pick}
        ev = {"new_hits": float(new[0]), "cum_found": float(c.found[0]), "batch_hit_rate": float(c.last_hits[0])}
        info = {"observed": observed, "eval": ev, **ev, "rule": rule, "raw_obs": self.raw_obs}
        return obs, reward, c.done, False, info

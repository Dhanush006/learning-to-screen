"""Environment v2: two readouts (IFN-γ and IL-2), continuous action (β, diversity, w_sel).

The episode's task weight w_task sets the reward: w_task * IFN-γ hits + (1 - w_task) * IL-2 hits (each as a
fraction of its own hits). w_task is part of the observation. The action's w_sel only sets how the selection
score mixes the two readouts, so the agent must learn w_sel as a function of w_task and of the state."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from l2s.envs import selection as sel
from l2s.envs.core import ScreenCore
from l2s.envs.features import ObsStats, featurize_v2, featurize_v2_legal


class MultiReadoutScreenEnv(gym.Env):
    name = "MultiReadoutScreenEnv-v2"
    W_STREAM = 7  # rng stream for drawing w_task from the pool seed

    def __init__(self, ds, gene_idx, readouts=("ifng", "il2"), w_task="uniform", pool: int = 3000, T: int = 10,
                 B: int = 32, members: int = 5, lam: float = 3000.0, beta_max: float = 4.0, div_max: float = 2.0,
                 obs_stats: ObsStats | None = None, hit_frac: float = 0.05, init_batch=True, tau=None,
                 predictor: str = "ridge", k: int = 16, shrink: float = 2.0, schema: int = 3):
        self.readout_names = list(readouts)
        self.gene_idx = np.asarray(gene_idx)
        Y = np.stack([ds.y[r] for r in readouts], axis=1)
        if schema == 3 and tau is None:
            raise ValueError("schema 3 needs tau for both readouts")
        self.schema = schema
        self.core = ScreenCore(ds.X, Y, pool, T, B, members, lam, hit_frac, tau, init_batch, predictor, k, shrink)
        self.w_mode, self.beta_max, self.div_max, self.obs_stats = w_task, beta_max, div_max, obs_stats
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (17 if schema == 1 else 26,), np.float32)
        self.w_task = 0.5

    def decode(self, action) -> tuple[float, float, float]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return (a[0] + 1) / 2 * self.beta_max, (a[1] + 1) / 2 * self.div_max, (a[2] + 1) / 2

    def _obs(self) -> np.ndarray:
        self.raw_obs = (featurize_v2(self.core, self.w_task) if self.schema == 1
                        else featurize_v2_legal(self.core, self.w_task))
        return self.obs_stats.normalize(self.raw_obs) if self.obs_stats else self.raw_obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        pool_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        if options and "w_task" in options:
            self.w_task = float(options["w_task"])
        elif self.w_mode == "uniform":
            self.w_task = float(np.random.default_rng([int(pool_seed), 0, self.W_STREAM]).uniform())
        else:
            self.w_task = float(self.w_mode)
        self.core.reset(pool_seed, self.gene_idx)
        return self._obs(), {}

    def _batch(self, action) -> np.ndarray:
        c = self.core
        beta, div, w_sel = self.decode(action)
        scale = c.Yp[c.lab].std(axis=0) + 1e-9
        mu_c, sd_c = sel.combine_readouts(c.mu, c.sigma, w_sel, scale)
        score = mu_c + beta * sd_c
        m = c.untested
        score = (score - score[m].mean()) / (score[m].std() + 1e-9)  # z-score so div has a fixed meaning
        if div <= 0:  # rank by the constructed score itself (the |.| of select_ucb would reverse low scores)
            return sel.select_top(score, m, c.B)
        return sel.select_diverse_penalty(score, c.Xn, m, c.B, div)

    def step(self, action):
        return self.step_batch(self._batch(action), rule="v2")

    def step_batch(self, pick: np.ndarray, rule: str = "custom"):
        c = self.core
        new = c.apply_batch(np.asarray(pick))
        frac = new / c.n_hits
        reward = float(self.w_task * frac[0] + (1 - self.w_task) * frac[1])
        obs = self._obs()
        observed = {"proxy_hits": c.proxy_hits(pick).tolist() if c.tau is not None else None, "rule": rule,
                    "raw_obs": self.raw_obs, "batch": np.asarray(pick), "w_task": self.w_task}
        ev = {"new_hits": float(new[0]), "new_hits_r": new.tolist(), "cum_found": c.found.tolist(),
              "batch_hit_rate": float(c.last_hits[0])}
        info = {"observed": observed, "eval": ev, **ev, "rule": rule, "raw_obs": self.raw_obs, "w_task": self.w_task}
        return obs, reward, c.done, False, info

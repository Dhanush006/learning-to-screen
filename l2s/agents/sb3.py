"""PPO, A2C and SAC from Stable-Baselines3 (Raffin et al., 2021), wrapped to match the course-style agents."""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from l2s.policies.rules import CallablePolicy


class SeededReset(gym.Wrapper):
    """Each training episode gets a fixed pool seed (same scheme as the other agents), and rewards are scaled."""

    def __init__(self, env, seed: int, reward_scale: float):
        super().__init__(env)
        self.base, self.k, self.scale = 10**6 + seed * 10**5, 0, reward_scale
        self.ep_return, self.returns = 0.0, []

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=self.base + self.k, options=options)
        self.k += 1
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.ep_return += r
        if term or trunc:
            self.returns.append(self.ep_return)
            self.ep_return = 0.0
        return obs, r * self.scale, term, trunc, info


class SB3Agent:
    def __init__(self, env, cfg: dict, algo: str, seed: int):
        from stable_baselines3 import A2C, PPO, SAC

        torch.set_num_threads(1)
        self.algo, self.cfg, self.seed = algo, cfg, seed
        a = dict(cfg["agent"])
        self.wrapped = SeededReset(env, seed, a.pop("reward_scale", 100.0))
        hidden = list(a.pop("hidden", [64, 64]))
        cls = {"ppo": PPO, "a2c": A2C, "sac": SAC}[algo]
        net_arch = dict(pi=hidden, qf=hidden) if algo == "sac" else dict(pi=hidden, vf=hidden)
        kw = {k: v for k, v in a.items() if k in _ALLOWED[algo]}
        self.model = cls("MlpPolicy", self.wrapped, seed=seed, device="cpu", verbose=0,
                         policy_kwargs=dict(net_arch=net_arch), **kw)

    def train_total(self, timesteps: int) -> list[dict]:
        self.model.learn(total_timesteps=int(timesteps))
        return [{"episode": i + 1, "return": g} for i, g in enumerate(self.wrapped.returns)]

    def greedy_policy(self):
        def fn(obs, env):
            a, _ = self.model.predict(obs, deterministic=True)
            return int(a) if np.ndim(a) == 0 else a
        return CallablePolicy(fn)

    def save(self, path: Path) -> None:
        self.model.save(str(path))

    def load(self, path: Path) -> None:
        self.model = type(self.model).load(str(path), env=self.wrapped, device="cpu")


_ALLOWED = {
    "ppo": {"learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef", "clip_range",
            "vf_coef", "max_grad_norm"},
    "a2c": {"learning_rate", "n_steps", "gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm"},
    "sac": {"learning_rate", "buffer_size", "batch_size", "tau", "gamma", "learning_starts", "train_freq",
            "gradient_steps", "ent_coef"},
}

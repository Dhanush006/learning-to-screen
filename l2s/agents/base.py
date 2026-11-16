from __future__ import annotations

from pathlib import Path


class BaseAgent:
    """Course-style agent: train_episode() runs one campaign, greedy_policy() returns an evaluation policy."""

    def __init__(self, env, cfg: dict, rng):
        self.env, self.cfg, self.rng = env, cfg, rng
        self.episode = 0

    def train_episode(self) -> dict:
        raise NotImplementedError

    def act(self, obs, greedy: bool = True):
        raise NotImplementedError

    def greedy_policy(self):
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError

    def episode_seed(self) -> int:
        """Training pools never collide with evaluation pools (5000+, 20000+) or across seeds."""
        return 10**6 + int(self.cfg["train"]["seed"]) * 10**5 + self.episode

    def epsilon(self, n_episodes: int) -> float:
        t = self.cfg["train"]
        frac = min(1.0, self.episode / max(1.0, t["eps_decay_frac"] * n_episodes))
        return t["eps_start"] + frac * (t["eps_end"] - t["eps_start"])

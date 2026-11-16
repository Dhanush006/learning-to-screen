"""DQN with replay and a target network, written in plain torch (course style). Optional Double-DQN."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l2s.agents.base import BaseAgent
from l2s.policies.rules import CallablePolicy


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(64, 64)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DQN(BaseAgent):
    def __init__(self, env, cfg, rng):
        super().__init__(env, cfg, rng)
        torch.set_num_threads(1)
        a = cfg["agent"]
        self.gamma, self.lr = a.get("gamma", 1.0), a.get("lr", 3e-4)
        self.buffer_size, self.batch = a.get("buffer", 50_000), a.get("batch", 64)
        self.target_every, self.learning_starts = a.get("target_every", 500), a.get("learning_starts", 500)
        self.double = a.get("double", True)
        # rewards per step are ~0.01, so scale them up for a well-conditioned Huber loss (argmax is unchanged)
        self.reward_scale = a.get("reward_scale", 100.0)
        self.obs_dim = int(np.prod(env.observation_space.shape))
        self.nA = env.action_space.n
        hidden = tuple(a.get("hidden", (64, 64)))
        self.q = QNet(self.obs_dim, self.nA, hidden)
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.AdamW(self.q.parameters(), lr=self.lr)
        N = self.buffer_size
        self.S = np.zeros((N, self.obs_dim), np.float32)
        self.S2 = np.zeros((N, self.obs_dim), np.float32)
        self.A = np.zeros(N, np.int64)
        self.R = np.zeros(N, np.float32)
        self.D = np.zeros(N, np.float32)
        self.ptr, self.size, self.steps = 0, 0, 0

    def act(self, obs, greedy: bool = True, eps: float = 0.0) -> int:
        if not greedy and self.rng.random() < eps:
            return int(self.rng.integers(self.nA))
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32)).argmax())

    def _store(self, s, a, r, s2, d):
        i = self.ptr
        self.S[i], self.A[i], self.R[i], self.S2[i], self.D[i] = s, a, r * self.reward_scale, s2, float(d)
        self.ptr = (i + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)

    def _learn(self) -> float:
        idx = self.rng.integers(0, self.size, self.batch)
        s, s2 = torch.as_tensor(self.S[idx]), torch.as_tensor(self.S2[idx])
        a, r, d = torch.as_tensor(self.A[idx]), torch.as_tensor(self.R[idx]), torch.as_tensor(self.D[idx])
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True)
                nxt = self.q_target(s2).gather(1, a2).squeeze(1)
            else:
                nxt = self.q_target(s2).max(1).values
            y = r + self.gamma * (1 - d) * nxt
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())

    def train_episode(self) -> dict:
        eps = self.epsilon(self.cfg["train"]["episodes"])
        env = self.env
        obs, _ = env.reset(seed=self.episode_seed())
        done, G, losses = False, 0.0, []
        while not done:
            a = self.act(obs, greedy=False, eps=eps)
            obs2, r, done, _, _ = env.step(a)
            self._store(obs, a, r, obs2, done)
            obs, G = obs2, G + r
            self.steps += 1
            if self.size >= self.learning_starts:
                losses.append(self._learn())
            if self.steps % self.target_every == 0:
                self.q_target.load_state_dict(self.q.state_dict())
        self.episode += 1
        return {"episode": self.episode, "return": G, "epsilon": eps,
                "loss": float(np.mean(losses)) if losses else float("nan")}

    def greedy_policy(self):
        return CallablePolicy(lambda obs, env: self.act(obs, greedy=True))

    def save(self, path: Path) -> None:
        torch.save({"q": self.q.state_dict(), "episode": self.episode}, path)

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location="cpu")
        self.q.load_state_dict(d["q"])
        self.q_target.load_state_dict(d["q"])
        self.episode = d["episode"]

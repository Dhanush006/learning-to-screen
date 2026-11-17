"""Batched environment, fixed policies, evaluation, obs calibration and DQN over N campaigns in lockstep.

Semantics follow l2s/envs/screen_env.py, l2s/evaluation.py and l2s/agents/dqn.py (see docs/torchsim_spec.md).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from l2s.torchsim import features, select

N_ACTIONS = 9


class BatchScreenEnv:
    def __init__(self, core, obs_mode="full", obs_mean=None, obs_std=None, actions=None):
        """actions: indices into the 9 proposals (select.proposals order) exposed as the action set, in this order.
        None = all 9. Action identities stay fixed; duplicate proposals are not merged."""
        self.core, self.obs_mode = core, obs_mode
        self.actions = list(range(N_ACTIONS)) if actions is None else [int(a) for a in actions]
        self.A = len(self.actions)
        self.dev = core.Xg.device
        self.mean = None if obs_mean is None else torch.as_tensor(obs_mean, dtype=torch.float32, device=self.dev)
        self.std = None if obs_std is None else torch.as_tensor(obs_std, dtype=torch.float32, device=self.dev)
        self.props = self.raw = None

    def reset(self, pool_seeds, gene_idx):
        self.core.reset(list(pool_seeds), np.asarray(gene_idx))
        return self._obs()

    def _obs(self):
        c = self.core
        props = select.proposals(c)
        self.props = props if self.A == N_ACTIONS else props[:, torch.as_tensor(self.actions, device=props.device)]
        self.raw = features.featurize_round(c) if self.obs_mode == "round" else features.featurize_v3(c, self.props)
        if self.mean is None:
            return self.raw
        return (self.raw - self.mean) / (self.std + 1e-6)

    def step(self, actions):
        picks = self.props[torch.arange(len(actions), device=self.dev), actions]
        return self.step_batch(picks)

    def step_batch(self, picks):
        c = self.core
        new = c.apply_batch(picks)
        reward = new / c.n_hits
        obs = self._obs()
        info = {"observed": {"proxy_hits": c.proxy_hits(picks)}, "eval": {"new_hits": new}}
        return obs, reward, c.done, info


def calibrate(env, gene_idx, n=50, seed=777):
    """Mean/std of raw observations (every step) under uniformly random actions. env must have no stats."""
    rng = np.random.default_rng(seed)
    env.reset(list(range(seed, seed + n)), gene_idx)
    raws, done = [env.raw], False
    while not done:
        _, _, done, _ = env.step(torch.as_tensor(rng.integers(0, env.A, n), device=env.dev))
        raws.append(env.raw)
    O = torch.cat(raws).double().cpu().numpy()
    return O.mean(0).astype(np.float32), O.std(0).astype(np.float32)


def _rows(c, readout, split, seeds, action, reward, time_s, t_last):
    nh = c.n_hits.cpu().numpy()
    cf = (c.found / c.n_hits).cpu().numpy()
    hr = c.hits.gather(1, c.last_pick).float().mean(1).cpu().numpy()
    return pd.DataFrame({"split": split, "pool_seed": seeds, "w_task": np.nan, f"n_hits_{readout}": nh,
                         "t": t_last, "action": action, "reward": reward, "batch_hr": hr, "time_s": time_s,
                         f"cum_found_{readout}": cf})


def evaluate(policy, env, pool_seeds, gene_idx, split, readout, batch=64):
    """Same columns as l2s/evaluation.evaluate. Pools run in chunks of `batch` campaigns."""
    pool_seeds, frames = list(pool_seeds), []
    for s in range(0, len(pool_seeds), batch):
        seeds = pool_seeds[s:s + batch]
        n = len(seeds)
        obs = env.reset(seeds, gene_idx)
        c = env.core
        if hasattr(policy, "reset"):
            policy.reset(n)
        frames.append(_rows(c, readout, split, seeds, -1, np.zeros(n), 0.0, 0))
        t0, done = time.perf_counter(), False
        while not done:
            if getattr(policy, "returns_batch", False):
                obs, reward, done, _ = env.step_batch(policy(obs, env))
                a_log = np.full(n, -2)
            else:
                a = policy(obs, env)
                obs, reward, done, info = env.step(a)
                if hasattr(policy, "observe"):
                    policy.observe(a, info)
                a_log = a.cpu().numpy()
            frames.append(_rows(c, readout, split, seeds, a_log, reward.cpu().numpy(),
                                time.perf_counter() - t0, c.t))
    return pd.concat(frames, ignore_index=True)


def rule(a):
    def policy(obs, env):
        return torch.full((obs.shape[0],), a, dtype=torch.long, device=obs.device)
    return policy


def schedule(early, switch, late):
    def policy(obs, env):
        a = early if env.core.t < switch else late
        return torch.full((obs.shape[0],), a, dtype=torch.long, device=obs.device)
    return policy


class ThompsonBandit:
    """Beta(1,1) per campaign and action; alpha += proxy hits, beta += B - proxy hits (non-persistent)."""

    def __init__(self, A=N_ACTIONS, seed=0, B=32):
        self.A, self.B, self.rng = A, B, np.random.default_rng(seed)

    def reset(self, n):
        self.alpha, self.beta = np.ones((n, self.A)), np.ones((n, self.A))

    def __call__(self, obs, env):
        th = self.rng.beta(self.alpha, self.beta)
        return torch.as_tensor(th.argmax(1), device=obs.device)

    def observe(self, actions, info):
        a = actions.cpu().numpy()
        h = info["observed"]["proxy_hits"].cpu().numpy()
        rows = np.arange(len(a))
        self.alpha[rows, a] += h
        self.beta[rows, a] += self.B - h


def _qnet(obs_dim, n_actions, hidden):
    layers, d = [], obs_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_actions))
    return nn.Sequential(*layers)


class VecDQN:
    """DQN (Double, Huber, AdamW, target net) over n campaigns in lockstep; hyperparameters from cfg as in
    l2s/agents/dqn.py. One gradient step per stored transition."""

    def __init__(self, env, gene_idx, cfg, n=64, device="cpu"):
        a = cfg["agent"]
        self.env, self.gene_idx, self.cfg, self.n, self.dev = env, np.asarray(gene_idx), cfg, n, device
        self.seed = int(cfg["train"]["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.gamma, self.lr = a.get("gamma", 1.0), a.get("lr", 3e-4)
        self.cap, self.batch = a.get("buffer", 50_000), a.get("batch", 64)
        self.target_every, self.learning_starts = a.get("target_every", 500), a.get("learning_starts", 500)
        self.double, self.reward_scale = a.get("double", True), a.get("reward_scale", 100.0)
        self.A = env.A
        D = env.reset([0], self.gene_idx).shape[1]
        self.q = _qnet(D, self.A, tuple(a.get("hidden", (64, 64)))).to(device)
        self.q_t = copy.deepcopy(self.q)
        self.opt = torch.optim.AdamW(self.q.parameters(), lr=self.lr)
        self.S, self.S2 = np.zeros((self.cap, D), np.float32), np.zeros((self.cap, D), np.float32)
        self.Aa, self.R, self.Dn = np.zeros(self.cap, np.int64), np.zeros(self.cap, np.float32), np.zeros(self.cap, np.float32)
        self.ptr, self.size, self.steps, self.next_sync = 0, 0, 0, self.target_every

    def _eps(self, e, episodes):
        t = self.cfg["train"]
        frac = min(1.0, e / max(1.0, t["eps_decay_frac"] * episodes))
        return t["eps_start"] + frac * (t["eps_end"] - t["eps_start"])

    def act(self, obs):
        with torch.no_grad():
            return self.q(obs).argmax(1)

    def __call__(self, obs, env):
        return self.act(obs)

    def _store(self, s, a, r, s2, done):
        m = len(a)
        i = (self.ptr + np.arange(m)) % self.cap
        self.S[i], self.S2[i] = s.cpu().numpy(), s2.cpu().numpy()
        self.Aa[i], self.R[i], self.Dn[i] = a, r * self.reward_scale, float(done)
        self.ptr = (self.ptr + m) % self.cap
        self.size = min(self.size + m, self.cap)

    def _learn(self):
        idx = self.rng.integers(0, self.size, self.batch)
        s = torch.as_tensor(self.S[idx], device=self.dev)
        s2 = torch.as_tensor(self.S2[idx], device=self.dev)
        a = torch.as_tensor(self.Aa[idx], device=self.dev)
        r = torch.as_tensor(self.R[idx], device=self.dev)
        d = torch.as_tensor(self.Dn[idx], device=self.dev)
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True)
                nxt = self.q_t(s2).gather(1, a2).squeeze(1)
            else:
                nxt = self.q_t(s2).max(1).values
            y = r + self.gamma * (1 - d) * nxt
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

    def train(self, episodes):
        """Episodes run n at a time; pool seed of episode e is 10**6 + seed*10**5 + e. Returns per-episode dicts."""
        log = []
        for e0 in range(0, episodes, self.n):
            ids = list(range(e0, min(e0 + self.n, episodes)))
            m = len(ids)
            eps = np.array([self._eps(e, episodes) for e in ids])
            obs = self.env.reset([10**6 + self.seed * 10**5 + e for e in ids], self.gene_idx)
            G, done = np.zeros(m), False
            while not done:
                greedy = self.act(obs).cpu().numpy()
                a = np.where(self.rng.random(m) < eps, self.rng.integers(0, self.A, m), greedy)
                obs2, r, done, _ = self.env.step(torch.as_tensor(a, device=self.dev))
                r = r.cpu().numpy()
                self._store(obs, a, r, obs2, done)
                G += r
                obs = obs2
                self.steps += m
                if self.size >= self.learning_starts:
                    for _ in range(m):
                        self._learn()
                if self.steps >= self.next_sync:
                    self.q_t.load_state_dict(self.q.state_dict())
                    self.next_sync = (self.steps // self.target_every + 1) * self.target_every
            log += [{"episode": e, "return": float(G[i]), "epsilon": float(eps[i])} for i, e in enumerate(ids)]
        return log

    def save(self, path):
        torch.save({"q": self.q.state_dict()}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.dev)
        self.q.load_state_dict(d["q"])
        self.q_t.load_state_dict(d["q"])

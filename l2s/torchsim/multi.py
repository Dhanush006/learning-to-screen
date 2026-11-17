"""Two-readout (v2) batched simulator. Torch port of l2s/envs/multi_env.py (MultiReadoutScreenEnv) with the
fixed v2 rules and the random batch policy of l2s/policies/rules.py.

Two BatchCores share one feature matrix / Gram matrix and differ only in `y` and `tau`. Both are reset with the same
pool seeds, so they hold the same pools, first batches and bootstrap draws. The same picks are applied to both.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from l2s.torchsim import features, select

KEEP_B = [2, 3, 4, 5, 6, 7, 11, 12, 13]  # readout-b entries of featurize_v2_legal


class MultiBatchEnv:
    def __init__(self, core_a, core_b, w_task="uniform", beta_max=4.0, div_max=2.0, obs_mean=None, obs_std=None):
        self.a, self.b = core_a, core_b
        self.w_mode, self.beta_max, self.div_max = w_task, float(beta_max), float(div_max)
        self.dev = core_a.Xg.device
        self.mean = None if obs_mean is None else torch.as_tensor(obs_mean, dtype=torch.float32, device=self.dev)
        self.std = None if obs_std is None else torch.as_tensor(obs_std, dtype=torch.float32, device=self.dev)
        self.w = None  # (N,) task weight per campaign
        self._empty = None

    # ----- reset / observation ---------------------------------------------------------------------------------
    def reset(self, pool_seeds, gene_idx, w=None):
        seeds = [int(s) for s in pool_seeds]
        self.a.reset(seeds, gene_idx)
        self.b.reset(seeds, gene_idx)
        if w is not None:
            ws = [float(w)] * len(seeds)
        elif self.w_mode == "uniform":
            ws = [float(np.random.default_rng([s, 0, 7]).uniform()) for s in seeds]
        else:
            ws = [float(self.w_mode)] * len(seeds)
        self.w = torch.as_tensor(ws, dtype=torch.float32, device=self.dev)
        return self._obs()

    def _obs(self):
        N, B = self.a.N, self.a.B
        if self._empty is None or self._empty.shape[0] != N:
            self._empty = torch.zeros(N, 0, B, dtype=torch.long, device=self.dev)
        fa = features.featurize_v3(self.a, self._empty)
        fb = features.featurize_v3(self.b, self._empty)
        m = self.a.untested().float()
        x, y = self.a.mu, self.b.mu
        cnt = m.sum(1, keepdim=True)
        xc = (x - (x * m).sum(1, keepdim=True) / cnt) * m
        yc = (y - (y * m).sum(1, keepdim=True) / cnt) * m
        den = xc.norm(dim=1) * yc.norm(dim=1)
        corr = torch.where(den > 0, (xc * yc).sum(1) / den.clamp_min(1e-30), torch.zeros_like(den))
        obs = torch.cat([fa[:, :15], fb[:, KEEP_B], self.w[:, None], corr[:, None]], 1)
        if self.mean is None:
            return obs
        return (obs - self.mean) / (self.std + 1e-6)

    # ----- actions ----------------------------------------------------------------------------------------------
    def decode(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.dev).clamp(-1.0, 1.0)
        return (a[:, 0] + 1) / 2 * self.beta_max, (a[:, 1] + 1) / 2 * self.div_max, (a[:, 2] + 1) / 2

    def select(self, actions):
        """(N,B) pool positions of the batch chosen by each campaign's continuous action."""
        a, b = self.a, self.b
        N, P, B = a.N, a.P, a.B
        beta, div, w = self.decode(actions)
        m = a.untested()
        mf = m.float()
        sa = a.Yp[a.lab].reshape(N, -1).std(1, unbiased=False) + 1e-9
        sb = b.Yp[b.lab].reshape(N, -1).std(1, unbiased=False) + 1e-9
        mu_c = w[:, None] * a.mu.abs() / sa[:, None] + (1 - w[:, None]) * b.mu.abs() / sb[:, None]
        sd_c = w[:, None] * a.sigma / sa[:, None] + (1 - w[:, None]) * b.sigma / sb[:, None]
        score = mu_c + beta[:, None] * sd_c
        cnt = mf.sum(1, keepdim=True)
        mean = (score * mf).sum(1, keepdim=True) / cnt
        var = (((score - mean) ** 2) * mf).sum(1, keepdim=True) / cnt
        score = (score - mean) / (var.sqrt() + 1e-9)  # z-score over untested genes

        top = score.masked_fill(~m, float("-inf")).topk(B, dim=1).indices
        # greedy diversity penalty, batched over campaigns (used where div > 0)
        avail = m.clone()
        maxsim = torch.zeros(N, P, dtype=score.dtype, device=self.dev)
        ar = torch.arange(N, device=self.dev)
        picks = []
        for _ in range(B):
            s = (score - div[:, None] * maxsim).masked_fill(~avail, float("-inf"))
            j = s.argmax(1)
            picks.append(j)
            avail[ar, j] = False
            gj = a.idx[ar, j]
            cos = a.G[a.idx, gj[:, None]] / (a.gnorm[a.idx] * a.gnorm[gj][:, None])
            maxsim = torch.maximum(maxsim, cos)
        greedy = torch.stack(picks, 1)
        out = torch.where((div > 0)[:, None], greedy, top)
        return out

    def _apply(self, picks):
        na = self.a.apply_batch(picks)
        nb = self.b.apply_batch(picks)
        reward = self.w * na / self.a.n_hits + (1 - self.w) * nb / self.b.n_hits
        return self._obs(), reward, self.a.done, {}

    def step(self, actions):
        return self._apply(self.select(actions))

    def step_random(self):
        """Uniform random batch from each campaign's per-round generator (same as RandomBatchPolicy)."""
        return self._apply(select.random(self.a))


# ----- policies -----------------------------------------------------------------------------------------------------
def rule_v2(beta=1.0, div=0.0, w_sel="task", beta_max=4.0, div_max=2.0):
    """Fixed continuous action, as FixedV2Policy. w_sel "task" uses each campaign's w_task."""
    def policy(obs, env):
        N = obs.shape[0]
        w = env.w if w_sel == "task" else torch.full((N,), float(w_sel), dtype=torch.float32, device=obs.device)
        a0 = torch.full((N,), 2 * float(beta) / beta_max - 1, dtype=torch.float32, device=obs.device)
        a1 = torch.full((N,), 2 * float(div) / div_max - 1, dtype=torch.float32, device=obs.device)
        return torch.stack([a0, a1, 2 * w - 1], 1)
    return policy


def random_v2():
    """Marker: evaluate_v2 draws a uniform random batch with env.step_random()."""
    def policy(obs, env):
        raise RuntimeError("random_v2 is handled by evaluate_v2 through env.step_random()")
    policy.is_random = True
    return policy


# ----- evaluation -----------------------------------------------------------------------------------------------------
def _rows(env, split, seeds, names, action, reward, time_s, t):
    a, b = env.a, env.b
    batch_hr = a.hits.gather(1, a.last_pick).float().mean(1).cpu().numpy()
    return pd.DataFrame({
        "split": split, "pool_seed": seeds, "w_task": env.w.double().cpu().numpy(),
        f"n_hits_{names[0]}": a.n_hits.cpu().numpy(), f"n_hits_{names[1]}": b.n_hits.cpu().numpy(),
        "t": t, "action": action, "reward": reward, "batch_hr": batch_hr, "time_s": time_s,
        f"cum_found_{names[0]}": (a.found / a.n_hits).cpu().numpy(),
        f"cum_found_{names[1]}": (b.found / b.n_hits).cpu().numpy(),
    })


def evaluate_v2(policy, env, pool_seeds, gene_idx, split, w_grid, batch=64, names=("ifng", "il2")):
    """Same columns as l2s/evaluation.evaluate. One pass per w in w_grid (w fixed for all campaigns of the pass)."""
    pool_seeds, frames = list(pool_seeds), []
    random = getattr(policy, "is_random", False)
    for w in w_grid:
        for s in range(0, len(pool_seeds), batch):
            seeds = pool_seeds[s:s + batch]
            n = len(seeds)
            obs = env.reset(seeds, gene_idx, w=float(w))
            frames.append(_rows(env, split, seeds, names, -1, np.zeros(n), 0.0, 0))
            t0, done = time.perf_counter(), False
            while not done:
                if random:
                    obs, r, done, _ = env.step_random()
                    a_log = -2
                else:
                    obs, r, done, _ = env.step(policy(obs, env))
                    a_log = -3
                frames.append(_rows(env, split, seeds, names, a_log, r.cpu().numpy(),
                                    time.perf_counter() - t0, env.a.t))
    return pd.concat(frames, ignore_index=True)

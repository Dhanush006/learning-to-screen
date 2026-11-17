"""On-policy learners for the batched simulator (TC2): REINFORCE with a learned baseline, and one-step A2C.

Written for this project (not the course assignment code). Shared pieces: a categorical actor and a SEPARATE value
network (both 2 x 64, ReLU), an observation mask (all inputs, or the clock/budget inputs only), and schedule cloning.

Information boundary: policies read only the legal observation produced by BatchScreenEnv; rewards (evaluator hits)
are used only as training signals on TRAINING genes. At evaluation the parameters are frozen (greedy argmax).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLOCK_DIMS = (0, 1)  # t/T and (T - t)/T in the schema-3 observation


def mlp(d_in: int, d_out: int, hidden=(64, 64)) -> nn.Sequential:
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def obs_mask(dim: int, kind: str, device) -> torch.Tensor:
    """kind 'full' keeps every input; 'clock' keeps only the clock/budget inputs (others set to 0)."""
    m = torch.ones(dim, device=device)
    if kind == "clock":
        m.zero_()
        m[list(CLOCK_DIMS)] = 1.0
    elif kind != "full":
        raise ValueError("mask kind must be 'full' or 'clock'")
    return m


def zero_nonclock_inputs(net: nn.Sequential) -> None:
    """First-layer weights of non-clock inputs set to 0 (the clone then depends on the clock only)."""
    with torch.no_grad():
        keep = torch.zeros(net[0].weight.shape[1], dtype=torch.bool)
        keep[list(CLOCK_DIMS)] = True
        net[0].weight[:, ~keep] = 0.0


def discounted_returns(R: torch.Tensor, gamma: float) -> torch.Tensor:
    """R: (T, n) rewards of complete campaigns -> G_t = sum_k gamma^k R_{t+k} (no bootstrap after the end)."""
    G = torch.zeros_like(R)
    run = torch.zeros_like(R[0])
    for t in range(R.shape[0] - 1, -1, -1):
        run = R[t] + gamma * run
        G[t] = run
    return G


def compute_targets(Rs: torch.Tensor, V2: torch.Tensor, D: torch.Tensor, algo: str, gamma: float) -> torch.Tensor:
    """Critic targets (detached). reinforce: Monte Carlo return of the complete campaign (no bootstrap).
    a2c: one-step TD target r + gamma * V(s') * (1 - done); the terminal mask removes the bootstrap at the end."""
    if algo == "reinforce":
        return discounted_returns(Rs, gamma).detach()
    return (Rs + gamma * V2 * (1.0 - D)).detach()


def standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-8)


class PGAgent:
    """algo: 'reinforce' or 'a2c'. One actor step and one critic step per rollout of n_envs complete campaigns."""

    def __init__(self, obs_dim: int, n_actions: int, algo: str, lr: float, gamma: float, mask: str = "full",
                 ent_coef: float = 0.01, clip: float = 1.0, reward_scale: float = 100.0, n_envs: int = 16,
                 seed: int = 0, device="cpu"):
        if algo not in ("reinforce", "a2c"):
            raise ValueError("algo must be 'reinforce' or 'a2c'")
        torch.manual_seed(seed)
        self.algo, self.lr, self.gamma, self.ent_coef, self.clip = algo, lr, gamma, ent_coef, clip
        self.reward_scale, self.n_envs, self.seed, self.dev = reward_scale, n_envs, seed, torch.device(device)
        self.obs_dim, self.A, self.mask_kind = obs_dim, n_actions, mask
        self.mask = obs_mask(obs_dim, mask, self.dev)
        self.actor = mlp(obs_dim, n_actions).to(self.dev)
        self.critic = mlp(obs_dim, 1).to(self.dev)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.updates = self.episodes = self.transitions = 0

    # ----- policy ---------------------------------------------------------------------------------------------
    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs * self.mask)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs * self.mask).squeeze(-1)

    def act(self, obs: torch.Tensor, greedy: bool = True) -> torch.Tensor:
        with torch.no_grad():
            lg = self.logits(obs)
            if greedy:
                return lg.argmax(-1)
            return torch.multinomial(F.softmax(lg, -1), 1, generator=self.gen).squeeze(-1)

    def __call__(self, obs, env):  # frozen greedy policy for evaluation
        return self.act(obs, greedy=True)

    # ----- training -------------------------------------------------------------------------------------------
    def rollout(self, env, gene_idx, pool_seeds):
        """Complete campaigns with sampled actions. Returns tensors shaped (T, n, ...) and raw (unscaled) rewards."""
        obs = env.reset(pool_seeds, gene_idx)
        O, A, R, O2, D = [], [], [], [], []
        done = False
        while not done:
            a = self.act(obs, greedy=False)
            nxt, r, done, _ = env.step(a)
            O.append(obs)
            A.append(a)
            R.append(r.float())
            O2.append(nxt)
            D.append(torch.full_like(r.float(), float(done)))
            obs = nxt
        return torch.stack(O), torch.stack(A), torch.stack(R), torch.stack(O2), torch.stack(D)

    def update(self, O, A, R, O2, D) -> dict:
        T, n = A.shape
        Rs = R * self.reward_scale
        flatO = O.reshape(T * n, -1)
        V = self.value(flatO).reshape(T, n)
        with torch.no_grad():
            V2 = self.value(O2.reshape(T * n, -1)).reshape(T, n)
        target = compute_targets(Rs, V2, D, self.algo, self.gamma)
        adv = standardise((target - V).detach())                           # detached advantage
        self.last_adv_requires_grad = adv.requires_grad
        lg = self.logits(flatO)
        logp_all = F.log_softmax(lg, -1)
        logp = logp_all.gather(1, A.reshape(-1, 1)).squeeze(1)
        entropy = -(logp_all.exp() * logp_all).sum(-1)
        loss_a = -(logp * adv.reshape(-1)).mean() - self.ent_coef * entropy.mean()
        loss_c = F.mse_loss(V, target)
        self.opt_a.zero_grad()
        loss_a.backward()
        gn_a = float(nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip))
        self.opt_a.step()
        self.opt_c.zero_grad()
        loss_c.backward()
        gn_c = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.clip))
        self.opt_c.step()
        self.updates += 1
        freq = [np.bincount(A[t].cpu().numpy(), minlength=self.A) / n for t in range(T)]
        return {"loss_actor": float(loss_a), "loss_critic": float(loss_c), "entropy": float(entropy.mean()),
                "grad_norm_actor": gn_a, "grad_norm_critic": gn_c, "action_freq": np.array(freq)}

    def train(self, env, gene_idx, episodes: int, log_every: int = 1) -> list[dict]:
        n = self.n_envs
        n_upd = math.ceil(episodes / n)
        log = []
        for u in range(n_upd):
            seeds = [10**6 + self.seed * 10**5 + u * n + i for i in range(n)]
            t0 = time.perf_counter()
            O, A, R, O2, D = self.rollout(env, gene_idx, seeds)
            info = self.update(O, A, R, O2, D)
            T = A.shape[0]
            self.episodes += n
            self.transitions += T * n
            ret = R.sum(0)                                                   # fraction of pool hits (unscaled)
            row = {"update": self.updates, "episodes": self.episodes, "transitions": self.transitions,
                   "return_mean": float(ret.mean()), "seconds": time.perf_counter() - t0,
                   **{k: v for k, v in info.items() if k != "action_freq"}}
            for t in range(T):
                for a in range(self.A):
                    row[f"freq_t{t + 1}_a{a}"] = float(info["action_freq"][t, a])
            if u % log_every == 0 or u == n_upd - 1:
                log.append(row)
        return log

    # ----- checkpoints ----------------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(),
                "counters": {"updates": self.updates, "episodes": self.episodes, "transitions": self.transitions},
                "gen_state": self.gen.get_state(), "torch_rng": torch.get_rng_state(),
                "config": {"algo": self.algo, "lr": self.lr, "gamma": self.gamma, "mask": self.mask_kind,
                           "ent_coef": self.ent_coef, "clip": self.clip, "reward_scale": self.reward_scale,
                           "n_envs": self.n_envs, "seed": self.seed, "obs_dim": self.obs_dim, "n_actions": self.A}}

    def save(self, path, extra: dict | None = None) -> None:
        torch.save({**self.state(), **(extra or {})}, path)

    def load(self, path) -> dict:
        d = torch.load(path, map_location=self.dev, weights_only=False)
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        if "opt_a" in d:
            self.opt_a.load_state_dict(d["opt_a"])
            self.opt_c.load_state_dict(d["opt_c"])
        return d


# ----- schedule cloning -------------------------------------------------------------------------------------------
def collect_schedule_corpus(env, gene_idx, schedule_fn, n: int = 200, base: int = 2 * 10**6, batch: int = 50):
    """Teacher corpus on TRAINING genes: normalised observations, round index, schedule action, raw reward."""
    O, T_, A, R = [], [], [], []
    for s in range(0, n, batch):
        seeds = [base + i for i in range(s, min(s + batch, n))]
        obs = env.reset(seeds, gene_idx)
        Os, As, Rs, Ts, done = [], [], [], [], False
        while not done:
            a = schedule_fn(obs, env)
            Ts.append(torch.full_like(a, env.core.t))
            nxt, r, done, _ = env.step(a)
            Os.append(obs)
            As.append(a)
            Rs.append(r.float())
            obs = nxt
        O.append(torch.stack(Os))
        A.append(torch.stack(As))
        R.append(torch.stack(Rs))
        T_.append(torch.stack(Ts))
    return torch.cat(O, 1), torch.cat(T_, 1), torch.cat(A, 1), torch.cat(R, 1)   # (T, n, ...)


def fit_clone(agent: PGAgent, O, A, eps: float = 0.1, epochs: int = 400, lr: float = 1e-3) -> list[float]:
    """Fit agent.actor to an epsilon-soft teacher using clock inputs only (non-clock first-layer weights stay 0)."""
    zero_nonclock_inputs(agent.actor)
    m = obs_mask(O.shape[-1], "clock", O.device)
    X, Y = (O.reshape(-1, O.shape[-1]) * m), A.reshape(-1)
    target = torch.full((len(Y), agent.A), eps / agent.A, device=O.device)
    target[torch.arange(len(Y)), Y] += 1.0 - eps
    opt = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        loss = -(target * F.log_softmax(agent.actor(X), -1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist


def fit_value(critic: nn.Sequential, O, R, gamma: float, mask: torch.Tensor, reward_scale: float = 100.0,
              epochs: int = 400, lr: float = 1e-3) -> list[float]:
    """Fit a value baseline to the teacher corpus returns (scaled), with the condition's observation mask."""
    G = discounted_returns(R * reward_scale, gamma)
    X, Y = O.reshape(-1, O.shape[-1]) * mask, G.reshape(-1)
    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        loss = F.mse_loss(critic(X).squeeze(-1), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist

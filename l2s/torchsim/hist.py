"""TC3 (schema tc3-v1): optional legal campaign history and richer current observations, and matched A2C learners.

Design: report/tc3/plan.md. Written for this project. TC1/TC2 modules are not modified.

Every policy input is legal: gene features (projected with statistics fitted on TRAINING genes only), predictor
outputs, and outcomes of genes that are already measured. The true hit count, recall, pool-relative cutoff, evaluator
information and the training reward never enter a token; rewards are used only in the losses.

Conditions (actor and critic are separate networks reading the same inputs):
  ff_summary   current 32-dim summary, MLP 2x64 (as TC2)
  gru_summary  summary + previous action (sentinel at t=0), GRU over the campaign history
  gru_rich     gru_summary inputs + set-encoder embedding of measured-gene and proposal-candidate tokens
"""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l2s.torchsim.pg import CLOCK_DIMS, compute_targets, discounted_returns, mlp, standardise

SCHEMA = "tc3-v1"
CONDITIONS = ("ff_summary", "gru_summary", "gru_rich")
N_PROJ = 16
# token channels: projected features (16) | y | proxy-hit flag | measurement round | |mu| | sigma | support | |corr| | measured
C_Y, C_HIT, C_ROUND, C_MU, C_SD, C_SUP, C_CORR, C_MEAS = range(N_PROJ, N_PROJ + 8)
D_TOK = N_PROJ + 8


# ----- legal gene representations ---------------------------------------------------------------------------------
def _pca(X: torch.Tensor, train_idx, k: int):
    """Whitened PCA on TRAINING rows, CPU float64, deterministic sign (largest-|loading| entry positive)."""
    tr = torch.as_tensor(np.asarray(train_idx), dtype=torch.long)
    Xt = X.detach().cpu().double()[tr]
    mean = Xt.mean(0)
    _, S, Vh = torch.linalg.svd(Xt - mean, full_matrices=False)
    V = Vh[:k]
    sign = torch.sign(V.gather(1, V.abs().argmax(1, keepdim=True)))
    W = (V * sign).T / (S[:k] / math.sqrt(len(tr) - 1))
    return mean, W


def fit_projection(Xg: torch.Tensor, train_idx, k: int = N_PROJ) -> torch.Tensor:
    """Whitened PCA of the standardised gene features, fitted on TRAINING genes only; returns (Ngenes, k) float32."""
    mean, W = _pca(Xg, train_idx, k)
    return ((Xg.double() - mean.to(Xg.device)) @ W.to(Xg.device)).float()


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a))
        h.update(f"{a.dtype}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _fingerprints(Xg, y, train_idx, obs_mean, obs_std, actions) -> dict:
    tr = np.asarray(train_idx, dtype=np.int64)
    yc = y.detach().cpu().float() if torch.is_tensor(y) else torch.as_tensor(np.asarray(y), dtype=torch.float32)
    return {"features": _sha(Xg.detach().cpu().float()), "train_idx": _sha(tr), "labels_train": _sha(yc[tr]),
            "obs_stats": _sha(np.asarray(obs_mean, np.float32), np.asarray(obs_std, np.float32)),
            "actions": [int(a) for a in actions], "n_genes": int(Xg.shape[0]), "d_feat": int(Xg.shape[1]),
            "d_sum": int(len(obs_mean)), "d_tok": D_TOK}


def fit_preproc(Xg, y, train_idx, obs_mean, obs_std, actions, k: int = N_PROJ) -> dict:
    """Observation preprocessing for schema tc3-v1, fitted ONCE on training genes (CPU, float64) and persisted.
    Clone, fine-tuning and evaluation reuse this artifact; `check_preproc` rejects changed inputs."""
    mean, W = _pca(Xg, train_idx, k)
    tr = np.asarray(train_idx, dtype=np.int64)
    yc = y.detach().cpu().double() if torch.is_tensor(y) else torch.as_tensor(np.asarray(y), dtype=torch.float64)
    s_y = float(yc[tr].std(unbiased=False))
    fp = _fingerprints(Xg, y, train_idx, obs_mean, obs_std, actions)
    pre = {"schema": SCHEMA, "k": k, "mean": mean, "W": W, "s_y": s_y, "fingerprints": fp}
    pre["preproc_id"] = _sha(mean, W, np.array([s_y]), np.frombuffer(json.dumps(fp, sort_keys=True).encode(), np.uint8))
    return pre


def check_preproc(pre: dict, Xg, y, train_idx, obs_mean, obs_std, actions) -> None:
    if pre.get("schema") != SCHEMA:
        raise ValueError(f"preprocessing schema {pre.get('schema')} != {SCHEMA}")
    now = _fingerprints(Xg, y, train_idx, obs_mean, obs_std, actions)
    bad = [k for k in now if now[k] != pre["fingerprints"].get(k)]
    if bad:
        raise ValueError(f"preprocessing artifact does not match the current data/config: {bad}")


def apply_preproc(pre: dict, Xg: torch.Tensor) -> torch.Tensor:
    return ((Xg.double() - pre["mean"].to(Xg.device)) @ pre["W"].to(Xg.device)).float()


def rich_tokens(c, props: torch.Tensor, Zg: torch.Tensor, s_y: float) -> dict:
    """Measured-gene tokens (padded to B*(T+1) with a mask) and one token per (action, slot) of the proposals.
    Label channels (y, proxy-hit flag) are filled only for measured genes; candidate tokens carry zeros there."""
    N, B, T, n = c.N, c.B, c.T, c.n
    nmax = B * (T + 1)
    L = c.order[:, :n]                                        # measured pool positions, chronological
    y = c.Yp.gather(1, L)
    meas = Zg.new_zeros(N, nmax, D_TOK)
    meas[:, :n, :N_PROJ] = Zg[c.idx.gather(1, L)]
    meas[:, :n, C_Y] = y / s_y
    meas[:, :n, C_HIT] = (y.abs() >= c.tau).float()
    meas[:, :n, C_ROUND] = (torch.arange(n, device=y.device) // B).float() / (T + 1)
    meas[:, :n, C_MEAS] = 1.0
    mask = torch.zeros(N, nmax, dtype=torch.bool, device=y.device)
    mask[:, :n] = True
    A = props.shape[1]
    pp = props.reshape(N, A * B)
    cand = Zg.new_zeros(N, A * B, D_TOK)
    cand[..., :N_PROJ] = Zg[c.idx.gather(1, pp)]
    cand[..., C_MU] = c.mu.abs().gather(1, pp) / s_y
    cand[..., C_SD] = c.sigma.gather(1, pp) / s_y
    cand[..., C_SUP] = c.S.max(2).values.gather(1, pp)
    if c.corr is not None:
        cand[..., C_CORR] = c.corr.abs().gather(1, pp) / s_y
    return {"meas": meas, "mask": mask, "cand": cand.reshape(N, A, B, D_TOK)}


class HistEnv:
    """Wraps vec.BatchScreenEnv; returns a dict step token per decision round. `prev` is the previous action
    (index A = sentinel for the initial random batch). Rewards and evaluator info pass through unchanged."""

    def __init__(self, env, Zg: torch.Tensor, s_y: float, rich: bool = True, preproc_id: str | None = None):
        self.env, self.Zg, self.s_y, self.rich, self.preproc_id = env, Zg, float(s_y), rich, preproc_id
        self.A, self.dev = env.A, env.dev

    @property
    def core(self):
        return self.env.core

    @property
    def props(self):
        return self.env.props

    def reset(self, pool_seeds, gene_idx):
        obs = self.env.reset(pool_seeds, gene_idx)
        self.prev = torch.full((self.core.N,), self.A, dtype=torch.long, device=self.dev)
        return self._tok(obs)

    def step(self, actions):
        obs, r, done, info = self.env.step(actions)
        self.prev = actions.clone().to(self.dev)
        return self._tok(obs), r, done, info

    def _tok(self, obs):
        d = {"sum": obs, "prev": F.one_hot(self.prev, self.A + 1).float()}
        if self.rich:
            d.update(rich_tokens(self.core, self.env.props, self.Zg, self.s_y))
        return d


def stack_tokens(toks: list[dict]) -> dict:
    return {k: torch.stack([t[k] for t in toks]) for k in toks[0]}


def slice_tokens(tok: dict, sl) -> dict:
    return {k: v[sl] for k, v in tok.items()}


def cat_tokens(toks: list[dict], dim: int = 1) -> dict:
    return {k: torch.cat([t[k] for t in toks], dim) for k in toks[0]}


# ----- networks ---------------------------------------------------------------------------------------------------
class SetEncoder(nn.Module):
    """Shared token MLP; masked mean+max over measured tokens, mean per action over candidate slots, max over all
    candidates; Linear -> 64. Order-invariant within a set; padded measured slots have no effect."""

    def __init__(self, A: int, h: int = 32, out: int = 64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(D_TOK, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.out = nn.Sequential(nn.Linear(2 * h + A * h + h, out), nn.ReLU())

    def forward(self, meas, mask, cand):
        hm = self.phi(meas)                                       # (..., M, h)
        m = mask.unsqueeze(-1)
        mean = (hm * m).sum(-2) / m.sum(-2).clamp(min=1)
        mx = hm.masked_fill(~m, float("-inf")).amax(-2)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        hc = self.phi(cand)                                       # (..., A, B, h)
        per_a = hc.mean(-2).flatten(-2)
        cmax = hc.amax((-3, -2))
        return self.out(torch.cat([mean, mx, per_a, cmax], -1))


class SeqNet(nn.Module):
    def __init__(self, kind: str, A: int, d_sum: int, d_out: int, h: int = 64):
        super().__init__()
        if kind not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        self.kind = kind
        if kind == "ff_summary":
            self.body = mlp(d_sum, d_out)
            return
        d_in = d_sum + A + 1
        if kind == "gru_rich":
            self.enc = SetEncoder(A)
            d_in += 64
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.ReLU())   # bounded GRU input (no saturation)
        self.gru = nn.GRU(h, h)                                   # (T, n, h): time-major, causal
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d_out))

    def _x(self, tok):
        x = [tok["sum"], tok["prev"]]
        if self.kind == "gru_rich":
            x.append(self.enc(tok["meas"], tok["mask"], tok["cand"]))
        return self.inp(torch.cat(x, -1))

    def forward_seq(self, toks: dict) -> torch.Tensor:
        """toks with leading (T, n): outputs (T, n, d_out). Hidden state starts at zero (one campaign per column)."""
        if self.kind == "ff_summary":
            return self.body(toks["sum"])
        out, _ = self.gru(self._x(toks))
        return self.head(out)

    def step(self, tok: dict, h):
        """One round for n campaigns: tok with leading (n,), h (1, n, h) or None (= zeros, campaign start)."""
        if self.kind == "ff_summary":
            return self.body(tok["sum"]), None
        out, h = self.gru(self._x(tok).unsqueeze(0), h)
        return self.head(out[0]), h


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# ----- learner ----------------------------------------------------------------------------------------------------
class SeqAgent:
    """One-step A2C (identical estimator for every condition) with full BPTT over the 10-round campaign."""

    def __init__(self, kind: str, A: int, d_sum: int, lr: float = 1e-3, gamma: float = 1.0, ent_coef: float = 0.01,
                 clip: float = 1.0, reward_scale: float = 100.0, n_envs: int = 16, seed: int = 0, device="cpu"):
        torch.manual_seed(seed)
        self.kind, self.A, self.d_sum = kind, A, d_sum
        self.lr, self.gamma, self.ent_coef, self.clip = lr, gamma, ent_coef, clip
        self.reward_scale, self.n_envs, self.seed, self.dev = reward_scale, n_envs, seed, torch.device(device)
        self.actor = SeqNet(kind, A, d_sum, A).to(self.dev)
        self.critic = SeqNet(kind, A, d_sum, 1).to(self.dev)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.updates = self.episodes = self.transitions = 0
        self.h = None
        self.preproc_id = None          # set to the environment's preprocessing artifact id

    # evaluation interface for vec.evaluate (frozen greedy policy; hidden state reset per campaign chunk)
    def reset(self, n):
        self.h = None

    def __call__(self, tok, env):
        with torch.no_grad():
            lg, self.h = self.actor.step(tok, self.h)
        return lg.argmax(-1)

    def rollout(self, env, gene_idx, pool_seeds, greedy: bool = False):
        """Complete campaigns. Returns tokens (T+1, n, ...), actions/rewards/done (T, n)."""
        tok = env.reset(pool_seeds, gene_idx)
        toks, A, R, D, h, done = [tok], [], [], [], None, False
        while not done:
            with torch.no_grad():
                lg, h = self.actor.step(tok, h)
                a = lg.argmax(-1) if greedy else torch.multinomial(F.softmax(lg, -1), 1, generator=self.gen).squeeze(-1)
            tok, r, done, _ = env.step(a)
            toks.append(tok)
            A.append(a)
            R.append(r.float())
            D.append(torch.full_like(r.float(), float(done)))
        return stack_tokens(toks), torch.stack(A), torch.stack(R), torch.stack(D)

    def update(self, toks, A, R, D) -> dict:
        T, n = A.shape
        Rs = R * self.reward_scale
        V_all = self.critic.forward_seq(toks).squeeze(-1)                   # (T+1, n)
        V, V2 = V_all[:T], V_all[1:].detach()
        target = compute_targets(Rs, V2, D, "a2c", self.gamma)              # r + gamma V(h_{t+1}) (1 - done)
        adv = standardise((target - V).detach())
        self.last_adv_requires_grad = adv.requires_grad
        logp_all = F.log_softmax(self.actor.forward_seq(toks)[:T], -1)      # (T, n, A)
        logp = logp_all.gather(2, A.unsqueeze(-1)).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(-1)
        loss_a = -(logp * adv).mean() - self.ent_coef * entropy.mean()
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
        return {"loss_actor": loss_a.item(), "loss_critic": loss_c.item(), "entropy": entropy.mean().item(),
                "grad_norm_actor": gn_a, "grad_norm_critic": gn_c, "action_freq": np.array(freq)}

    def train(self, env, gene_idx, episodes: int) -> list[dict]:
        n, log = self.n_envs, []
        for u in range(math.ceil(episodes / n)):
            seeds = [10**6 + self.seed * 10**5 + u * n + i for i in range(n)]   # same streams as TC2
            t0 = time.perf_counter()
            toks, A, R, D = self.rollout(env, gene_idx, seeds)
            info = self.update(toks, A, R, D)
            self.episodes += n
            self.transitions += A.shape[0] * n
            row = {"update": self.updates, "episodes": self.episodes, "transitions": self.transitions,
                   "return_mean": float(R.sum(0).mean()), "seconds": time.perf_counter() - t0,
                   **{k: v for k, v in info.items() if k != "action_freq"}}
            for t in range(A.shape[0]):
                for a in range(self.A):
                    row[f"freq_t{t + 1}_a{a}"] = float(info["action_freq"][t, a])
            log.append(row)
        return log

    def state(self) -> dict:
        return {"schema": SCHEMA, "condition": self.kind, "preproc_id": self.preproc_id,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "counters": {"updates": self.updates, "episodes": self.episodes, "transitions": self.transitions},
                "config": {"lr": self.lr, "gamma": self.gamma, "ent_coef": self.ent_coef, "clip": self.clip,
                           "reward_scale": self.reward_scale, "n_envs": self.n_envs, "seed": self.seed,
                           "d_sum": self.d_sum, "n_actions": self.A, "algo": "a2c"},
                "n_params": {"actor": n_params(self.actor), "critic": n_params(self.critic)}}

    def save(self, path, extra: dict | None = None) -> None:
        torch.save({**self.state(), **(extra or {})}, path)

    def load(self, path) -> dict:
        d = torch.load(path, map_location=self.dev, weights_only=False)
        if d.get("schema") != SCHEMA or d.get("condition") != self.kind:
            raise ValueError(f"checkpoint schema/condition {d.get('schema')}/{d.get('condition')} != "
                             f"{SCHEMA}/{self.kind}")
        if d.get("preproc_id") != self.preproc_id:
            raise ValueError(f"checkpoint preprocessing {d.get('preproc_id')} != environment {self.preproc_id}")
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        return d


# ----- schedule cloning (same protocol for every condition) -------------------------------------------------------
def collect_corpus(henv, gene_idx, schedule_fn, n: int, base: int = 2 * 10**6, batch: int = 50):
    """Schedule rollouts on TRAINING genes. Tokens (T+1, n, ...), schedule actions and raw rewards (T, n)."""
    parts = []
    for s in range(0, n, batch):
        seeds = [base + i for i in range(s, min(s + batch, n))]
        tok = henv.reset(seeds, gene_idx)
        toks, A, R, done = [tok], [], [], False
        while not done:
            a = schedule_fn(tok["sum"], henv.env)
            tok, r, done, _ = henv.step(a)
            toks.append(tok)
            A.append(a)
            R.append(r.float())
        parts.append((stack_tokens(toks), torch.stack(A), torch.stack(R)))
    return (cat_tokens([p[0] for p in parts]), torch.cat([p[1] for p in parts], 1),
            torch.cat([p[2] for p in parts], 1))


def clock_only_actor(net: SeqNet):
    """TC2 warm-start protocol for any condition: input-layer weights of every non-clock input (summary entries
    other than t/T and (T-t)/T, previous action, set-encoder embedding) set to 0 and their gradients masked, so the
    cloned actor depends on the round only. Fine-tuning later trains all weights. Returns the hook handle."""
    lin = net.body[0] if net.kind == "ff_summary" else net.inp[0]
    keep = torch.zeros(lin.weight.shape[1], dtype=lin.weight.dtype, device=lin.weight.device)
    keep[list(CLOCK_DIMS)] = 1.0
    with torch.no_grad():
        lin.weight.mul_(keep)
    return lin.weight.register_hook(lambda g: g * keep)


def fit_clone(agent: SeqAgent, toks, A, R, eps: float = 0.1, epochs: int = 400, lr: float = 1e-3,
              clock_only: bool = True) -> dict:
    """Actor: epsilon-soft cross-entropy to the schedule action (clock-only inputs by default, as TC2).
    Critic: MSE to the scaled Monte Carlo return with all of the condition's inputs. Full-batch Adam."""
    T = A.shape[0]
    target = torch.full((*A.shape, agent.A), eps / agent.A, device=A.device)
    target.scatter_add_(2, A.unsqueeze(-1), torch.full((*A.shape, 1), 1.0 - eps, device=A.device))
    G = discounted_returns(R * agent.reward_scale, agent.gamma)
    hook = clock_only_actor(agent.actor) if clock_only else None
    oa = torch.optim.Adam(agent.actor.parameters(), lr=lr)
    oc = torch.optim.Adam(agent.critic.parameters(), lr=lr)
    la = lc = None
    for _ in range(epochs):
        la = -(target * F.log_softmax(agent.actor.forward_seq(toks)[:T], -1)).sum(-1).mean()
        oa.zero_grad()
        la.backward()
        oa.step()
        lc = F.mse_loss(agent.critic.forward_seq(toks)[:T].squeeze(-1), G)
        oc.zero_grad()
        lc.backward()
        oc.step()
    if hook is not None:
        hook.remove()
    return {"bc_final_loss": la.item(), "value_final_mse": lc.item()}

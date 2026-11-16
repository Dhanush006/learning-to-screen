"""Behaviour cloning from the hindsight oracle, and PPO initialised from the cloned policy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from l2s.agents.sb3 import SB3Agent
from l2s.policies import oracle
from l2s.policies.rules import CallablePolicy


def make_mlp(obs_dim: int, n_actions: int, hidden=(64, 64)) -> nn.Sequential:
    """Same layout and activation (Tanh) as the SB3 MlpPolicy actor, so weights can be copied across."""
    layers, d = [], obs_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, n_actions))
    return nn.Sequential(*layers)


def fit_bc(obs, actions, n_actions: int, hidden=(64, 64), epochs: int = 50, lr: float = 1e-3, batch: int = 256,
           seed: int = 0, val_frac: float = 0.1):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(obs))
    n_val = int(len(obs) * val_frac)
    va, tr = idx[:n_val], idx[n_val:]
    X, Y = torch.as_tensor(obs), torch.as_tensor(actions)
    counts = np.bincount(actions[tr], minlength=n_actions).astype(float)
    weight = torch.as_tensor(len(tr) / (n_actions * np.maximum(counts, 1.0)), dtype=torch.float32)
    net = make_mlp(obs.shape[1], n_actions, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss(weight=weight)
    log = []
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = lossf(net(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = float((net(X[va]).argmax(1) == Y[va]).float().mean())
        log.append({"epoch": ep + 1, "loss": float(loss.item()), "val_acc": acc})
    majority = float(counts.max() / counts.sum())
    return net, log, majority


def _oracle_data(env, cfg):
    a = cfg["agent"]
    feats = cfg["data"].get("features") or "string"
    cache = Path(f"data/cache/oracle_norand_{feats}_{cfg['env']['readout']}_{a.get('n_demos', 2000)}.npz")
    return oracle.collect(env, a.get("n_demos", 2000), cache, exclude_random=True)


class BCAgent:
    def __init__(self, env, cfg, seed: int):
        self.env, self.cfg, self.seed = env, cfg, seed
        self.net = make_mlp(env.observation_space.shape[0], env.action_space.n, tuple(cfg["agent"].get("hidden", (64, 64))))

    def train_all(self) -> list[dict]:
        a = self.cfg["agent"]
        O, A, R = _oracle_data(self.env, self.cfg)
        self.net, log, majority = fit_bc(O, A, self.env.action_space.n, tuple(a.get("hidden", (64, 64))),
                                         a.get("epochs", 50), a.get("lr", 1e-3), seed=self.seed)
        for row in log:
            row.update(majority=majority, oracle_return=float(R.mean()))
        return log

    def greedy_policy(self):
        def fn(obs, env):
            with torch.no_grad():
                return int(self.net(torch.as_tensor(obs, dtype=torch.float32)).argmax())
        return CallablePolicy(fn)

    def save(self, path: Path) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: Path) -> None:
        self.net.load_state_dict(torch.load(path, map_location="cpu"))


def init_ppo_from_bc(model, net: nn.Sequential) -> None:
    """Copy BC weights into the SB3 PPO actor: hidden layers -> mlp_extractor.policy_net, last layer -> action_net."""
    lin = [m for m in net if isinstance(m, nn.Linear)]
    tgt = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [model.policy.action_net]
    assert len(lin) == len(tgt), "BC and PPO actor layouts differ"
    with torch.no_grad():
        for s, t in zip(lin, tgt):
            t.weight.copy_(s.weight)
            t.bias.copy_(s.bias)


class BCPPOAgent(SB3Agent):
    def __init__(self, env, cfg, seed: int):
        sb3_cfg = {**cfg, "agent": {k: v for k, v in cfg["agent"].items() if k not in ("n_demos", "epochs", "lr")}}
        super().__init__(env, sb3_cfg, "ppo", seed)
        self.bc = BCAgent(env, cfg, seed)

    def train_total(self, timesteps: int) -> list[dict]:
        bc_log = self.bc.train_all()
        init_ppo_from_bc(self.model, self.bc.net)
        log = super().train_total(timesteps)
        return [{"phase": "bc", **r} for r in bc_log] + [{"phase": "ppo", **r} for r in log]

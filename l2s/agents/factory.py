"""Build agents by method name, train them, and reload saved policies (for transfer)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

POLICY_FILE = "policy.pkl"


def build_agent(method: str, env, cfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    if method in ("tabq", "sarsa"):
        from l2s.agents.tabular import TabularQ

        return TabularQ(env, cfg, rng, on_policy=(method == "sarsa"))
    if method == "dqn":
        from l2s.agents.dqn import DQN

        return DQN(env, cfg, rng)
    if method == "bc":
        from l2s.agents.bc import BCAgent

        return BCAgent(env, cfg, seed)
    if method == "bc_ppo":
        from l2s.agents.bc import BCPPOAgent

        return BCPPOAgent(env, cfg, seed)
    if method in ("ppo", "a2c", "sac"):
        from l2s.agents.sb3 import SB3Agent

        return SB3Agent(env, cfg, method, seed)
    raise NotImplementedError(f"agent {method!r} is not implemented yet")


def train_agent(method: str, env, cfg: dict, seed: int, out: Path):
    """Train, save the policy into `out`, return (greedy policy, train log)."""
    agent = build_agent(method, env, cfg, seed)
    if hasattr(agent, "train_all"):  # behaviour cloning: fixed dataset, no environment steps
        log = agent.train_all()
    elif hasattr(agent, "train_total"):  # Stable-Baselines3 agents train by environment steps
        log = agent.train_total(cfg["train"]["timesteps"])
    else:
        log = [agent.train_episode() for _ in range(cfg["train"]["episodes"])]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    agent.save(out / POLICY_FILE)
    return agent.greedy_policy(), pd.DataFrame(log)


def load_policy(run_dir: Path, env):
    """Rebuild the greedy policy of a finished run on a (possibly different-readout) env."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    agent = build_agent(cfg["method"], env, cfg, int(cfg["train"]["seed"]))
    agent.load(run_dir / POLICY_FILE)
    return agent.greedy_policy()

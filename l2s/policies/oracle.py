"""Hindsight oracle in the v1 rule space: each round, pick the rule whose batch holds the most TRUE hits.

It reads the hidden labels, so it is an upper bound for any v1 policy, not a usable method."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class HindsightOracle:
    """exclude_random=True restricts the choice to the model-based rules (actions 1-5). The random batch can win a
    round only by a lucky draw that no policy can foresee, so demonstrations exclude it; the unrestricted oracle is
    kept as the ceiling."""
    returns_batch = False

    def __init__(self, exclude_random: bool = False):
        self.first = 1 if exclude_random else 0

    def reset(self) -> None: ...

    def act(self, obs, env) -> int:
        hits = [int(env.core.hits[b, 0].sum()) for b in env.candidate_batches()[self.first:]]
        return self.first + int(np.argmax(hits))  # ties -> lowest index


ORACLE_SEED_BASE = 3_000_000  # oracle demonstration pools: training genes, disjoint from other seed ranges


def collect(env, n_episodes: int, cache: Path | None = None, exclude_random: bool = True):
    """(obs, actions, returns) from oracle demonstrations on fixed pools; cached so every seed uses the same data."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return z["obs"], z["actions"], z["returns"]
    pol, O, A, R = HindsightOracle(exclude_random), [], [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=ORACLE_SEED_BASE + i)
        done, G = False, 0.0
        while not done:
            a = pol.act(obs, env)
            O.append(obs)
            A.append(a)
            obs, r, done, _, _ = env.step(a)
            G += r
        R.append(G)
    O, A, R = np.array(O, np.float32), np.array(A, np.int64), np.array(R, np.float32)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache).with_name(f"{Path(cache).stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, obs=O, actions=A, returns=R)
        os.replace(tmp, cache)
    return O, A, R

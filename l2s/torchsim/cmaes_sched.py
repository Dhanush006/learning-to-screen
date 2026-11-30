"""TC4 derivative-free search: CMA-ES (Hansen; pycma) over open-loop per-round schedules in the TC2 action set.

A candidate is a real vector x of length T * A (T decision rounds, A = 8 rules). Its schedule plays
a_t = argmax_a x[t, a] in decision round t for every campaign, whatever the campaign observes (open loop, like the
TC2 schedule). The search starts at the TC2 schedule (x[t, a] = 1 for the schedule's action, 0 otherwise) with step
size sigma0. Fitness = mean return (fraction of pool hits found by the chosen batches) of the candidate on a fresh
set of TRAINING-gene campaigns each generation; all candidates of a generation share those campaigns (common random
numbers). Nothing here reads validation or test genes. The final schedule is the argmax of the final CMA mean.
"""
from __future__ import annotations

import time

import numpy as np
import torch


class SeqPolicy:
    """Open-loop schedule(s). table: (T,) or (n, T) long tensor of policy-action indices; row i drives campaign i."""

    def __init__(self, table):
        self.table = torch.as_tensor(table, dtype=torch.long)

    def __call__(self, obs, env):
        t = env.core.t
        tab = self.table.to(obs.device)
        if tab.dim() == 1:
            return torch.full((obs.shape[0],), int(tab[t]), dtype=torch.long, device=obs.device)
        return tab[:, t]


def decode(x: np.ndarray, T: int, A: int) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(T, A).argmax(1)


def encode(actions, A: int, scale: float = 1.0) -> np.ndarray:
    x = np.zeros((len(actions), A))
    x[np.arange(len(actions)), np.asarray(actions)] = scale
    return x.ravel()


def schedule_actions(early: int, switch: int, late: int, T: int) -> list[int]:
    """Same rule as l2s.torchsim.vec.schedule: action `early` while env.core.t < switch, then `late`."""
    return [early if t < switch else late for t in range(T)]


def returns_of(tables: np.ndarray, env, gene_idx, pool_seeds, batch: int) -> np.ndarray:
    """Mean return of each schedule in `tables` (k, T) over the same `pool_seeds`. Runs k * len(pool_seeds)
    campaigns in chunks of at most `batch` campaigns."""
    k, P = tables.shape[0], len(pool_seeds)
    rows = np.repeat(np.arange(k), P)
    seeds = np.tile(np.asarray(pool_seeds), k)
    out = np.zeros(k * P)
    for s in range(0, k * P, batch):
        sl = slice(s, min(s + batch, k * P))
        obs = env.reset([int(v) for v in seeds[sl]], gene_idx)
        pol = SeqPolicy(torch.as_tensor(tables[rows[sl]]))
        ret = torch.zeros(obs.shape[0], device=obs.device)
        done = False
        while not done:
            obs, r, done, _ = env.step(pol(obs, env))
            ret += r.float()
        out[sl] = ret.cpu().numpy()
    return out.reshape(k, P).mean(1)


def search(env, gene_idx, T: int, A: int, init_actions, seed: int, generations: int, pools: int,
           sigma0: float = 0.5, popsize: int | None = None, batch: int = 272, base: int = 3 * 10**6):
    """Run CMA-ES; returns (final schedule, log rows). Campaigns used = generations * popsize * pools."""
    import cma

    opts = {"seed": seed + 1, "verbose": -9, "maxiter": generations}     # pycma: seed 0 means "random"
    if popsize:
        opts["popsize"] = popsize
    es = cma.CMAEvolutionStrategy(encode(init_actions, A), sigma0, opts)
    log = []
    for g in range(generations):
        t0 = time.perf_counter()
        X = es.ask()
        tables = np.stack([decode(x, T, A) for x in X])
        seeds = [base + seed * 10**5 + g * pools + i for i in range(pools)]
        f = returns_of(tables, env, gene_idx, seeds, batch)
        es.tell(X, (-f).tolist())
        mean_sched = decode(es.mean, T, A)
        log.append({"generation": g + 1, "popsize": len(X), "campaigns": len(X) * pools,
                    "fitness_best": float(f.max()), "fitness_mean": float(f.mean()), "sigma": float(es.sigma),
                    "mean_schedule": " ".join(map(str, mean_sched)), "n_distinct": len({tuple(r) for r in tables}),
                    "seconds": time.perf_counter() - t0})
    return decode(es.mean, T, A), log

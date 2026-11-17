"""Paired evaluation: every method sees the same pools, summarised with bootstrap standard errors."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd


def make_pool_seeds(kind: str, n: int) -> list[int]:
    base = {"test": 5000, "val": 20000}[kind]
    return [base + i for i in range(n)]


def evaluate(policy, env_factory, pool_seeds, split: str = "test") -> pd.DataFrame:
    env = env_factory()
    names = env.readout_names
    rows = []
    for ps in pool_seeds:
        obs, _ = env.reset(seed=ps)
        policy.reset()
        c = env.core
        w = float(getattr(env, "w_task", np.nan))
        base = {"split": split, "pool_seed": ps, "w_task": w}
        base.update({f"n_hits_{n}": float(c.n_hits[i]) for i, n in enumerate(names)})
        rows.append({**base, "t": 0, "action": -1, "reward": 0.0, "batch_hr": float(c.last_hits[0]), "time_s": 0.0,
                     **{f"cum_found_{n}": float(c.found[i] / c.n_hits[i]) for i, n in enumerate(names)}})
        done, t0 = False, time.perf_counter()
        while not done:
            a = policy.act(obs, env)
            if getattr(policy, "returns_batch", False):
                obs, r, done, _, info = env.step_batch(a)
                a_log = -2
            else:
                obs, r, done, _, info = env.step(a)
                a_log = int(a) if np.ndim(a) == 0 else -3
            if hasattr(policy, "observe"):
                policy.observe(a, info, env)
            rows.append({**base, "t": c.t, "action": a_log, "reward": float(r), "batch_hr": float(c.last_hits[0]),
                         "time_s": time.perf_counter() - t0,
                         **{f"cum_found_{n}": float(c.found[i] / c.n_hits[i]) for i, n in enumerate(names)}})
    return pd.DataFrame(rows)


def bootstrap_se(x, n_boot: int = 2000, seed: int = 0) -> float:
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    return float(np.std([x[r.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]))


def episode_returns(df: pd.DataFrame) -> pd.Series:
    """Hits found by the chosen batches (initial random batch excluded), as a fraction of all hits."""
    return df.groupby(["pool_seed", "w_task"], dropna=False)["reward"].sum()


def summarize(df: pd.DataFrame) -> dict:
    ret = episode_returns(df)
    cf = [c for c in df.columns if c.startswith("cum_found_")]
    curve = df.groupby("t")[cf[0]].mean().values
    first, last = df[df.t == 0], df[df.t == df.t.max()]
    r0 = cf[0][len("cum_found_"):]
    extra = {}
    if f"n_hits_{r0}" in df.columns:  # absolute hit counts (first readout); 352 assays = initial 32 + 10 x 32
        n = last[f"n_hits_{r0}"].values
        tot = last[cf[0]].values * n
        inc = tot - first[cf[0]].values * first[f"n_hits_{r0}"].values
        assays = int(df.t.max() + 1) * 32
        extra = {"incremental_hits_mean": float(inc.mean()), "total_hits_mean": float(tot.mean()),
                 "total_recall_mean": float(last[cf[0]].mean()), "precision_all_assays": float((tot / assays).mean()),
                 "assays_total": assays, "assays_policy_selected": assays - 32, "pool_hits_mean": float(n.mean())}
    return {
        **extra,
        "return_mean": float(ret.mean()),
        "return_se_pools": float(ret.std(ddof=1) / np.sqrt(len(ret))) if len(ret) > 1 else 0.0,
        "curve": [float(v) for v in curve],
        "auc": float(curve.mean()),
        "per_readout_found": {c[len("cum_found_"):]: float(df[df.t == df.t.max()][c].mean()) for c in cf},
        "n_pools": int(len(ret)),
    }


def tradeoff_table(df: pd.DataFrame) -> dict:
    """Per w_task: mean task return and hits found per readout by the chosen batches (initial batch excluded)."""
    cf = [c for c in df.columns if c.startswith("cum_found_")]
    out = {}
    for w, g in df.groupby("w_task"):
        first = g[g.t == 0].set_index("pool_seed")
        last = g[g.t == g.t.max()].set_index("pool_seed")
        row = {"return": float(g.groupby("pool_seed").reward.sum().mean()), "n_pools": int(len(first))}
        for c in cf:
            d = last[c] - first[c]
            row[c[len("cum_found_"):]] = float(d.mean())
            row[c[len("cum_found_"):] + "_se"] = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        out[f"{w:.2f}"] = row
    return out


def paired_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    a, b = episode_returns(df_a), episode_returns(df_b)
    d = (a - b.reindex(a.index)).values
    r = np.random.default_rng(seed)
    bs = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def aggregate_seeds(summaries: list[dict]) -> dict:
    v = np.array([s["return_mean"] for s in summaries])
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, "n": len(v)}

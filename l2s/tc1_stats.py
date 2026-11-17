"""TC1 statistics: matched-pool effects with a crossed seed x pool bootstrap.

A run directory holds one training seed (learned methods) or the single deterministic run (fixed rules). For each
method we build a matrix R[s, p] of per-pool results (hits, not fractions, by default). Differences A - B are
averaged over pools that both methods share. The bootstrap resamples pools (shared by A and B, so the comparison
stays paired) and, independently, the training seeds of each learned method. A deterministic rule has one "seed";
copies of it are never treated as independent seeds. For v2, all task weights of a pool are averaged first, so the
weights stay clustered within their pool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def per_pool(run_dir: str | Path, split: str, metric: str = "incremental_hits") -> pd.Series:
    """One value per pool for one run. metric: incremental_hits | total_hits | return | auc.

    auc (TC2 secondary, frozen in report/tc2/plan.md): per campaign, trapezoidal area under total-hit recall
    (initial batch included) over the assay grid 32, 64, ..., 352, divided by the 320-assay span.

    incremental_hits / total_hits use the FIRST readout only. For the two-readout task use metric="return" (the
    task-weighted fraction of hits); multiply by about 150 for hit-equivalents."""
    e = pd.read_csv(Path(run_dir) / "eval_episodes.csv")
    e = e[e.split == split]
    cf = [c for c in e.columns if c.startswith("cum_found_")][0]
    r = cf[len("cum_found_"):]
    g = e.groupby(["pool_seed", "w_task"], dropna=False)
    if metric == "return":
        v = g.reward.sum()
    elif metric == "auc":
        def _auc(x):
            x = x.sort_values("t")
            assays = 32.0 * (x.t.values + 1)
            return float(np.trapezoid(x[cf].values, assays) / (assays[-1] - assays[0]))
        v = g.apply(_auc)
    else:
        last = g.apply(lambda x: x[x.t == x.t.max()].iloc[0])
        first = g.apply(lambda x: x[x.t == 0].iloc[0])
        tot = last[cf] * last[f"n_hits_{r}"]
        v = tot if metric == "total_hits" else tot - first[cf] * first[f"n_hits_{r}"]
    return v.groupby(level="pool_seed").mean()          # cluster v2 task weights within the pool


def matrix(run_dirs, split: str, metric: str = "incremental_hits") -> pd.DataFrame:
    """Rows = seeds (runs), columns = pool seeds."""
    return pd.DataFrame([per_pool(d, split, metric) for d in run_dirs])


def crossed_diff(A: pd.DataFrame, B: pd.DataFrame, n_boot: int = 4000, seed: int = 0,
                 paired_seeds: bool = False) -> dict:
    """Mean of (A - B) over shared pools, with a crossed bootstrap CI (pools paired; seeds resampled per method).
    paired_seeds=True (TC2): A and B rows are the same training seeds in the same order, resampled jointly."""
    pools = A.columns.intersection(B.columns)
    a, b = A[pools].values, B[pools].values
    est = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    P = len(pools)
    bs = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.integers(0, P, P)
        sa = rng.integers(0, a.shape[0], a.shape[0])
        sb = sa if paired_seeds else rng.integers(0, b.shape[0], b.shape[0])
        bs[i] = a[np.ix_(sa, p)].mean() - b[np.ix_(sb, p)].mean()
    if b.shape[0] == 1:
        per_seed = (a.mean(axis=1) - b.mean()).tolist()
    elif paired_seeds:
        per_seed = (a.mean(axis=1) - b.mean(axis=1)).tolist()
    else:
        per_seed = None
    return {"diff": est, "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
            "n_pools": int(P), "seeds_a": int(a.shape[0]), "seeds_b": int(b.shape[0]),
            "a_mean": float(a.mean()), "b_mean": float(b.mean()), "per_seed_diff": per_seed}

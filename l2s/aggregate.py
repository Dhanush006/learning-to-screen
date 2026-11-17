"""Read every results/**/summary.json and tabulate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LEARNED = {"tabq", "sarsa", "dqn", "ppo", "a2c", "sac", "bc", "bc_ppo"}  # "oracle" is a bound, not learned  # matched on `method`


def collect(results_root: str | Path = "results") -> pd.DataFrame:
    rows = []
    for p in Path(results_root).rglob("summary.json"):
        s = json.loads(p.read_text())
        rows.append({"path": str(p.parent), "exp": p.relative_to(results_root).parts[0], "method": s["method"],
                     "variant": s.get("variant", s["method"]), "readout": s["readout"], "seed": s["seed"],
                     "return_mean": s["return_mean"], "return_se_pools": s["return_se_pools"], "auc": s["auc"],
                     "train_time_s": s.get("train_time_s", np.nan)})
    return pd.DataFrame(rows)


def table_core(df: pd.DataFrame) -> pd.DataFrame:
    """Learned methods: mean +- SE over training seeds. Fixed rules: mean +- SE over test pools."""
    out = []
    for (v, r), g in df.groupby(["variant", "readout"]):
        if g["method"].iloc[0] in LEARNED and len(g) > 1:
            m, se, n, kind = g.return_mean.mean(), g.return_mean.std(ddof=1) / np.sqrt(len(g)), len(g), "seeds"
        else:
            m, se, n, kind = g.return_mean.iloc[0], g.return_se_pools.iloc[0], len(g), "pools"
        out.append({"variant": v, "readout": r, "return": m, "se": se, "n_runs": n, "se_over": kind})
    return pd.DataFrame(out).sort_values(["readout", "return"], ascending=[True, False]).reset_index(drop=True)


if __name__ == "__main__":
    import sys

    print(table_core(collect(sys.argv[1] if len(sys.argv) > 1 else "results")).to_string())


def pool_returns(paths) -> pd.Series:
    """Per-pool return averaged over runs (seeds); test split only."""
    per = []
    for p in paths:
        e = pd.read_csv(Path(p) / "eval_episodes.csv")
        e = e[e.split == "test"]
        per.append(e.groupby(["pool_seed", "w_task"], dropna=False).reward.sum())
    return pd.concat(per, axis=1).mean(axis=1)


def paired_table(results_root="results", exp="core_both", baselines="configs/baselines.json",
                 n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Every variant against the validation-chosen best rule, paired over the same test pools.

    Columns: mean return, SE over seeds (learned) or pools (fixed), paired difference vs best rule with a
    bootstrap 95% CI over pools, and enrichment over random."""
    base = json.loads(Path(baselines).read_text())
    df = collect(results_root)
    df = df[df.exp.isin([exp] if isinstance(exp, str) else list(exp))]
    rng = np.random.default_rng(seed)
    out = []
    for r, g in df.groupby("readout"):
        ref = pool_returns(g[g.variant == base["best_rule"][r]].path)
        rand = pool_returns(g[g.variant == base["random"]].path).mean()
        for v, gv in g.groupby("variant"):
            pr = pool_returns(gv.path)
            d = (pr - ref.reindex(pr.index)).values
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
            learned = gv.method.iloc[0] in LEARNED and len(gv) > 1
            se = gv.return_mean.std(ddof=1) / np.sqrt(len(gv)) if learned else pr.std(ddof=1) / np.sqrt(len(pr))
            out.append({"readout": r, "variant": v, "return": pr.mean(), "se": se, "se_over": "seeds" if learned else "pools",
                        "n_runs": len(gv), "diff_vs_best": d.mean(), "ci_lo": np.percentile(bs, 2.5),
                        "ci_hi": np.percentile(bs, 97.5), "enrichment": pr.mean() / rand})
    return pd.DataFrame(out).sort_values(["readout", "return"], ascending=[True, False]).reset_index(drop=True)

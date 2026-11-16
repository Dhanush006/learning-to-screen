"""Read every results/**/summary.json and tabulate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LEARNED = {"tabq", "sarsa", "dqn", "ppo", "a2c", "sac", "bc", "bc_ppo"}  # matched on `method`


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

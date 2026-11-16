#!/usr/bin/env python3
"""Rank hyperparameter settings of one sweep by mean VALIDATION return (test pools are never used to choose).

python scripts/hparam_table.py hparam_dqn agent.lr,agent.target_every,agent.double
Writes report/hparams_<exp>.md with every value tried and the selected setting.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(exp: str, keys: list[str], root: str = "results") -> pd.DataFrame:
    rows = []
    for p in Path(root, exp).rglob("summary.json"):
        s, c = json.loads(p.read_text()), json.loads((p.parent / "config.json").read_text())
        if "val" not in s:
            continue
        row = {}
        for k in keys:
            d = c
            for part in k.split("."):
                d = d[part]
            row[k.split(".")[-1]] = d
        row.update(seed=s["seed"], val=s["val"]["return_mean"])
        rows.append(row)
    df = pd.DataFrame(rows)
    names = [k.split(".")[-1] for k in keys]
    g = df.groupby(names).val.agg(["mean", "std", "count"]).reset_index().sort_values("mean", ascending=False)
    g["se"] = g["std"] / np.sqrt(g["count"])
    g["selected"] = ""
    g.iloc[0, g.columns.get_loc("selected")] = "<-- chosen"
    out = Path("report")
    out.mkdir(exist_ok=True)
    md = (f"## {exp}\n\nRule: highest mean validation return (validation pools 20000+i drawn from training genes; "
          f"{int(g['count'].iloc[0])} seeds per setting). {len(g)} settings tried.\n\n"
          + g[names + ["mean", "se", "count", "selected"]].round(4).to_markdown(index=False) + "\n")
    (out / f"hparams_{exp}.md").write_text(md)
    print(md)
    return g


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","))

#!/usr/bin/env python3
"""R003 impact table: same-budget yield and an illustrative symbolic cost per expected hit, from the saved TC2 table.

Source: report/tc2/tables/il2_methods.csv (500 matched IL-2 test campaigns; learned methods averaged over 5 seeds).
Total hits include the common initial random batch of 32. Every method uses 352 assays.
Assay-only linear cost model: campaign cost C = 352 c, so cost per expected discovered hit = C / E[H] = 352 c / E[H]
(ratio of means). These are descriptive derived ratios, not measured savings and not significance tests.

python scripts/tc2_impact.py   ->  report/tc2/tables/il2_impact.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ASSAYS = 352


def main():
    m = pd.read_csv(ROOT / "report/tc2/tables/il2_methods.csv").set_index("method")
    rows = []
    rand = m.loc["random", "total_hits"]
    for key, label in (("random", "Random selection"), ("schedule", "Schedule (random x2, then UCB beta=1)"),
                       ("warm_full", "Schedule-initialised A2C (warm full)")):
        h = m.loc[key, "total_hits"]
        cost = ASSAYS / h
        rows.append({"method": key, "label": label, "assays": ASSAYS, "total_hits": h,
                     "incremental_hits": m.loc[key, "incremental_hits"], "pool_hits": m.loc[key, "pool_hits"],
                     "recall_total": h / m.loc[key, "pool_hits"], "yield_ratio_vs_random": h / rand,
                     "assay_only_cost_per_hit_c": cost, "cost_per_hit_reduction_vs_random": 1 - cost / (ASSAYS / rand)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "report/tc2/tables/il2_impact.csv", index=False)
    print(out.drop(columns="label").to_string(index=False))


if __name__ == "__main__":
    main()

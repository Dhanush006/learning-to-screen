#!/usr/bin/env python3
"""R017 practical-gain analysis: an optimistic but transparent worked scenario from the accepted evaluation logs.

No training. Inputs (all accepted earlier):
  TC2 (primary): report/tc2/tables/il2_methods.csv, il2_contrasts.csv, il2_discovery_curve.csv and the per-campaign
                 logs results/tc2_gpu/final/il2/{schedule,warm_full,random}/seed*/eval_episodes.csv
  TC4 (corroboration): report/tc4/tables/il2_methods.csv, il2_contrasts.csv and the per-campaign logs
                 results/tc4/final/{schedule,a2c_onestep}/seed*/eval_episodes.csv
All comparisons use the same 500 IL-2 test campaigns (pool seeds 5000-5499) within each cycle.

Definitions
  Total hits H: benchmark hits found after 352 assays, initial random batch of 32 included.
  Campaign spend S = 352 * c, with c a HYPOTHETICAL cost per assay ($10, $50, $100). Same S for every method.
  Cost per expected hit = S / mean(H) (ratio of means).
  Break-even controller cost K: the largest extra cost per campaign (compute, software, staff) for which RL keeps the
    schedule's cost per expected hit: (S + K) / H_rl = S / H_sched  =>  K = S * (H_rl - H_sched) / H_sched.
    Evaluated at the observed RL gain, at zero gain, at the upper 95% limit (favourable scenario, not an expected
    outcome) and at the lower 95% limit (downside allowed by the interval; negative K means RL costs more per hit
    even if the controller is free).
  Checkpoint k = after k sequential batches of 32 (k = 1 is the initial random batch), i.e. 32k assays.
  First crossing of a mean curve at target T: the smallest observed checkpoint k at which the mean cumulative hits
    (over the 500 campaigns, and over seeds for learned methods) is >= T. No interpolation between checkpoints.
  Calendar illustration: batch gap x d working days per sequential batch, d in {1, 2} (hypothetical).

python scripts/practical_gain.py  ->  report/practical/{cost_scenarios,early_targets,early_gaps,checkpoint_diffs}.csv + inputs.json
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from l2s import tc1_stats as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report/practical"
ASSAYS, BATCH = 352, 32
COSTS = (10.0, 50.0, 100.0)
TARGETS = (5.0, 10.0, 20.0, 30.0)
DAYS = (1, 2)


def runs(base: Path, name: str):
    return sorted(glob.glob(str(base / name / "seed*")), key=lambda p: int(p.rsplit("seed", 1)[1]))


def cum_matrix(paths, t: int) -> pd.DataFrame:
    """Rows = seeds, columns = test pools: cumulative total hits after checkpoint t + 1 (t = env round index)."""
    rows = []
    for p in paths:
        e = pd.read_csv(Path(p) / "eval_episodes.csv")
        e = e[(e.split == "test") & (e.t == t)]
        rows.append((e.cum_found_il2 * e.n_hits_il2).groupby(e.pool_seed).mean())
    return pd.DataFrame(rows)


def mean_curve(paths) -> np.ndarray:
    return np.array([cum_matrix(paths, t).values.mean() for t in range(ASSAYS // BATCH)])


def first_crossing(curve: np.ndarray, target: float):
    idx = np.nonzero(curve >= target)[0]
    return int(idx[0]) + 1 if len(idx) else None


def contrast_row(path: Path, label: str) -> dict:
    c = pd.read_csv(path)
    c = c[c.contrast == label]
    if "metric" in c:
        c = c[c.metric == "incremental_hits"]
    r = c.iloc[0]
    return {"estimate": float(r.estimate), "ci_lo": float(r.ci_lo), "ci_hi": float(r.ci_hi)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tc2m = pd.read_csv(ROOT / "report/tc2/tables/il2_methods.csv").set_index("method")
    tc4m = pd.read_csv(ROOT / "report/tc4/tables/il2_methods.csv").set_index("method")
    H = {"random": tc2m.loc["random", "total_hits"], "schedule": tc2m.loc["schedule", "total_hits"],
         "a2c": tc2m.loc["warm_full", "total_hits"]}
    H4 = {"schedule": tc4m.loc["schedule", "total_hits"], "a2c": tc4m.loc["a2c_onestep", "total_hits"]}
    # Incremental and total hit differences are equal: the initial batch is common to every method on a pool.
    rl2 = contrast_row(ROOT / "report/tc2/tables/il2_contrasts.csv", "warm_full - schedule")
    gv = contrast_row(ROOT / "report/tc2/tables/il2_contrasts.csv", "schedule - random")
    rl4 = contrast_row(ROOT / "report/tc4/tables/il2_contrasts.csv", "A0 - schedule")
    inputs = {"assays": ASSAYS, "H_random_tc2": H["random"], "H_schedule_tc2": H["schedule"], "H_a2c_tc2": H["a2c"],
              "H_schedule_tc4": H4["schedule"], "H_a2c_tc4": H4["a2c"], "rl_gain_tc2": rl2, "guided_gain_tc2": gv,
              "rl_gain_tc4": rl4}

    # ---- cost scenarios -------------------------------------------------------------------------------------------
    rows = []
    for c in COSTS:
        S = ASSAYS * c
        base = {"assay_cost": c, "campaign_spend": S}
        rows.append({**base, "cycle": "TC2", "item": "cost per expected hit: random", "value": S / H["random"]})
        rows.append({**base, "cycle": "TC2", "item": "cost per expected hit: schedule", "value": S / H["schedule"]})
        rows.append({**base, "cycle": "TC2", "item": "cost per expected hit: A2C warm full", "value": S / H["a2c"]})
        rows.append({**base, "cycle": "TC2", "item": "break-even extra cost: schedule vs random (observed gain)",
                     "value": S * (H["schedule"] - H["random"]) / H["random"]})
        for cyc, d, hs in (("TC2", rl2, H["schedule"]), ("TC4", rl4, H4["schedule"])):
            for case, g in (("observed gain", d["estimate"]), ("zero gain", 0.0),
                            ("upper 95% limit (favourable scenario)", d["ci_hi"]),
                            ("lower 95% limit (downside)", d["ci_lo"])):
                rows.append({**base, "cycle": cyc, "item": f"break-even controller cost: RL vs schedule, {case}",
                             "gain_hits": g, "value": S * g / hs})
    cost = pd.DataFrame(rows)
    cost.to_csv(OUT / "cost_scenarios.csv", index=False)

    # ---- early availability ---------------------------------------------------------------------------------------
    tc2 = ROOT / "results/tc2_gpu/final/il2"
    tc4 = ROOT / "results/tc4/final"
    curves = {("TC2", "random"): mean_curve(runs(tc2, "random")),
              ("TC2", "schedule"): mean_curve(runs(tc2, "schedule")),
              ("TC2", "A2C warm full"): mean_curve(runs(tc2, "warm_full")),
              ("TC4", "schedule"): mean_curve([tc4 / "schedule"]),
              ("TC4", "A2C one-step (A0)"): mean_curve(runs(tc4, "a2c_onestep"))}
    # Consistency with the accepted TC2 curve table.
    ref = pd.read_csv(ROOT / "report/tc2/tables/il2_discovery_curve.csv")
    for key, name in ((("TC2", "random"), "random"), (("TC2", "schedule"), "schedule"),
                      (("TC2", "A2C warm full"), "warm_full")):
        r = ref[ref.method == name].sort_values("assays").mean_total_discoveries.values
        assert np.allclose(r, curves[key], atol=1e-6), name
    erow = []
    for T in TARGETS:
        for (cyc, m), cv in curves.items():
            k = first_crossing(cv, T)
            erow.append({"cycle": cyc, "method": m, "target_hits": T, "first_crossing_batch": k,
                         "first_crossing_assays": None if k is None else k * BATCH,
                         "mean_hits_at_crossing": None if k is None else cv[k - 1]})
    early = pd.DataFrame(erow)
    gaps = []
    for T in TARGETS:
        for cyc, a, b in (("TC2", "A2C warm full", "schedule"), ("TC4", "A2C one-step (A0)", "schedule"),
                          ("TC2", "schedule", "random")):
            ka = early[(early.cycle == cyc) & (early.method == a) & (early.target_hits == T)].first_crossing_batch.iloc[0]
            kb = early[(early.cycle == cyc) & (early.method == b) & (early.target_hits == T)].first_crossing_batch.iloc[0]
            ok = pd.notna(ka) and pd.notna(kb)            # a curve that never reaches T has no crossing
            g = {"cycle": cyc, "comparison": f"{a} vs {b}", "target_hits": T,
                 "batch_gap": int(kb - ka) if ok else None}
            for d in DAYS:
                g[f"days_earlier_at_{d}_day_per_batch"] = int(kb - ka) * d if ok else None
            gaps.append(g)
    early.to_csv(OUT / "early_targets.csv", index=False)
    pd.DataFrame(gaps).to_csv(OUT / "early_gaps.csv", index=False)

    # ---- checkpoint differences with the crossed bootstrap (4,000 draws, seed 0) ---------------------------------
    crow = []
    for cyc, lab, A, B, paired in (
            ("TC2", "A2C warm full - schedule", runs(tc2, "warm_full"), runs(tc2, "schedule"), False),
            ("TC2", "schedule - random", runs(tc2, "schedule"), runs(tc2, "random"), False),
            ("TC4", "A2C one-step (A0) - schedule", runs(tc4, "a2c_onestep"), [tc4 / "schedule"], False)):
        for t in range(ASSAYS // BATCH):
            d = st.crossed_diff(cum_matrix(A, t), cum_matrix(B, t), n_boot=4000, seed=0, paired_seeds=paired)
            crow.append({"cycle": cyc, "comparison": lab,
                         "batch": t + 1, "assays": (t + 1) * BATCH, "a_mean": d["a_mean"], "b_mean": d["b_mean"],
                         "diff": d["diff"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"]})
    pd.DataFrame(crow).to_csv(OUT / "checkpoint_diffs.csv", index=False)

    # ---- worked arithmetic check (c = $50) -------------------------------------------------------------------------
    S = ASSAYS * 50.0
    check = {"spend": S, "cost_per_hit_random": S / H["random"], "cost_per_hit_schedule": S / H["schedule"],
             "cost_per_hit_a2c": S / H["a2c"], "break_even_observed": S * rl2["estimate"] / H["schedule"],
             "recheck_cost_per_hit_a2c_with_K": (S + S * rl2["estimate"] / H["schedule"]) / H["a2c"]}
    inputs["worked_check_c50"] = check
    (OUT / "inputs.json").write_text(json.dumps(inputs, indent=2))
    pd.set_option("display.width", 200)
    print(cost[cost.assay_cost == 50].to_string(index=False))
    print(pd.DataFrame(gaps).to_string(index=False))
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()

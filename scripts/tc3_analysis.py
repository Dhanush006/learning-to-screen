#!/usr/bin/env python3
"""TC3 Stage B analysis (frozen contrasts: report/tc3/plan.md sections 8 and 10.2). Reads results/tc3/ only.

IL-2 test, 500 pools (seeds 5000-5499), greedy frozen policies. Primary metric: incremental hits (hits found after the
common initial random batch of 32). Practical margin +-2 hits (TC2).
- Co-primary (learned vs learned, seeds paired by index, pools paired, crossed bootstrap 4,000, seed 0,
  paired_seeds=True): C3 - C2 (gru_rich - gru_summary: adding richer observations to a recurrent policy) and
  C2 - C1 (gru_summary - ff_summary: recurrent history vs feedforward summary). No multiplicity adjustment.
- Secondary: each Ck - original schedule and each Ck - selected schedule (pools paired; only learned seeds resampled,
  paired_seeds=False). Secondary, unadjusted: the same contrasts on normalised discovery-curve AUC.
Missing runs are reported, never imputed; a contrast is computed only on seeds present for both arms.

python scripts/tc3_analysis.py      ->  report/tc3/tables/*.csv, report/tc3/figures/fig_tc3_contrasts.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from l2s import tc1_stats as st  # noqa: E402
from l2s import tc3_ledger as L  # noqa: E402

RES = ROOT / "results/tc3"
TAB, FIG = ROOT / "report/tc3/tables", ROOT / "report/tc3/figures"
CONDS = {"ff_summary": "C1", "gru_summary": "C2", "gru_rich": "C3"}
SEEDS = (0, 1, 2)
MARGIN = 2.0
ASSAYS = 352


def interpret(lo, hi):
    out = []
    if lo > 0:
        out.append("lower bound > 0: positive difference in this setting")
    if hi < 0:
        out.append("upper bound < 0: negative difference in this setting")
    if lo >= MARGIN:
        out.append("lower bound >= 2: at least the prespecified useful gain")
    if hi < MARGIN:
        out.append("upper bound < 2: excludes a gain of 2 or more hits")
    if -MARGIN <= lo and hi <= MARGIN:
        out.append("inside [-2, 2]: practical equivalence within the margin")
    return "; ".join(out) or "inconclusive: interval leaves differences of practical size possible"


def run_dirs(cond, seeds=SEEDS):
    return {s: RES / "final" / cond / f"seed{s}" for s in seeds if (RES / "final" / cond / f"seed{s}" /
                                                                   "eval_episodes.csv").exists()}


def single(name):
    d = RES / "final" / name
    return d if (d / "eval_episodes.csv").exists() else None


def contrast(label, kind, a_dirs, b_dirs, paired, metric):
    if paired:
        common = sorted(set(a_dirs) & set(b_dirs))
        a_list, b_list = [a_dirs[s] for s in common], [b_dirs[s] for s in common]
    else:
        a_list, b_list = [a_dirs[s] for s in sorted(a_dirs)], b_dirs
    if not a_list or not b_list:
        return {"contrast": label, "kind": kind, "metric": metric, "status": "NOT COMPUTED: missing runs"}
    A, B = st.matrix(a_list, "test", metric), st.matrix(b_list, "test", metric)
    d = st.crossed_diff(A, B, n_boot=4000, seed=0, paired_seeds=paired)
    row = {"contrast": label, "kind": kind, "metric": metric, "status": "computed", "estimate": d["diff"],
           "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"], "a_mean": d["a_mean"], "b_mean": d["b_mean"],
           "n_pools": d["n_pools"], "seeds_a": d["seeds_a"], "seeds_b": d["seeds_b"], "paired_seeds": paired,
           "per_seed": json.dumps([round(x, 4) for x in d["per_seed_diff"]]) if d["per_seed_diff"] else ""}
    if metric == "incremental_hits":
        row["interpretation"] = interpret(d["ci_lo"], d["ci_hi"])
    return row


def method_rows(name, dirs):
    rows = []
    for s, p in dirs.items():
        sm = json.loads((p / "summary.json").read_text())
        # AUC: the frozen secondary definition used by the contrasts (tc1_stats.per_pool, normalised trapezoidal area
        # under total-hit recall), not summary.json's "auc" (evaluation.py, curve mean), so rows and contrasts agree.
        # Hit columns also come from the episode logs (summary.json stores float32 means), so differences of the method
        # means reproduce the contrast estimates exactly.
        rows.append({"method": name, "seed": s,
                     "incremental_hits": float(st.per_pool(p, "test", "incremental_hits").mean()),
                     "total_hits": float(st.per_pool(p, "test", "total_hits").mean()), "pool_hits": sm["pool_hits_mean"],
                     "auc": float(st.per_pool(p, "test", "auc").mean()), "n_pools": sm["n_pools"]})
    return rows


def ledger_summary():
    path = RES / "ledger.csv"
    if not path.exists():
        return {}
    s = L.state(path)
    by_kind = {}
    for (i, n), a in s["attempts"].items():
        k = by_kind.setdefault(a["kind"], {"attempts": 0, "reserved": 0, "actual": 0, "done": 0, "not_done": []})
        k["attempts"] += 1
        k["reserved"] += a["reserved"]
        k["actual"] += a["actual"]
        if a["status"] == "done":
            k["done"] += 1
        else:
            k["not_done"].append(f"{i}#{n}:{a['status']}")
    # R008 caps, and the extensions Dhanush authorised after job 20590254 (configs/tc3/evals_cap.yaml, seed2_cap.yaml)
    return {"capped_campaigns_charged": s["campaigns"], "gpu_seconds_charged": s["seconds"],
            "cap_campaigns_original": 40000, "cap_gpu_seconds_original": 7200,
            "cap_campaigns_authorised_final": 44000, "cap_gpu_seconds_authorised_final": 8800,
            "by_kind": by_kind, "sessions": s["sessions"]}


def action_shares(dirs_by_method):
    """Greedy action share per decision round (descriptive). Actions: 0 random, 1-5 UCB beta 0/0.5/1/2/4, 6 k-means,
    7 local16; t = 0 is the common initial random batch (action -1) and is dropped."""
    rows = []
    for name, dirs in dirs_by_method.items():
        for s, p in dirs.items():
            df = pd.read_csv(p / "eval_episodes.csv")
            df = df[df.action >= 0]
            for t, g in df.groupby("t"):
                vc = g.action.value_counts(normalize=True)
                rows.append({"method": name, "seed": s, "t": int(t), **{f"a{a}": float(vc.get(a, 0.0)) for a in range(8)}})
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    C = {k: run_dirs(k) for k in CONDS}
    sched, sel = single("schedule"), single("selected_schedule")

    # completion matrix
    comp = [{"item": f"{k} seed{s}", "trained": (RES / "train" / k / f"seed{s}" / "policy.pt").exists(),
             "test_evaluated": s in C[k]} for k in CONDS for s in SEEDS]
    comp += [{"item": n, "trained": None, "test_evaluated": d is not None} for n, d in
             (("schedule", sched), ("selected_schedule", sel))]
    comp += [{"item": "clone_build", "trained": (RES / "clone/recovery.json").exists(), "test_evaluated": None},
             {"item": "learnability", "trained": (RES / "learnability/summary.json").exists(), "test_evaluated": None},
             {"item": "schedule_selection", "trained": (RES / "sched_search/selected.json").exists(),
              "test_evaluated": None}]
    pd.DataFrame(comp).to_csv(TAB / "completion.csv", index=False)

    # methods table
    rows = []
    for k in CONDS:
        rows += method_rows(k, C[k])
    for n, d in (("schedule", sched), ("selected_schedule", sel)):
        if d is not None:
            rows += method_rows(n, {0: d})
    per = pd.DataFrame(rows)
    per.to_csv(TAB / "il2_per_seed.csv", index=False)
    if len(per):
        meth = per.groupby("method", sort=False).agg(n_runs=("seed", "size"), incremental_hits=("incremental_hits", "mean"),
                                                     incremental_hits_sd_seeds=("incremental_hits", "std"),
                                                     total_hits=("total_hits", "mean"), pool_hits=("pool_hits", "mean"),
                                                     auc=("auc", "mean")).reset_index()
        meth["yield_per_100_assays"] = 100 * meth.total_hits / ASSAYS
        meth["assay_only_cost_per_hit_c"] = ASSAYS / meth.total_hits
        meth.to_csv(TAB / "il2_methods.csv", index=False)
        print(meth.round(3).to_string(index=False))

    # contrasts
    out = []
    for metric in ("incremental_hits", "auc"):
        kp = "co-primary" if metric == "incremental_hits" else "secondary, unadjusted (AUC)"
        out.append(contrast("C3 - C2 (gru_rich - gru_summary)", kp, C["gru_rich"], C["gru_summary"], True, metric))
        out.append(contrast("C2 - C1 (gru_summary - ff_summary)", kp, C["gru_summary"], C["ff_summary"], True, metric))
        ks = "secondary" if metric == "incremental_hits" else "secondary, unadjusted (AUC)"
        for k, c in CONDS.items():
            for n, d in (("original schedule", sched), ("selected schedule", sel)):
                out.append(contrast(f"{c} ({k}) - {n}", ks, C[k], [d] if d else [], False, metric))
    cdf = pd.DataFrame(out)
    cdf.to_csv(TAB / "il2_contrasts.csv", index=False)
    show = [c for c in ("contrast", "metric", "estimate", "ci_lo", "ci_hi", "per_seed", "interpretation", "status")
            if c in cdf]
    print(cdf[show].round(4).to_string(index=False))

    # schedule search, clone recovery, learnability (read-only summaries)
    if (RES / "sched_search/selected.json").exists():
        s = json.loads((RES / "sched_search/selected.json").read_text())
        pd.DataFrame(s["grid"]).to_csv(TAB / "schedule_search_val.csv", index=False)
        print("selected schedule:", s["selected"])
    if (RES / "clone/recovery.json").exists():
        r = json.loads((RES / "clone/recovery.json").read_text())
        pd.DataFrame([{"condition": k, **{x: v[x] for x in ("agreement_all", "identical_genes", "max_return_diff",
                                                             "actor", "critic")}} for k, v in r["conditions"].items()]
                     ).to_csv(TAB / "clone_recovery.csv", index=False)
    if (RES / "learnability/summary.json").exists():
        r = json.loads((RES / "learnability/summary.json").read_text())["results"]
        pd.DataFrame([{"predictor": k, "mean_gain_vs_fixed": v["mean_gain_vs_fixed"], "ci_lo": v["ci95"][0],
                       "ci_hi": v["ci95"][1]} for k, v in r.items()]).to_csv(TAB / "learnability.csv", index=False)
    sh = action_shares({**C, **{n: {0: d} for n, d in (("schedule", sched), ("selected_schedule", sel)) if d}})
    if len(sh):
        sh.to_csv(TAB / "action_shares.csv", index=False)
        agg = sh.groupby(["method", "t"])[["a0", "a3"]].mean().unstack("t").round(3)
        print("share of random (a0) and UCB beta=1 (a3) by round, mean over seeds:\n", agg.to_string())
    lg = ledger_summary()
    (TAB / "compute_usage.json").write_text(json.dumps(lg, indent=2))
    print("ledger:", {k: v for k, v in lg.items() if k != "sessions"})

    # figure: incremental-hit contrasts with 95% CIs
    f = cdf[(cdf.metric == "incremental_hits") & (cdf.status == "computed")]
    if len(f):
        fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(f) + 1.2))
        y = np.arange(len(f))[::-1]
        ax.errorbar(f.estimate, y, xerr=[f.estimate - f.ci_lo, f.ci_hi - f.estimate], fmt="o", capsize=3)
        for x in (-MARGIN, 0, MARGIN):
            ax.axvline(x, color="grey", lw=0.8, ls="-" if x == 0 else ":")
        ax.set_yticks(y)
        ax.set_yticklabels(f.contrast, fontsize=7)
        ax.set_xlabel("difference in incremental hits per campaign (95% CI)")
        ax.set_title("TC3 IL-2 test, 500 campaigns; dotted lines = +-2-hit margin", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "fig_tc3_contrasts.pdf", metadata={"CreationDate": None})   # byte-identical reruns


if __name__ == "__main__":
    main()

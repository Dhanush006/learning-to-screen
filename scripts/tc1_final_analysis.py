#!/usr/bin/env python3
"""TC1 closure analysis: consolidated results table and the decisive figures, from saved run files only.

python scripts/tc1_final_analysis.py      # writes report/tc1/results_final.csv, report/tc1/figures/*.pdf
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import tc1_stats as st  # noqa: E402

ROOT = Path("results/tc1_gpu")
OUT = Path("report/tc1")
FIG = OUT / "figures"
LABEL = {"rule-0": "random", "rule-2": "best rule (UCB β=0.5)", "rule-5": "best rule (UCB β=4)", "rule-3": "UCB β=1",
         "schedule": "schedule (random×2, then UCB)", "bandit_proxy": "Thompson bandit (proxy)",
         "dqn_full": "DQN full state γ=1", "dqn_round": "DQN round-only", "dqn_myopic": "DQN myopic γ=0"}
SPLITS = [("test", "il2", "IL-2 test"), ("test", "ifng", "IFN-γ test"), ("tau", "tau", "tau screen (reserved)"),
          ("sars", "sars", "SARS-CoV-2 screen (reserved)")]
BEST_RULE = {"il2": "rule-2", "ifng": "rule-5", "tau": "rule-2", "sars": "rule-2"}


def runs(group, method, readout):
    return sorted(glob.glob(str(ROOT / "final" / group / method / readout / "seed*")))


def summary_metrics(paths):
    S = [json.loads((Path(p) / "summary.json").read_text()) for p in paths]
    k = ("incremental_hits_mean", "total_hits_mean", "total_recall_mean", "precision_all_assays", "auc",
         "pool_hits_mean")
    out = {m: float(np.mean([s[m] for s in S])) for m in k}
    out["train_time_s"] = float(np.mean([s.get("train_time_s", 0.0) for s in S]))
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, r, name in SPLITS:
        methods = [m for m in LABEL if runs(group, m, r)]
        if "schedule" not in methods:
            continue
        sched = st.matrix(runs(group, "schedule", r), "test")
        best = st.matrix(runs(group, BEST_RULE[r], r), "test") if runs(group, BEST_RULE[r], r) else None
        for m in methods:
            ps = runs(group, m, r)
            A = st.matrix(ps, "test")
            ds = st.crossed_diff(A, sched)
            row = {"evaluation": name, "method": LABEL[m], "variant": m, "n_runs": len(ps), "n_pools": A.shape[1],
                   **summary_metrics(ps), "diff_vs_schedule": ds["diff"], "ci_lo_vs_schedule": ds["ci_lo"],
                   "ci_hi_vs_schedule": ds["ci_hi"],
                   "per_seed_diff_vs_schedule": ds["per_seed_diff"]}
            if best is not None:
                db = st.crossed_diff(A, best)
                row.update(diff_vs_best_rule=db["diff"], ci_lo_vs_best_rule=db["ci_lo"], ci_hi_vs_best_rule=db["ci_hi"])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_final.csv", index=False)
    cols = ["evaluation", "method", "n_runs", "incremental_hits_mean", "total_hits_mean", "total_recall_mean",
            "precision_all_assays", "diff_vs_schedule", "ci_lo_vs_schedule", "ci_hi_vs_schedule"]
    print(df[cols].round(3).to_string(index=False))

    # figure 1: final assessment, difference vs the deployable schedule
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(4.2 * len(SPLITS), 3.8), sharey=False)
    for ax, (_, _, name) in zip(axes, SPLITS):
        t = df[(df.evaluation == name) & (~df.variant.isin(["schedule", "rule-0"]))]  # random is far off-scale; see table
        y = np.arange(len(t))
        lrn = t.variant.str.startswith("dqn").values
        ax.errorbar(t.diff_vs_schedule, y, xerr=[t.diff_vs_schedule - t.ci_lo_vs_schedule,
                                                 t.ci_hi_vs_schedule - t.diff_vs_schedule], fmt="none", ecolor="#888")
        ax.scatter(t.diff_vs_schedule, y, c=np.where(lrn, "#1f5fbf", "#555"), zorder=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y, t.method, fontsize=7)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("hits vs schedule (95% CI)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_final_vs_schedule.pdf", bbox_inches="tight")
    plt.close(fig)

    # figure 2: stage 1 predictor gains (validation)
    pd_rows = []
    for rule in ("rule-3", "rule-1"):
        for r in ("il2", "ifng"):
            base = glob.glob(f"results/tc1_gpu/pred/{rule}@ridge/{r}/seed0")
            if not base:
                continue
            B = st.matrix(base, "val")
            for n in ("knn16", "knn64", "hybrid16", "hybrid64"):
                d = st.crossed_diff(st.matrix([f"results/tc1_gpu/pred/{rule}@{n}/{r}/seed0"], "val"), B)
                pd_rows.append({"rule": "UCB β=1" if rule == "rule-3" else "greedy", "readout": r, "predictor": n, **d})
    pdf = pd.DataFrame(pd_rows)
    pdf.drop(columns=["per_seed_diff"]).to_csv(OUT / "predictor_campaigns.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    for ax, r in zip(axes, ("il2", "ifng")):
        t = pdf[pdf.readout == r]
        lab = t.predictor + " / " + t.rule
        y = np.arange(len(t))
        ax.errorbar(t["diff"], y, xerr=[t["diff"] - t.ci_lo, t.ci_hi - t["diff"]], fmt="o", color="#1f5fbf")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y, lab, fontsize=7)
        ax.set_title(("IL-2" if r == "il2" else "IFN-γ") + " (validation)", fontsize=9)
        ax.set_xlabel("extra hits vs ridge, same acquisition", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_predictors.pdf", bbox_inches="tight")
    plt.close(fig)

    # figure 3: acquisition curves on IL-2 test pools
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for m in ("rule-0", "rule-2", "schedule", "dqn_full", "dqn_myopic"):
        ps = runs("test", m, "il2")
        if not ps:
            continue
        C = []
        for p in ps:
            e = pd.read_csv(Path(p) / "eval_episodes.csv")
            C.append(e.groupby("t").cum_found_il2.mean().values)
        C = np.array(C)
        x = 32 * (np.arange(C.shape[1]) + 1)
        ax.plot(x, C.mean(0), label=LABEL[m], lw=2 if m.startswith("dqn") or m == "schedule" else 1.2)
    ax.set_xlabel("assays (genes tested, including the 32 initial)")
    ax.set_ylabel("fraction of all hits found")
    ax.set_title("IL-2 test pools")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_curves_il2_test.pdf", bbox_inches="tight")
    plt.close(fig)
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()

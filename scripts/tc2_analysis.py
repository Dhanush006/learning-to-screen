#!/usr/bin/env python3
"""TC2 analysis (frozen in report/tc2/plan.md): tables and figures from saved runs only.

python scripts/tc2_analysis.py      # writes report/tc2/tables/*.csv and report/tc2/figures/*.pdf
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

FIN, MAIN = Path("results/tc2_gpu/final"), Path("results/tc2_gpu/main")
TAB, FIG = Path("report/tc2/tables"), Path("report/tc2/figures")
CONDS = ["scratch_full", "warm_full", "warm_clock", "warm_myopic"]
MARGIN = 2.0
NAMES = ["random", "ucb0", "ucb0.5", "ucb1", "ucb2", "ucb4", "kmeans", "local16"]


def runs(screen, name):
    return sorted(glob.glob(str(FIN / screen / name / "seed*")), key=lambda p: int(p.rsplit("seed", 1)[1]))


def mat(screen, name):
    return st.matrix(runs(screen, name), "test", "incremental_hits")


def metrics(paths):
    """Per-run metrics with explicit denominators (352 assays incl. the initial 32; recall over pool hits)."""
    rows = []
    for p in paths:
        e = pd.read_csv(Path(p) / "eval_episodes.csv")
        cf = [c for c in e.columns if c.startswith("cum_found_")][0]
        r = cf[len("cum_found_"):]
        curve = e.groupby("t")[cf].mean().values                       # mean total recall after 32*(t+1) assays
        assays = 32 * (np.arange(len(curve)) + 1)
        last, first = e[e.t == e.t.max()], e[e.t == 0]
        tot = (last[cf] * last[f"n_hits_{r}"]).values
        inc = tot - (first[cf] * first[f"n_hits_{r}"]).values
        rows.append({"seed": int(p.rsplit("seed", 1)[1]), "incremental_hits": inc.mean(), "total_hits": tot.mean(),
                     "pool_hits": last[f"n_hits_{r}"].mean(), "recall": last[cf].mean(),
                     "precision_per_assay": (tot / assays[-1]).mean(), "assays": int(assays[-1]),
                     "auc_recall": float(np.trapezoid(curve, assays) / (assays[-1] - assays[0])), "curve": curve})
    return rows


def interpret(lo, hi):
    out = []
    if lo > 0:
        out.append("lower bound > 0: positive difference in this setting")
    if lo >= MARGIN:
        out.append("lower bound >= 2: at least the prespecified useful gain")
    if hi < MARGIN:
        out.append("upper bound < 2: excludes a gain of 2 or more hits")
    if -MARGIN <= lo and hi <= MARGIN:
        out.append("inside [-2, 2]: practical equivalence within the margin")
    return "; ".join(out) or "inconclusive: interval leaves differences of practical size possible"


def contrast(label, A, B, paired, kind):
    d = st.crossed_diff(A, B, n_boot=4000, paired_seeds=paired)
    return {"contrast": label, "kind": kind, "estimate": d["diff"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"],
            "a_mean": d["a_mean"], "b_mean": d["b_mean"], "n_pools": d["n_pools"], "seeds_a": d["seeds_a"],
            "seeds_b": d["seeds_b"], "paired_seeds": paired, "per_seed": d["per_seed_diff"],
            "interpretation": interpret(d["ci_lo"], d["ci_hi"])}


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    # ---- IL-2 test (500 pools): methods, metrics, contrasts ------------------------------------------------------
    M = {n: mat("il2", n) for n in ["schedule", "random", "clone"] + CONDS}
    rows, per_seed = [], []
    for n in M:
        mm = metrics(runs("il2", n))
        for r in mm:
            per_seed.append({"method": n, **{k: v for k, v in r.items() if k != "curve"}})
        rows.append({"method": n, "n_runs": len(mm), **{k: float(np.mean([r[k] for r in mm])) for k in
                     ("incremental_hits", "total_hits", "pool_hits", "recall", "precision_per_assay", "auc_recall")}})
    pd.DataFrame(rows).to_csv(TAB / "il2_methods.csv", index=False)
    pd.DataFrame(per_seed).to_csv(TAB / "il2_per_seed.csv", index=False)
    C = [contrast("warm_full - schedule", M["warm_full"], M["schedule"], False, "PRIMARY")]
    C += [contrast("warm_full - clone", M["warm_full"], M["clone"], False, "secondary"),
          contrast("warm_full - scratch_full", M["warm_full"], M["scratch_full"], True, "secondary"),
          contrast("warm_full - warm_clock", M["warm_full"], M["warm_clock"], True, "secondary"),
          contrast("warm_full - warm_myopic", M["warm_full"], M["warm_myopic"], True, "secondary")]
    C += [contrast(f"{n} - random", M[n], M["random"], False, "secondary (end-to-end)") for n in
          ["schedule", "clone"] + CONDS]
    C += [contrast(f"{n} - schedule", M[n], M["schedule"], False, "secondary") for n in
          ["scratch_full", "warm_clock", "warm_myopic", "clone"]]
    cdf = pd.DataFrame(C)
    cdf.to_csv(TAB / "il2_contrasts.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(cdf[["contrast", "kind", "estimate", "ci_lo", "ci_hi", "interpretation"]].round(2).to_string(index=False))
    for c in C[:5]:
        print(c["contrast"], "per seed:", [round(x, 2) for x in c["per_seed"]] if c["per_seed"] else None)

    # ---- secondary: discovery-curve AUC (frozen definition; per-campaign; crossed bootstrap, 4,000, seed 0) ----
    S_auc, W_auc = st.matrix(runs("il2", "schedule"), "test", "auc"), st.matrix(runs("il2", "warm_full"), "test", "auc")
    d = st.crossed_diff(W_auc, S_auc, n_boot=4000, seed=0)
    hits_per_pool = float(np.mean([r["pool_hits"] for r in metrics(runs("il2", "schedule"))]))
    auc_row = {"contrast": "warm_full - schedule", "metric": "normalised AUC of total-hit recall, assays 32..352",
               "kind": "secondary, unadjusted, development data", "schedule_auc": d["b_mean"],
               "warm_full_auc": d["a_mean"], "estimate": d["diff"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"],
               "relative_increase_in_area": d["diff"] / d["b_mean"],
               "mean_excess_discoveries_over_range": d["diff"] * hits_per_pool, "pool_hits": hits_per_pool,
               "per_seed": d["per_seed_diff"], "n_pools": d["n_pools"], "seeds_warm_full": d["seeds_a"]}
    pd.DataFrame([auc_row]).to_csv(TAB / "il2_auc_contrast.csv", index=False)
    print("AUC:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in auc_row.items() if k != "per_seed"})
    # descriptive discovery-versus-assays curve (mean total discoveries; learned methods averaged over seeds)
    curve_rows = []
    for n in ("random", "schedule", "warm_full", "scratch_full", "warm_clock", "warm_myopic"):
        cs = []
        for p in runs("il2", n):
            e = pd.read_csv(Path(p) / "eval_episodes.csv")
            e = e[e.split == "test"]
            cs.append(e.assign(total=e.cum_found_il2 * e.n_hits_il2).groupby("t").total.mean().values)
        for t, v in enumerate(np.mean(cs, 0)):
            curve_rows.append({"method": n, "assays": 32 * (t + 1), "mean_total_discoveries": float(v),
                               "n_runs": len(cs)})
    cur = pd.DataFrame(curve_rows)
    cur.to_csv(TAB / "il2_discovery_curve.csv", index=False)
    print(cur[cur.assays == 96].round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for n, sty in (("random", ":"), ("schedule", "--"), ("warm_full", "-"), ("warm_clock", "-."), ("scratch_full", "-")):
        g = cur[cur.method == n]
        ax.plot(g.assays, g.mean_total_discoveries, sty, lw=2 if n == "warm_full" else 1.2, label=n)
    ax.set_xlabel("assays (genes measured, including the initial 32)")
    ax.set_ylabel("mean total hits discovered (of about 150)")
    ax.set_title("IL-2 test, 500 campaigns (descriptive)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_discovery_curve.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- transfer (200 pools): warm_full vs the SAME transferred IL-2 schedule -----------------------------------
    T = []
    for scr in ("ifng", "tau", "sars"):
        S, W, Rn = mat(scr, "schedule"), mat(scr, "warm_full"), mat(scr, "random")
        T.append({"screen": scr, **contrast("warm_full - IL-2 schedule", W, S, False, "transfer")})
        T.append({"screen": scr, **contrast("IL-2 schedule - random", S, Rn, False, "transfer")})
        if scr == "ifng":
            N = mat(scr, "schedule_native_ifng")
            T.append({"screen": scr, **contrast("warm_full - native IFN-g schedule (stronger reference)", W, N, False,
                                                "transfer")})
    tdf = pd.DataFrame(T)
    tdf.to_csv(TAB / "transfer_contrasts.csv", index=False)
    print(tdf[["screen", "contrast", "estimate", "ci_lo", "ci_hi", "a_mean", "b_mean"]].round(2).to_string(index=False))

    # ---- figures -------------------------------------------------------------------------------------------------
    rec = json.loads(Path("results/tc2_gpu/clone/recovery.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
    ax[0].bar(range(1, 11), rec["agreement_by_round"], color="#1f5fbf")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_xlabel("decision round")
    ax[0].set_title("greedy clone = schedule action (50 val. campaigns)", fontsize=9)
    ax[1].bar(range(1, 11), rec["teacher_prob_by_round"], color="#888")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("decision round")
    ax[1].set_title("clone probability of the teacher action", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_schedule_recovery.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for cond in CONDS:
        logs = [pd.read_csv(p) for p in sorted(glob.glob(str(MAIN / cond / "il2" / "seed*" / "train_log.csv")))]
        ep = logs[0].episodes.values
        ret = np.mean([l.return_mean.values * 150 for l in logs], 0)
        ent = np.mean([l.entropy.values for l in logs], 0)
        k = 10
        sm = np.convolve(ret, np.ones(k) / k, mode="valid")
        ax[0].plot(ep[k - 1:], sm, label=cond)
        ax[1].plot(ep, ent, label=cond)
    ax[0].set_title("training return (hits, sampled actions, 10-update mean)", fontsize=9)
    ax[1].set_title("policy entropy", fontsize=9)
    for a in ax[:2]:
        a.set_xlabel("training episodes")
        a.legend(fontsize=7)
    # final greedy action frequency by round for warm_full on IL-2 test
    acts = []
    for p in runs("il2", "warm_full"):
        e = pd.read_csv(Path(p) / "eval_episodes.csv")
        acts.append(e[e.t > 0].groupby("t").action.apply(lambda s: np.bincount(s.astype(int), minlength=8) / len(s)))
    H = np.mean([np.stack(a.values) for a in acts], 0)
    im = ax[2].imshow(H.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax[2].set_yticks(range(8), NAMES, fontsize=7)
    ax[2].set_xticks(range(10), range(1, 11))
    ax[2].set_xlabel("decision round")
    ax[2].set_title("warm-full greedy action share (IL-2 test)", fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(H, index=range(1, 11), columns=NAMES).to_csv(TAB / "warm_full_action_share_by_round.csv")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    lab = cdf[cdf.kind.isin(["PRIMARY", "secondary"]) & ~cdf.contrast.str.endswith("random")]
    y = np.arange(len(lab))
    ax.errorbar(lab.estimate, y, xerr=[lab.estimate - lab.ci_lo, lab.ci_hi - lab.estimate], fmt="o",
                color="#1f5fbf")
    for v in (-MARGIN, 0, MARGIN):
        ax.axvline(v, color="k" if v == 0 else "#bbb", lw=0.8, ls="-" if v == 0 else "--")
    ax.set_yticks(y, lab.contrast, fontsize=7)
    ax.set_xlabel("incremental hits per campaign (IL-2 test, 500 pools; 95% CI)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_tc2_contrasts.pdf", bbox_inches="tight")
    plt.close(fig)
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()

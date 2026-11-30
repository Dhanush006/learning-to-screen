#!/usr/bin/env python3
"""TC4 P1 analysis (frozen contrasts: report/tc4/plan.md section 5). Reads results/tc4/ only.

IL-2 test, 500 pools (seeds 5000-5499), greedy frozen policies, all arms trained in TC4 with seeds 20-22 (the
schedule is deterministic). Metric: incremental hits; secondary: normalised discovery-curve AUC (tc1_stats.per_pool).
All TC4 contrasts are exploratory, unadjusted, development evidence. Crossed bootstrap 4,000, seed 0. Learned vs
learned: seeds paired by index (paired_seeds=True). Against the schedule: pools paired, only arm seeds resampled.
Missing runs are reported, never imputed. A run is admitted only if it belongs to a line of the CURRENT main job list
(configs/jobs/tc4/main.txt, written by the selector) and `l2s.run_tc4.verify_line` verifies it (identity equal to the
line's settings, all artifacts present, SHA-256s equal to DONE.json). Every line's evidence state is written to
evidence_status.csv; arms or settings not in the current list never reach the tables. Usage (usage.json) covers pilot and main runs:
subtotals and combined totals of completed-run campaigns and timings; unfinished directories and logged interrupted
attempts are listed as unmeasured work. Slurm elapsed time is not in these files; it comes from sacct.

python scripts/tc4_analysis.py   ->  report/tc4/tables/*.csv|json, report/tc4/figures/fig_tc4_contrasts.pdf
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

SEEDS = (20, 21, 22)
ARMS = {"a2c_onestep": "A0 A2C one-step (lambda = 0)", "a2c_gae": "A1 A2C + GAE(lambda)",
        "ppo": "A2 PPO (clipped, GAE 0.95)", "cma_schedule": "A10 CMA-ES schedule"}
MARGIN = 2.0
ASSAYS = 352


def interpret(lo, hi):
    out = []
    if lo > 0:
        out.append("lower bound > 0: positive difference in this setting")
    if hi < 0:
        out.append("upper bound < 0: negative difference in this setting")
    if hi < MARGIN:
        out.append("upper bound < 2: excludes a gain of 2 or more hits")
    if -MARGIN <= lo and hi <= MARGIN:
        out.append("inside [-2, 2]: practical equivalence within the margin")
    return "; ".join(out) or "inconclusive"


def finished(d: Path) -> bool:
    return all((d / f).exists() for f in ("DONE.json", "summary.json", "eval_episodes.csv"))


def evidence():
    """Verified main-list evidence: ({arm: {seed: dir}}, [schedule dir] or [], per-line status rows)."""
    from l2s.run_tc4 import job_lines, verify_line

    lst = ROOT / "configs/jobs/tc4/main.txt"
    D, sched, rows = {arm: {} for arm in ARMS}, [], []
    if not lst.exists():
        return D, sched, [{"line": "", "status": "no main list (selection failed or not run)"}]
    for ln in job_lines(lst):
        v = verify_line(ln, ROOT)
        rows.append({k: str(v[k]) for k in ("name", "method", "seed", "status", "detail", "out", "identity")})
        if v["status"] != "verified":
            continue
        if v["method"] == "eval" and v["policy"] == "schedule":
            sched = [v["out"]]
        elif v["name"] in ARMS:
            D[v["name"]][v["seed"]] = v["out"]
    return D, sched, rows


def usage():
    """Completed-run usage per stage (pilot, main) and combined, plus unmeasured unfinished work."""
    RES = ROOT / "results/tc4"
    out, combined = {}, {"runs": 0, "train_campaigns": 0.0, "eval_campaigns": 0.0, "train_time_s": 0.0,
                         "eval_time_s": 0.0, "env_build_s": 0.0, "env_builds": 0}
    unfinished, attempts, seen_builds = [], [], set()
    for stage, root in (("pilot", RES / "pilot"), ("main", RES / "final")):
        tot = {k: (0 if k in ("runs", "env_builds") else 0.0) for k in combined}
        run_dirs = sorted({p.parent for p in root.rglob("*") if p.is_file()}) if root.exists() else []
        for d in run_dirs:
            rel = str(d.relative_to(RES))
            if (d / "ATTEMPTS.log").exists():
                attempts += [{"run": rel, **json.loads(ln)} for ln in (d / "ATTEMPTS.log").read_text().splitlines()
                             if ln.strip()]
            if not finished(d):
                unfinished.append(rel)
                continue
            sm = json.loads((d / "summary.json").read_text())
            tot["runs"] += 1
            tot["train_campaigns"] += float(sm.get("train_episodes") or 0)
            tot["eval_campaigns"] += float(sm.get("eval_campaigns") or 0)
            tot["train_time_s"] += float(sm.get("train_time_s") or 0)
            tot["eval_time_s"] += float(sm.get("eval_time_s") or 0)
            bid = sm.get("env_build_id") or f"unidentified:{rel}"           # one simulator build per process
            if bid not in seen_builds:
                seen_builds.add(bid)
                tot["env_builds"] += 1
                tot["env_build_s"] += float(sm.get("env_build_s") or 0)
        out[stage] = tot
        for k in combined:
            combined[k] += tot[k]
    out["combined"] = combined
    out["unfinished_runs_unmeasured"] = unfinished
    out["interrupted_attempts_unmeasured"] = attempts
    out["note"] = ("completed-run timings from summary.json (train_time_s, eval_time_s); env_build_s counts each "
                   "simulator build once (deduplicated by env_build_id); Slurm elapsed time from sacct is reported "
                   "separately; unfinished runs and interrupted attempts consumed unmeasured GPU time")
    return out


def contrast(label, kind, a, b, paired, metric):
    if paired:
        common = sorted(set(a) & set(b))
        a_list, b_list = [a[s] for s in common], [b[s] for s in common]
    else:
        a_list, b_list = [a[s] for s in sorted(a)], b
    if not a_list or not b_list:
        return {"contrast": label, "kind": kind, "metric": metric, "status": "NOT COMPUTED: missing runs"}
    d = st.crossed_diff(st.matrix(a_list, "test", metric), st.matrix(b_list, "test", metric), n_boot=4000, seed=0,
                        paired_seeds=paired)
    row = {"contrast": label, "kind": kind, "metric": metric, "status": "computed", "estimate": d["diff"],
           "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"], "a_mean": d["a_mean"], "b_mean": d["b_mean"],
           "n_pools": d["n_pools"], "seeds_a": d["seeds_a"], "seeds_b": d["seeds_b"], "paired_seeds": paired,
           "per_seed": json.dumps([round(x, 4) for x in d["per_seed_diff"]]) if d["per_seed_diff"] else ""}
    if metric == "incremental_hits":
        row["interpretation"] = interpret(d["ci_lo"], d["ci_hi"])
    return row


def method_rows(name, ds):
    rows = []
    for s, p in ds.items():
        sm = json.loads((p / "summary.json").read_text())
        tot = float(st.per_pool(p, "test", "total_hits").mean())
        rows.append({"method": name, "seed": s, "incremental_hits": float(st.per_pool(p, "test", "incremental_hits").mean()),
                     "total_hits": tot, "auc": float(st.per_pool(p, "test", "auc").mean()),
                     "assays_per_expected_hit": ASSAYS / tot, "val_incremental_hits": sm.get("val", {}).get(
                         "incremental_hits_mean"), "train_campaigns": sm.get("train_episodes"),
                     "train_time_s": sm.get("train_time_s"), "eval_time_s": sm.get("eval_time_s"),
                     "cma_schedule": sm.get("cma_schedule", "")})
    return rows


def action_shares(name, ds):
    rows = []
    for s, p in ds.items():
        df = pd.read_csv(p / "eval_episodes.csv")
        df = df[(df["split"] == "test") & (df["action"] >= 0)]
        for t, g in df.groupby("t"):
            sh = g["action"].value_counts(normalize=True)
            rows.append({"method": name, "seed": s, "round": int(t), **{f"a{int(k)}": float(v) for k, v in sh.items()}})
    return rows


def training_diag(name, ds):
    rows = []
    for s, p in ds.items():
        f = p / "train_log.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        r = {"method": name, "seed": s, "updates_or_generations": len(df)}
        for c in ("entropy", "approx_kl", "clip_frac", "return_mean", "fitness_best", "sigma"):
            if c in df:
                r[f"{c}_first"], r[f"{c}_last"], r[f"{c}_mean"] = float(df[c].iloc[0]), float(df[c].iloc[-1]), \
                    float(df[c].mean())
        rows.append(r)
    return rows


def main():
    TAB, FIG = ROOT / "report/tc4/tables", ROOT / "report/tc4/figures"
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    D, sched_list, ev_rows = evidence()
    pd.DataFrame(ev_rows).to_csv(TAB / "evidence_status.csv", index=False)
    sched = sched_list[0] if sched_list else None
    missing = {arm: [s for s in SEEDS if s not in D[arm]] for arm in ARMS}
    rows = []
    for metric in ("incremental_hits", "auc"):
        rows += [contrast("A1 - A0: GAE(lambda) vs one-step (eligibility traces / n-step)", "learned", D["a2c_gae"],
                          D["a2c_onestep"], True, metric),
                 contrast("A2 - A0: PPO vs one-step A2C (trust region + GAE 0.95)", "learned", D["ppo"],
                          D["a2c_onestep"], True, metric),
                 contrast("A2 - A1: PPO vs A2C + GAE", "learned", D["ppo"], D["a2c_gae"], True, metric)]
        for arm, lab in ARMS.items():
            rows.append(contrast(f"{lab.split()[0]} - schedule", "vs schedule", D[arm], sched_list, False, metric))
    C = pd.DataFrame(rows)
    C.to_csv(TAB / "il2_contrasts.csv", index=False)
    M = []
    if sched_list:
        M += method_rows("schedule", {0: sched})
    for arm in ARMS:
        M += method_rows(arm, D[arm])
    Mdf = pd.DataFrame(M)
    Mdf.to_csv(TAB / "il2_per_seed.csv", index=False)
    if len(Mdf):
        agg = Mdf.groupby("method", sort=False).agg(incremental_hits=("incremental_hits", "mean"),
                                                    incremental_sd=("incremental_hits", "std"),
                                                    total_hits=("total_hits", "mean"), auc=("auc", "mean"),
                                                    seeds=("seed", "count")).reset_index()
        agg["assays_per_expected_hit"] = ASSAYS / agg["total_hits"]
        agg.to_csv(TAB / "il2_methods.csv", index=False)
    A_rows, T_rows = [], []
    for arm in ARMS:
        A_rows += action_shares(arm, D[arm])
        T_rows += training_diag(arm, D[arm])
    if sched_list:
        A_rows += action_shares("schedule", {0: sched})
    pd.DataFrame(A_rows).to_csv(TAB / "action_shares.csv", index=False)
    pd.DataFrame(T_rows).to_csv(TAB / "training_diagnostics.csv", index=False)
    use = {"missing_main_runs": missing, **usage()}
    (TAB / "usage.json").write_text(json.dumps(use, indent=2))
    ok = C[(C["metric"] == "incremental_hits") & (C["status"] == "computed")]
    if len(ok):
        fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(ok) + 1.2))
        y = np.arange(len(ok))[::-1]
        ax.axvspan(-MARGIN, MARGIN, color="#e3f2f0", zorder=0)
        ax.axvline(0, color="#555", lw=1)
        ax.errorbar(ok["estimate"], y, xerr=[ok["estimate"] - ok["ci_lo"], ok["ci_hi"] - ok["estimate"]], fmt="o",
                    color="#0f6f6a", capsize=3)
        ax.set_yticks(y, ok["contrast"].str.split(":").str[0])
        ax.set_xlabel("difference in incremental hits per campaign (95% CI); band = ±2 margin")
        fig.tight_layout()
        fig.savefig(FIG / "fig_tc4_contrasts.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    print(C[["contrast", "metric", "status", "estimate", "ci_lo", "ci_hi"]].to_string(index=False))
    print(json.dumps({k: use[k] for k in ("pilot", "main", "combined")}))


if __name__ == "__main__":
    main()

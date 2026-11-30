#!/usr/bin/env python3
"""TC3 actionable-information diagnostic (TRAINING genes only; protocol frozen in report/tc3/plan.md section 5).

For base campaign k (seed 3*10**6 + 1000 + k) and decision round r in {1, 3, 6} (core.t = 0, 2, 5): take each of the
8 actions at round r, follow the schedule elsewhere; label = terminal incremental hits (evaluator, used ONLY as the
regression target). Every branch replays from scratch: cost = 24 campaign-equivalents per base campaign.
Predictors: ridge on clock / summary / history / history+rich features; grouped 5-fold holdout by base campaign; alpha
by inner grouped 4-fold CV (MSE) on the fit partition; scaling fitted on the fit partition. Metric: label of the
predicted-best action minus label of the best fixed action for that round chosen on the fit partition.

python scripts/tc3_learnability.py --out results/tc3/learnability --device cuda   # 140 base campaigns (config)
Scope: 'history_rich' adds 32 engineered proposal statistics; it is NOT C3's PCA token/set-encoder representation,
so this probe does not establish the presence or absence of learnable information in C3's full representation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import run  # noqa: E402
from l2s.run_pg import build_env  # noqa: E402

ROUNDS = (0, 2, 5)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
H = max(ROUNDS)                                       # earlier-round slots kept in the history features


def action_stats(c, props):
    """Per-action legal statistics of the proposed batches: mean |mu|, mean sigma, mean support, max |mu| (N, 4A)."""
    N, A, B = props.shape
    pp = props.reshape(N, A * B)
    mu = c.mu.abs().gather(1, pp).reshape(N, A, B)
    sd = c.sigma.gather(1, pp).reshape(N, A, B)
    sup = c.S.max(2).values.gather(1, pp).reshape(N, A, B)
    return torch.cat([mu.mean(2), sd.mean(2), sup.mean(2), mu.amax(2)], 1)


def collect(env, tr, sched, camps, chunk=16):
    """Run base campaigns in chunks of `chunk` (all 8 branches of a base stay in one batch, so their prefixes match).
    Stage B job 20588119 ran all 140 x 8 = 1,120 branch campaigns in one batch and ran out of GPU memory in refit."""
    labs, feats = [], []
    for i in range(0, len(camps), chunk):
        lab, f = _collect_chunk(env, tr, sched, camps[i:i + chunk])
        labs.append(lab)
        feats += f
    lab = pd.concat(labs, ignore_index=True)
    order = sorted(range(len(lab)), key=lambda j: (lab["round"][j], j))   # same row order as a single batch
    return lab.iloc[order].reset_index(drop=True), [feats[j] for j in order]


def _collect_chunk(env, tr, sched, camps):
    A = env.A
    rows, feats = [], []
    for r in ROUNDS:
        pool = [k for k in camps for _ in range(A)]
        branch = torch.tensor([b for _ in camps for b in range(A)], device=env.dev)
        obs = env.reset(pool, tr)
        found0 = env.core.found.clone()
        hist_obs, hist_act = [], []
        done = False
        while not done:
            t = env.core.t
            base = torch.full((len(pool),), sched(t), device=env.dev)
            if t == r:
                f_sum, f_act = obs.clone(), action_stats(env.core, env.props)
                f_hist = torch.zeros(len(pool), H, obs.shape[1] + A + 1, device=env.dev)
                for j, (o, a) in enumerate(zip(hist_obs, hist_act)):
                    f_hist[:, j, :obs.shape[1]] = o
                    f_hist[:, j, obs.shape[1]:] = torch.nn.functional.one_hot(a, A + 1).float()
                act = branch
            else:
                act = base
            hist_obs.append(obs.clone())
            hist_act.append(act.clone())
            obs, _, done, _ = env.step(act)
        lab = (env.core.found - found0).cpu().numpy()
        f_sum, f_act, f_hist = f_sum.cpu().numpy(), f_act.cpu().numpy(), f_hist.reshape(len(pool), -1).cpu().numpy()
        for i, k in enumerate(camps):
            j = i * A                                   # prefix identical across the 8 branches: take branch 0
            assert np.allclose(f_sum[j:j + A], f_sum[j])
            feats.append({"campaign": k, "round": r, "sum": f_sum[j], "act": f_act[j], "hist": f_hist[j]})
            rows.append({"campaign": k, "round": r, **{f"a{a}": float(lab[j + a]) for a in range(A)}})
    return pd.DataFrame(rows), feats


def design(feats, kind):
    out = []
    for f in feats:
        x = [np.eye(len(ROUNDS))[ROUNDS.index(f["round"])]]
        if kind in ("summary", "history", "history_rich"):
            x.append(f["sum"])
        if kind in ("history", "history_rich"):
            x.append(f["hist"])
        if kind == "history_rich":
            x.append(f["act"])
        out.append(np.concatenate(x))
    return np.asarray(out)


def fit_alpha(X, Y, g):
    k = min(4, len(np.unique(g)))
    best = None
    for al in ALPHAS:
        err = []
        for a, b in GroupKFold(k).split(X, Y, g):
            m = make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(X[a], Y[a])
            err.append(((m.predict(X[b]) - Y[b]) ** 2).mean())
        if best is None or np.mean(err) < best[0]:
            best = (np.mean(err), al)
    return best[1]


def evaluate(lab, feats, kinds=("clock", "summary", "history", "history_rich"), n_boot=2000, seed=0):
    Y = lab[[c for c in lab.columns if c.startswith("a")]].to_numpy()
    g = lab.campaign.to_numpy()
    rnd = lab["round"].to_numpy()
    folds = list(GroupKFold(5).split(Y, Y, g))          # split before any preprocessing or tuning
    res, per, audit, prep = {}, {}, [], {}
    for kind in kinds:
        X = design(feats, kind)
        gain = np.zeros(len(Y))
        alphas = []
        for f, (fit, hold) in enumerate(folds):
            al = fit_alpha(X[fit], Y[fit], g[fit])
            alphas.append(al)
            m = make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(X[fit], Y[fit])
            sc = m.named_steps["standardscaler"]
            prep[f"{kind}_fold{f}_mean"], prep[f"{kind}_fold{f}_scale"] = sc.mean_, sc.scale_
            pick = m.predict(X[hold]).argmax(1)
            for i, h in enumerate(hold):
                fixed = Y[fit][rnd[fit] == rnd[h]].mean(0).argmax()
                gain[h] = Y[h, pick[i]] - Y[h, fixed]
                audit.append({"predictor": kind, "fold": f, "campaign": g[h], "round": rnd[h], "alpha": al,
                              "pick": int(pick[i]), "fixed_from_fit": int(fixed), "gain": float(gain[h])})
        per[kind] = gain
        res[kind] = {"alphas": alphas}
    oracle = np.zeros(len(Y))
    for fit, hold in folds:
        for h in hold:
            fixed = Y[fit][rnd[fit] == rnd[h]].mean(0).argmax()
            oracle[h] = Y[h].max() - Y[h, fixed]
    per["privileged_best_branch"] = oracle
    rng = np.random.default_rng(seed)
    camps = np.unique(g)
    for kind, v in per.items():
        cm = pd.Series(v).groupby(g).mean().reindex(camps).to_numpy()   # campaign-clustered
        bs = [cm[rng.integers(0, len(cm), len(cm))].mean() for _ in range(n_boot)]
        res.setdefault(kind, {}).update(mean_gain_vs_fixed=float(v.mean()), ci95=[float(np.percentile(bs, 2.5)),
                                                                               float(np.percentile(bs, 97.5))])
    return res, pd.DataFrame(audit), prep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc3/hist.yaml")
    ap.add_argument("--n_base", type=int, default=None, help="default: tc3.diag_base in the config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--chunk", type=int, default=16, help="base campaigns per GPU batch (x 8 branches)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = run.load_config(a.config, a.sets, 0, None, a.out)
    n_base = int(a.n_base or cfg["tc3"]["diag_base"])
    from l2s.tc3_ledger import record as ledger_record, reserve as ledger_reserve
    n_rep = n_base * len(ROUNDS) * len(cfg["env"]["actions"])
    ledger_reserve(cfg, f"learnability:{a.out}", "replay", n_rep)          # before any environment build (R006)
    env, _, tr, _, _ = build_env(cfg, a.device)
    assert env.A == len(cfg["env"]["actions"])
    s = cfg["schedule"]
    camps = [3 * 10**6 + 1000 + k for k in range(n_base)]
    t0 = time.perf_counter()
    lab, feats = collect(env, tr, lambda t: s["early"] if t < s["switch"] else s["late"], camps, a.chunk)
    t_rep = time.perf_counter() - t0
    res, audit, prep = evaluate(lab, feats)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lab.to_csv(out / "branch_labels.csv", index=False)
    audit.to_csv(out / "heldout_choices.csv", index=False)          # folds, alphas, picks, fixed action, gains
    np.savez(out / "features_and_scalers.npz", campaign=lab.campaign.to_numpy(), round=lab["round"].to_numpy(),
             **{f"X_{k}": design(feats, k) for k in ("clock", "summary", "history", "history_rich")}, **prep)
    ledger_record(cfg, f"learnability:{a.out}", n_rep, time.perf_counter() - t0)
    meta = {"n_base": n_base, "replay_campaign_equivalents": n_rep,
            "replay_seconds": t_rep, "total_seconds": time.perf_counter() - t0, "results": res}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

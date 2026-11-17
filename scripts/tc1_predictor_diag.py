#!/usr/bin/env python3
"""TC1 stage 1a: predictors on IDENTICAL observed prefixes (validation genes only).

Prefixes come from campaigns run with UCB beta=1 on the ridge model. At rounds t in {1, 4, 8} (64, 160, 288 measured
genes) every predictor is fitted to the same measured set, and scored against evaluator truth on the UNTESTED genes:
top-32 precision, Spearman correlation of |prediction| and |y|, mean absolute error / sd(measured y), 2-sigma
coverage, neighbour hit enrichment (hit rate of untested genes whose most similar measured gene is a hit, divided by
the untested hit rate), and fit time. Truth is used only here, outside any policy.

python scripts/tc1_predictor_diag.py --readouts il2,ifng --campaigns 30 --out report/tc1/predictor_diag.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import data  # noqa: E402
from l2s.envs.core import round_rng  # noqa: E402
from l2s.envs.screen_env import ScreenEnv  # noqa: E402
from l2s.surrogate import KernelRidgeEnsemble  # noqa: E402

PREDICTORS = [("ridge", 16), ("knn", 16), ("knn", 64), ("hybrid", 16), ("hybrid", 64)]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readouts", default="il2,ifng")
    ap.add_argument("--campaigns", type=int, default=30)
    ap.add_argument("--rounds", default="1,4,8")
    ap.add_argument("--out", default="report/tc1/predictor_diag.csv")
    a = ap.parse_args()
    rounds = [int(x) for x in a.rounds.split(",")]
    ds = data.load(data.common_cache_path("both"))
    tr, va, te = data.split3(len(ds.genes))
    dss = data.standardized_dataset(ds, tr)
    rows = []
    for r in a.readouts.split(","):
        tau = data.proxy_threshold(ds.y[r], tr)
        env = ScreenEnv(dss, va, r, tau=tau, rule_set="v1")       # ridge, UCB beta=1 generates the prefixes
        for i in range(a.campaigns):
            seed = 20000 + i
            env.reset(seed=seed)
            c = env.core
            while c.t < max(rounds) + 1:
                if c.t in rounds:
                    L = np.flatnonzero(c.lab)
                    order = c.sur.lab_idx[:c.sur.n_lab]
                    unt = ~c.lab
                    hits = c.hits[:, 0]
                    for kind, k in PREDICTORS:
                        s = KernelRidgeEnsemble(members=5, lam=3000.0, max_labels=352, predictor=kind, k=k)
                        s.begin_episode(c.Xp, 1)
                        s.add_labels(order, c.Yp[order])
                        t0 = time.perf_counter()
                        mu, sd = s.fit_predict(round_rng(seed, c.t, 1))
                        dt = time.perf_counter() - t0
                        mu, sd = mu[:, 0], sd[:, 0]
                        y = c.Yp[:, 0]
                        sy = y[L].std() + 1e-9
                        top = np.flatnonzero(unt)[np.argsort(-np.abs(mu[unt]))[:32]]
                        S = s.cosine()                                  # (P, n) in label order
                        nn = order[np.argmax(S, axis=1)]                # most similar measured gene
                        near_hit = hits[nn] & unt
                        base = hits[unt].mean()
                        enr = (hits[near_hit].mean() / base) if near_hit.sum() > 0 and base > 0 else np.nan
                        rows.append({"readout": r, "campaign": seed, "t": c.t, "n_measured": len(L),
                                     "predictor": f"{kind}{k if kind != 'ridge' else ''}",
                                     "top32_precision": float(hits[top].mean()),
                                     "spearman_abs": spearman(np.abs(mu[unt]), np.abs(y[unt])),
                                     "mae_over_sd": float(np.abs(mu[unt] - y[unt]).mean() / sy),
                                     "coverage_2sd": float((np.abs(y[unt] - mu[unt]) <= 2 * sd[unt]).mean()),
                                     "neighbor_hit_enrichment": float(enr), "fit_seconds": dt})
                env.step(3)
        print(r, "done", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    g = df.groupby(["readout", "predictor", "n_measured"])[
        ["top32_precision", "spearman_abs", "mae_over_sd", "coverage_2sd", "neighbor_hit_enrichment", "fit_seconds"]]
    print(g.mean().round(4).to_string())
    print("\nmean over prefixes:")
    print(df.groupby(["readout", "predictor"])[["top32_precision", "spearman_abs", "fit_seconds"]].mean().round(4)
          .to_string())


if __name__ == "__main__":
    main()

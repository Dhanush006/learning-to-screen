#!/usr/bin/env python3
"""TC2 training-only diagnostics (implementation/learnability checks, not evidence about screening):

1. Proposal overlap: 20 training campaigns under the IL-2 schedule; mean pairwise Jaccard overlap of the 8 proposed
   batches at each decision round.
2. Counterfactual branches: 12 training campaigns; at decision rounds 1, 3 and 6 (core.t = 0, 2, 5) take each of the
   8 actions once, then follow the schedule. Branches are replayed from scratch (the simulator is deterministic given
   the pool seed and the action sequence). The best branch per campaign uses hidden labels: it is a PRIVILEGED
   finite-policy reference, not an optimal bound, not deployable, and never an imitation target.

python scripts/tc2_diagnostics.py --config configs/tc2/pg.yaml --out results/tc2_gpu/diagnostics --device cuda
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import run  # noqa: E402
from l2s.run_pg import build_env  # noqa: E402

NAMES = ["random", "ucb0", "ucb0.5", "ucb1", "ucb2", "ucb4", "kmeans", "local16"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc2/pg.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = run.load_config(a.config, [], 0, None, a.out)
    env, readout, tr, va, te = build_env(cfg, a.device)
    s = cfg["schedule"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. proposal overlap under the schedule
    seeds = [3 * 10**6 + i for i in range(20)]
    obs = env.reset(seeds, tr)
    rows, done = [], False
    while not done:
        P = env.props.cpu().numpy()                                    # (N, 8, B)
        for i, j in itertools.combinations(range(8), 2):
            jac = [len(set(P[n, i]) & set(P[n, j])) / len(set(P[n, i]) | set(P[n, j])) for n in range(len(seeds))]
            rows.append({"round": env.core.t + 1, "a": NAMES[i], "b": NAMES[j], "jaccard": float(np.mean(jac))})
        act = s["early"] if env.core.t < s["switch"] else s["late"]
        obs, _, done, _ = env.step(torch.full((len(seeds),), act, device=obs.device))
    ov = pd.DataFrame(rows)
    ov.to_csv(out / "proposal_overlap.csv", index=False)
    by_round = ov.groupby("round").jaccard.mean()
    print("mean pairwise Jaccard by round:", by_round.round(3).tolist())
    ucb = ov[ov.a.str.startswith("ucb") & ov.b.str.startswith("ucb")].groupby("round").jaccard.mean()
    print("UCB-vs-UCB pairs by round:", ucb.round(3).tolist())

    # 2. counterfactual branches (training genes; privileged reference)
    camps = [3 * 10**6 + 100 + i for i in range(12)]
    res = []
    for r in (0, 2, 5):
        pool = [c for c in camps for _ in range(8)]
        branch = torch.tensor([b for _ in camps for b in range(8)], device=obs.device)
        obs = env.reset(pool, tr)
        found0 = env.core.found.clone()
        imm = torch.zeros(len(pool), device=obs.device)
        done = False
        while not done:
            t = env.core.t
            base = s["early"] if t < s["switch"] else s["late"]
            act = branch if t == r else torch.full((len(pool),), base, device=obs.device)
            obs, rew, done, _ = env.step(act)
            if t == r:
                imm = rew * env.core.n_hits
        term = env.core.found - found0
        for k in range(len(pool)):
            res.append({"decision_round": r + 1, "campaign": pool[k], "action": NAMES[int(branch[k])],
                        "immediate_hits": float(imm[k]), "terminal_incremental_hits": float(term[k])})
    cf = pd.DataFrame(res)
    cf.to_csv(out / "counterfactual_branches.csv", index=False)
    for r, g in cf.groupby("decision_round"):
        sched_name = NAMES[s["early"] if r - 1 < s["switch"] else s["late"]]
        piv = g.pivot(index="campaign", columns="action", values="terminal_incremental_hits")
        best = piv.max(1)
        gap = (best - piv[sched_name]).mean()
        frac = (piv.idxmax(1) != sched_name).mean()
        print(f"round {r}: schedule action {sched_name}; mean terminal hits by action "
              f"{piv.mean().round(2).to_dict()}; privileged best-branch gain over the schedule action "
              f"{gap:.2f} hits; campaigns where another action was best {frac:.2f}")
    (out / "timing.txt").write_text(f"{time.perf_counter() - t0:.1f} s\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""TC2 frozen evaluation: build one environment per screen, then evaluate many frozen policies on the same pools.

python scripts/tc2_eval.py --screen il2 --n_pools 500 --policies configs/jobs/tc2/eval_policies.json \
    --out_root results/tc2_gpu/final --device cuda
Screens: il2, ifng (test genes, pool seeds 5000+i); tau, sars (reserved-screen pool genes, pool seeds 5000+i;
tau threshold from the existing 10% calibration genes). Observation statistics are the IL-2 training statistics for
every screen (policies keep their own normalisation). Greedy actions; parameters frozen.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import evaluation as ev, run  # noqa: E402
from l2s.logging_utils import write_run  # noqa: E402
from l2s.run_pg import build_env, make_agent, warm_start  # noqa: E402


def load_policy(spec, cfg, env, device):
    from l2s.torchsim import vec

    k = spec["kind"]
    if k == "schedule":
        return vec.schedule(spec["early"], spec["switch"], spec["late"])
    if k == "random":
        return vec.rule(0)
    if k == "clone":
        ag = make_agent(cfg, env, 0, device, mask="clock")
        warm_start(ag, run.ROOT / cfg["clone"]["path"], "clock_g1", device)
        return ag
    src = torch.load(Path(spec["path"]) / "policy.pt", map_location=device, weights_only=False)
    c2 = copy.deepcopy(cfg)
    c2["agent"] = src["run_config"]["agent"]
    ag = make_agent(c2, env, int(src["config"]["seed"]), device)
    ag.actor.load_state_dict(src["actor"])
    ag.critic.load_state_dict(src["critic"])
    return ag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc2/pg.yaml")
    ap.add_argument("--screen", required=True, choices=["il2", "ifng", "tau", "sars"])
    ap.add_argument("--n_pools", type=int, required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from l2s.torchsim import vec

    sets = [f"data.independent={a.screen}"] if a.screen in ("tau", "sars") else []
    cfg = run.load_config(a.config, sets, 0, "il2" if a.screen in ("tau", "sars") else a.screen, a.out_root)
    env, readout, tr, va, te = build_env(cfg, a.device)
    env.reset([0], te)
    seeds = ev.make_pool_seeds("test", a.n_pools)
    specs = json.loads(Path(a.policies).read_text())
    for spec in specs:
        if a.screen not in spec.get("screens", ["il2", "ifng", "tau", "sars"]):
            continue
        pol = load_policy(spec, cfg, env, a.device)
        t0 = time.perf_counter()
        df = vec.evaluate(pol, env, seeds, te, "test", readout, int(cfg["eval"]["batch"]))
        s = ev.summarize(df)
        s.update(variant=spec["name"], readout=readout, seed=spec.get("seed", 0), screen=a.screen,
                 eval_time_s=time.perf_counter() - t0, cycle="tc2", policy_kind=spec["kind"],
                 policy_path=spec.get("path"), n_pools=len(seeds))
        out = Path(a.out_root) / a.screen / spec["name"] / f"seed{spec.get('seed', 0)}"
        c = copy.deepcopy(cfg)
        c["policy_spec"] = spec
        write_run(out, c, pd.DataFrame(), df, s)
        print(f"{a.screen:5s} {spec['name']:<22} seed={spec.get('seed', 0)} incr={s['incremental_hits_mean']:.2f}")


if __name__ == "__main__":
    main()

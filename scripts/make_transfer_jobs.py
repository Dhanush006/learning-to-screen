#!/usr/bin/env python3
"""Transfer job list: load each trained policy (no training) and test it on the OTHER readout.

python scripts/make_transfer_jobs.py --root /scratch/user/dshekar/l2s/results --src-exp core_both --methods dqn,tabq,ppo
"""
import argparse

CFG = {"dqn": "dqn", "tabq": "tabq", "sarsa": "sarsa", "ppo": "ppo_v1"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--src-exp", default="core_both")
ap.add_argument("--methods", default="dqn,tabq")
ap.add_argument("--seeds", default="0-9")
a = ap.parse_args()
lo, hi = map(int, a.seeds.split("-"))
for m in a.methods.split(","):
    variant = m
    for src, dst in (("ifng", "il2"), ("il2", "ifng")):
        for s in range(lo, hi + 1):
            run = f"{a.root}/{a.src_exp}/{variant}/{src}/seed{s}"
            out = f"{a.root}/transfer/{variant}/{src}_to_{dst}/seed{s}"
            print(f"--config configs/{CFG[m]}.yaml --seed {s} --readout {dst} --out {out} --policy_from {run}")

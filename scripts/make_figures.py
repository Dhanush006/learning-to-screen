#!/usr/bin/env python3
"""Regenerate every figure and table from results/. Later steps add more figures here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import plotting as P  # noqa: E402

if __name__ == "__main__":
    for fn in (P.fig_core_bars, P.fig_curves, P.fig_transfer, P.fig_imitation):
        print(fn.__name__, "->", fn())
    print("fig_tradeoff ->", P.fig_tradeoff(variants=["ppo_v2", "sac_v2", "a2c_v2", "rule_v2-b2-d1-w0.5", "rule_v2-b1-d0-wtask", "random_v2"]))

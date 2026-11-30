#!/usr/bin/env python3
"""TC3 Stage B: choose the validation-selected simple schedule (plan section 10.2).

Grid W in {0,1,2,3} random decisions, then UCB beta in {0.5,1,2}; 100 validation pools each. Highest mean incremental
hits at full precision; ties go to the earliest grid entry (W ascending, then beta ascending). Writes
results/tc3/sched_search/selected.json and prints the frozen test-evaluation command for the selected schedule;
--exec also runs it (Stage B job list).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRID = [(w, b, a) for w in (0, 1, 2, 3) for b, a in ((0.5, 2), (1, 3), (2, 4))]


def main(base=ROOT / "results/tc3/sched_search"):
    rows = []
    for w, b, a in GRID:
        f = base / f"s{w}_b{b}" / "summary.json"
        if not f.exists():
            sys.exit(f"missing {f}: the grid is incomplete; no selection made")
        rows.append({"switch": w, "beta": b, "late_action": a,
                     "val_incremental_hits": float(json.loads(f.read_text())["incremental_hits_mean"])})
    best = max(rows, key=lambda r: r["val_incremental_hits"])          # max() keeps the FIRST maximum: grid order
    out = {"selected": best, "grid": rows, "rule": "max validation incremental hits; ties -> earliest grid entry"}
    (base / "selected.json").write_text(json.dumps(out, indent=2))
    print(" ".join(["python -m l2s.run_tc3", *test_argv(best)]))
    return out


def test_argv(best, device="cuda"):
    return ["--config", "configs/tc3/hist.yaml", "--method", "eval", "--policy", "schedule",
            "--set", f"schedule.switch={best['switch']}", "--set", f"schedule.late={best['late_action']}",
            "--set", "eval.mode=test", "--out", "results/tc3/final/selected_schedule", "--device", device]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec", action="store_true", help="also run the selected schedule's frozen test evaluation "
                    "(inside the launcher session; the ledger reserves it like any other command)")
    sel = main()
    if ap.parse_args().exec:
        sys.path.insert(0, str(ROOT))
        from l2s import run_tc3
        run_tc3.main(test_argv(sel["selected"]))

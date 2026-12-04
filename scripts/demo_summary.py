"""Print one table of the toy-scale demo runs written by `./pipeline.sh demo`.

The demo uses 4 validation and 8 test campaigns and a few dozen training campaigns, so its numbers only show that
every stage runs end to end; the report's numbers come from the full-scale runs (`./pipeline.sh cluster`).
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/demo")
rows = []
for p in sorted(root.rglob("summary.json")):
    d = json.loads(p.read_text())
    rows.append((str(p.parent.relative_to(root)), d.get("eval_mode", "test" if "test" in str(p) else "val"),
                 d.get("n_pools"), d.get("total_hits_mean"), d.get("auc"), d.get("train_episodes", "-")))
print(f"\n{'run':22s} {'split':5s} {'pools':>5s} {'hits':>7s} {'AUC':>7s} {'train campaigns':>16s}")
for r in rows:
    print(f"{r[0]:22s} {r[1]:5s} {r[2]:>5} {r[3]:7.2f} {r[4]:7.4f} {r[5]!s:>16s}")
print(f"\n{len(rows)} runs finished. Toy budgets: these numbers check the pipeline, not the results in the report.")

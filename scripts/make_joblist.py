#!/usr/bin/env python3
"""Print one complete `l2s.run` argument string per line (one line = one slurm array task).

Example:
  python scripts/make_joblist.py --methods rule:0-5,most_uncertain,bandit,tabq --seeds 0-9 \
      --readouts ifng,il2 --out-root /scratch/user/dshekar/l2s/results --exp core > configs/jobs/core.txt
Methods without training (random, rule, most_uncertain, kmeans, bandit) are deterministic given the pools,
so they get seed 0 only. `rule:a-b` expands to rule indices a..b.
"""
import argparse
import itertools

NO_SEED = {"random", "rule", "most_uncertain", "kmeans", "bandit", "rule_v2", "random_v2", "oracle", "oracle_norand"}


def span(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--readouts", default="ifng,il2")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--grid", action="append", default=[],
                    help="key=v1,v2 (repeatable); cartesian product, appended to the variant directory name")
    ap.add_argument("--set", dest="sets", action="append", default=[], help="extra key=value for every job")
    a = ap.parse_args()
    extra = "".join(f" --set {s}" for s in a.sets)
    grid = [(g.split("=")[0], g.split("=")[1].split(",")) for g in a.grid]
    combos = list(itertools.product(*[[(k, v) for v in vs] for k, vs in grid])) or [()]
    for spec in a.methods.split(","):
        name, _, arg = spec.partition(":")
        cfg = "rules" if name == "rule" else name
        variants = [(f"rule-{k}", f" --set agent.rule={k}") for k in span(arg)] if name == "rule" else [(name, "")]
        seeds = [0] if name in NO_SEED else span(a.seeds)
        for variant, vset in variants:
            for combo in combos:
                tag = "".join(f"_{k.split('.')[-1]}{v}" for k, v in combo)
                gset = "".join(f" --set {k}={v}" for k, v in combo)
                for r in a.readouts.split(","):
                    for s in seeds:
                        out = f"{a.out_root}/{a.exp}/{variant}{tag}/{r}/seed{s}"
                        print(f"--config configs/{cfg}.yaml --seed {s} --readout {r} --out {out}{vset}{extra}{gset}")


if __name__ == "__main__":
    main()

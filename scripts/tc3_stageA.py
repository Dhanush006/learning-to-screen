#!/usr/bin/env python3
"""TC3 Stage A smoke and profiling on the laptop (no cluster). Implementation evidence only, not results.

Real IL-2 environment, training/validation genes only: a shared schedule corpus, the per-condition clone and its
greedy recovery check, then a few A2C updates per condition from the clone. Records wall time, parameter counts,
peak memory and campaign counts against the R004 Stage A cap.

python scripts/tc3_stageA.py --corpus 64 --rec_pools 16 --train 32 --out results/tc3_local/stageA
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import run  # noqa: E402
from l2s.run_tc3 import build_hist_env, clone_build, make_agent  # noqa: E402
from l2s.torchsim import hist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc3/hist.yaml")
    ap.add_argument("--corpus", type=int, default=64)
    ap.add_argument("--rec_pools", type=int, default=16)
    ap.add_argument("--train", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t_all = time.perf_counter()
    out = Path(a.out)
    cfg = run.load_config(a.config, [], 0, None, a.out)
    t0 = time.perf_counter()
    cfg["tc3"].update(preproc=str((out / "preproc.pt").resolve()), ledger=None)   # Stage A: own artifact, no ledger
    henv, readout, tr, va, te = build_hist_env(cfg, "cpu", create=True)
    prof = {"threads": a.threads, "build_seconds": time.perf_counter() - t0, "readout": readout,
            "s_y": henv.s_y, "n_train_genes": len(tr)}
    clog = clone_build(cfg, henv, tr, va, out / "clone", "cpu", corpus=a.corpus, rec_pools=a.rec_pools,
                       epochs=a.epochs)
    prof["clone"] = clog
    prof["train"] = {}
    for kind in hist.CONDITIONS:
        henv.rich = kind == "gru_rich"
        ag = make_agent(cfg, henv, kind, 0, "cpu")
        ag.load(out / "clone" / f"clone_{kind}.pt")
        t1 = time.perf_counter()
        log = ag.train(henv, tr, a.train)
        dt = time.perf_counter() - t1
        prof["train"][kind] = {"campaigns": ag.episodes, "updates": ag.updates, "seconds": dt,
                               "seconds_per_campaign": dt / ag.episodes,
                               "rollout_plus_update_seconds": [r["seconds"] for r in log],
                               "finite": bool(all(np.isfinite([r["loss_actor"], r["loss_critic"],
                                                              r["grad_norm_actor"], r["grad_norm_critic"]]).all()
                                                  for r in log)),
                               **ag.state()["n_params"]}
        print(kind, json.dumps({k: v for k, v in prof["train"][kind].items() if k != "rollout_plus_update_seconds"}))
    rec_campaigns = sum(v["campaigns"] for v in clog["conditions"].values())
    prof["campaign_counts"] = {"corpus": a.corpus, "recovery_validation": rec_campaigns,
                               "a2c_training": sum(v["campaigns"] for v in prof["train"].values())}
    prof["campaign_counts"]["real_total"] = sum(prof["campaign_counts"].values())
    prof["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS
    prof["total_seconds"] = time.perf_counter() - t_all
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(prof, indent=2))
    print(json.dumps({k: prof[k] for k in ("campaign_counts", "peak_rss_gb", "total_seconds", "build_seconds")}))


if __name__ == "__main__":
    main()

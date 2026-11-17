"""Torch (batched) runner; same config, outputs and summary line as l2s/run.py.

python -m l2s.run_torch --config configs/tc1/rule.yaml --seed 0 --readout il2 --out results/x [--set k=v] [--device cpu]
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from l2s import data, evaluation as ev, run
from l2s.logging_utils import write_run

EMPTY_LOG = ["episode", "return"]


def _most_uncertain(select):
    def policy(obs, env):
        return select.most_uncertain(env.core)
    policy.returns_batch = True
    return policy


def main(argv=None) -> dict:
    from l2s.torchsim import core, select, vec  # imported here so --help works without a GPU build of the package

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--readout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--policy_from", default=None,
                    help="evaluate a trained DQN from this run dir (no training); uses ITS observation statistics")
    a = ap.parse_args(argv)

    cfg = run.load_config(a.config, a.sets, a.seed, a.readout, a.out)
    src = None
    if a.policy_from:
        import json

        src = json.loads((Path(a.policy_from) / "config.json").read_text())
        for k in ("obs_mode", "actions", "predictor", "k", "shrink", "rule_set", "schema"):
            if k in src["env"]:
                cfg["env"][k] = src["env"][k]
        cfg["agent"], cfg["method"], cfg["name"] = src["agent"], src["method"], src.get("name")
    run.seed_everything(a.seed)
    c, d, e, m = cfg["env"], cfg["data"], cfg["eval"], cfg["method"]
    if c.get("version", 1) != 1 or int(c.get("schema", 1)) != 3 or c.get("rule_set") != "v3":
        raise ValueError("run_torch needs version 1, schema 3, rule_set v3")
    if int(d.get("split_version", 1)) != 2:
        raise ValueError("run_torch needs split_version 2")
    readout, dev = c["readout"], a.device

    # data: same genes, split and standardisation as run.build
    if d.get("features"):
        d["cache"] = str(data.common_cache_path(d["features"]))
    ds = data.load(run.ROOT / d["cache"])
    tr, va, te = data.split3(len(ds.genes), d["test_frac"], d.get("val_frac", 0.25), d["split_seed"])
    dss = data.standardized_dataset(ds, tr)
    indep = d.get("independent")
    if indep:  # reserved screen: training-gene feature standardisation; tau from its own calibration genes
        if not a.policy_from and m == "dqn":
            raise ValueError("independent screens are evaluation-only: pass --policy_from for learned methods")
        ds_i, cal, pool_genes = data.load_independent(indep)
        dss, readout = data.standardize_with_reference(ds_i, ds, tr), indep
        c["readout"] = indep
        tau = data.proxy_threshold(ds_i.y[indep], cal, c["hit_frac"])
        tr, va, te = cal, pool_genes, pool_genes
    else:
        tau = data.proxy_threshold(ds.y[readout], tr, c["hit_frac"])

    # shared tensors are built once per process
    Xg, G, gnorm, y = core.build_shared(dss.X, dss.y[readout], device=dev)
    bc = core.BatchCore(Xg, G, gnorm, y, tau, pool=c["pool"], T=c["T"], B=c["B"], members=c["members"],
                        lam=c["lam"], hit_frac=c["hit_frac"], predictor=c.get("predictor", "ridge"),
                        k=int(c.get("k", 16)), shrink=float(c.get("shrink", 2.0)), device=dev)
    obs_mode = c.get("obs_mode", "full")

    # observation statistics: calibrated once on TRAINING genes, cached per fingerprint and readout
    fp = run.env_fingerprint(cfg)
    stats_path = run.ROOT / "data" / "cache" / f"obs_stats_torch_{fp}_{readout}.npz"
    if src is not None:
        stats_path = run.ROOT / src["data"]["obs_stats_used"]
    d["obs_stats_used"] = str(stats_path.relative_to(run.ROOT))
    if indep and src is None:  # fixed rules ignore observations: no statistics needed on the reserved screen
        mean = std = None
        d["obs_stats_used"] = None
    elif stats_path.exists():
        z = np.load(stats_path)
        mean, std = z["mean"], z["std"]
    else:
        mean, std = vec.calibrate(vec.BatchScreenEnv(bc, obs_mode, actions=c.get("actions")), tr)
        tmp = stats_path.with_name(f"{stats_path.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, mean=mean, std=std)
        os.replace(tmp, stats_path)
    env = vec.BatchScreenEnv(bc, obs_mode, mean, std, actions=c.get("actions"))

    # policy
    t0 = time.perf_counter()
    train_log = pd.DataFrame(columns=EMPTY_LOG)
    if m == "rule":
        policy = vec.rule(cfg["agent"]["rule"])
    elif m == "schedule":
        s = cfg["agent"]
        policy = vec.schedule(s["early"], s["switch"], s["late"])
    elif m == "bandit":
        policy = vec.ThompsonBandit(env.A, seed=a.seed, B=c["B"])
    elif m == "most_uncertain":
        policy = _most_uncertain(select)
    elif m == "dqn":
        agent = vec.VecDQN(env, te if a.policy_from else tr, cfg, n=int(cfg["train"].get("vec_n", 64)), device=dev)
        if a.policy_from:
            agent.load(Path(a.policy_from) / "policy.pt")
        else:
            train_log = pd.DataFrame(agent.train(cfg["train"]["episodes"]))
            Path(a.out).mkdir(parents=True, exist_ok=True)
            agent.save(Path(a.out) / "policy.pt")
        policy = agent
    else:
        raise NotImplementedError(f"method {m!r} is not supported by run_torch")
    train_time = time.perf_counter() - t0

    batch = int(e.get("batch", 64))

    def run_eval(gene_idx, kind, n):
        return vec.evaluate(policy, env, ev.make_pool_seeds(kind, n), gene_idx, kind, readout, batch)

    # eval.mode as in run.py: "val", "test", "both", or "legacy" (test, plus val if eval.val)
    mode = e.get("mode", "legacy")
    do_val = mode in ("val", "both") or (mode == "legacy" and e.get("val", False))
    do_test = mode in ("test", "both", "legacy")
    summary, frames = {}, []
    if do_test:
        test_df = run_eval(te, "test", e["n_test_pools"])
        summary = ev.summarize(test_df)
        frames.append(test_df)
    if do_val:
        val_df = run_eval(va, "val", e["n_val_pools"])
        summary["val"] = ev.summarize(val_df)
        frames.append(val_df)
    if not do_test:  # validation-only runs report their metrics at the top level
        summary.update(summary["val"])
    summary["eval_mode"], summary["evaluated_on"] = mode, [k for k, f in (("test", do_test), ("val", do_val)) if f]
    summary.update(method=m, variant=run.variant_name(cfg), readout=readout, seed=a.seed, train_time_s=train_time,
                   schema=3, env_fingerprint=fp, split_version=2, backend="torch")
    write_run(Path(a.out), copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    print(f"{summary['variant']:<16} {summary['readout']:<5} seed={a.seed} return={summary['return_mean']:.4f} "
          f"+-{summary['return_se_pools']:.4f} auc={summary['auc']:.4f}")
    return summary


if __name__ == "__main__":
    main()

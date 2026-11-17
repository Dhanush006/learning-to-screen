"""Single entry point for laptop and Grace.

python -m l2s.run --config configs/rules.yaml --seed 0 --readout ifng --out results/x [--set key=value ...] [--policy_from DIR]
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from l2s import data, evaluation as ev
from l2s.envs.features import ObsStats, calibrate_obs
from l2s.envs.multi_env import MultiReadoutScreenEnv
from l2s.envs.screen_env import ScreenEnv
from l2s.logging_utils import write_run
from l2s.policies.bandit import ThompsonRuleBandit
from l2s.policies.rules import FixedRulePolicy, FixedV2Policy, KMeansPolicy, MostUncertainPolicy, RandomBatchPolicy

ROOT = Path(__file__).resolve().parent.parent
EMPTY_LOG = ["episode", "return"]


def deep_update(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v
    return a


def load_config(config: str, sets: list[str], seed: int, readout: str | None, out: str) -> dict:
    cfg = yaml.safe_load(open(ROOT / "configs" / "base.yaml"))
    path = Path(config)
    path = path if path.is_absolute() or path.exists() else ROOT / path
    over = yaml.safe_load(open(path)) or {}
    inc = over.pop("include", None)
    if inc:  # shared overlay for a cycle, e.g. configs/tc1/common.yaml
        ip = Path(inc) if Path(inc).is_absolute() else ROOT / inc
        deep_update(cfg, yaml.safe_load(open(ip)) or {})
    deep_update(cfg, over)
    cfg["train"]["seed"] = seed
    if readout:
        cfg["env"]["readout"] = readout
    cfg["out"]["dir"] = out
    for kv in sets:
        k, v = kv.split("=", 1)
        d, parts = cfg, k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(v)
    return cfg


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def variant_name(cfg: dict) -> str:
    if cfg.get("name"):
        return str(cfg["name"])
    m, a = cfg["method"], cfg["agent"]
    if m == "rule":
        return f"rule-{a['rule']}"
    if cfg["env"].get("rule_set", "v1") == "v1k" and cfg["env"].get("version", 1) == 1:
        return f"{m}+km"
    if m in ("tabq", "sarsa") and a.get("scheme", "proto") != "proto":
        return f"{m}-{a['scheme']}"
    if m == "rule_v2":
        return f"rule_v2-b{a['beta']}-d{a['div']}-w{a['w_sel']}"
    if cfg["env"].get("version", 1) == 2 and m == "random":
        return "random_v2"
    if m == "oracle" and a.get("exclude_random", False):
        return "oracle_norand"
    if cfg["env"].get("version", 1) == 2 and m in ("ppo", "a2c", "sac", "dqn"):
        return f"{m}_v2"
    return m


def env_fingerprint(cfg: dict) -> str:
    """Hash of every setting that changes observations or batches; keys observation-statistics caches."""
    import hashlib, json

    c, d = cfg["env"], cfg["data"]
    keys = {k: c.get(k) for k in ("version", "schema", "obs_mode", "rule_set", "predictor", "k", "shrink", "pool", "T",
                                  "B", "members", "lam", "hit_frac", "init_batch", "beta_max", "div_max", "readouts",
                                  "actions")}
    keys.update(features=d.get("features"), split_version=d.get("split_version", 1), cache=d.get("cache"))
    return hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:12]


def build(cfg: dict):
    """Returns (standardised dataset, train idx, val idx, test idx, env factory).

    split_version 1 (historical): train/test only, validation pools drawn from TRAINING genes.
    split_version 2: train / val / test gene partitions; validation genes never train policies."""
    c, d = cfg["env"], cfg["data"]
    feats = d.get("features")
    schema = int(c.get("schema", 1))
    if feats:  # common gene set shared by string / genept / both
        d["cache"] = str(data.common_cache_path(feats))
        if schema == 1:
            d["obs_stats"] = f"data/cache/obs_stats_common_{feats}_v1.npz"
    ds = data.load(ROOT / d["cache"])
    if int(d.get("split_version", 1)) == 2:
        tr, va, te = data.split3(len(ds.genes), d["test_frac"], d.get("val_frac", 0.25), d["split_seed"])
    else:
        tr, te = data.split(len(ds.genes), d["test_frac"], d["split_seed"])
        va = tr
    dss = data.standardized_dataset(ds, tr)
    indep = d.get("independent")
    if indep:  # reserved screen: features standardised with TRAINING-gene statistics; tau from its calibration genes
        ds_i, cal, pool_genes = data.load_independent(indep)
        dss = data.standardize_with_reference(ds_i, ds, tr)
        ds = ds_i
        c["readout"] = indep
        te = va = pool_genes
        tr = cal          # only used to fix tau below; never pooled
    v2 = c.get("version", 1) == 2
    readouts = list(c["readouts"]) if v2 else [c["readout"]]
    tau_all = {r: data.proxy_threshold(ds.y[r], tr, c["hit_frac"]) for r in ds.y}
    d["tau"] = {r: tau_all[r] for r in readouts}
    kw = dict(pool=c["pool"], T=c["T"], B=c["B"], members=c["members"], lam=c["lam"], hit_frac=c["hit_frac"],
              init_batch=c.get("init_batch", True))
    if schema == 3:
        kw.update(predictor=c.get("predictor", "ridge"), k=int(c.get("k", 16)), shrink=float(c.get("shrink", 2.0)),
                  schema=3)
    if v2:
        if schema == 1:
            d["obs_stats"] = d["obs_stats"].replace("_v1.npz", "_v2.npz")
        kw.update(beta_max=c["beta_max"], div_max=c["div_max"])
    if schema == 3:
        d["obs_stats"] = d.get("obs_stats_override") or f"data/cache/obs_stats_{env_fingerprint(cfg)}.npz"
    if indep and not d.get("obs_stats_override"):
        raise ValueError("independent-screen runs must reuse the policy's training observation statistics: "
                         "set data.obs_stats_override")

    def make_env(idx, readout=None, w_task=None, stats=None):
        if v2:
            tau = [tau_all[r] for r in c["readouts"]] if schema == 3 else None
            return MultiReadoutScreenEnv(dss, idx, tuple(c["readouts"]), c["w_task"] if w_task is None else w_task,
                                         obs_stats=stats, tau=tau, **kw)
        r = readout or c["readout"]
        extra = dict(tau=tau_all[r], obs_mode=c.get("obs_mode", "full")) if schema == 3 else {}
        return ScreenEnv(dss, idx, r, obs_stats=stats, rule_set=c.get("rule_set", "v1"), **extra, **kw)

    stats_path = ROOT / d["obs_stats"]
    if stats_path.exists():
        stats = ObsStats.load(stats_path)
    else:  # calibrate once on TRAINING genes with a random policy; identical for every method and readout
        stats = calibrate_obs(lambda: make_env(tr, readouts[0]))
        tmp = stats_path.with_name(f"{stats_path.stem}.{os.getpid()}.tmp.npz")
        stats.save(tmp)
        os.replace(tmp, stats_path)

    def factory(idx, readout=None, w_task=None):
        return lambda: make_env(idx, readout, w_task, stats)

    return dss, tr, va, te, factory


def make_policy(cfg: dict, factory_train, seed: int):
    m = cfg["method"]
    empty = pd.DataFrame(columns=EMPTY_LOG)
    if m == "random":
        return (RandomBatchPolicy() if cfg["env"].get("version", 1) == 2 else FixedRulePolicy(0)), empty
    if m == "oracle":
        from l2s.policies.oracle import HindsightOracle

        return HindsightOracle(cfg["agent"].get("exclude_random", False)), empty
    if m == "rule_v2":
        a = cfg["agent"]
        return FixedV2Policy(a["beta"], a["div"], a["w_sel"], cfg["env"]["beta_max"], cfg["env"]["div_max"]), empty
    if m == "rule":
        return FixedRulePolicy(cfg["agent"]["rule"]), empty
    if m == "schedule":
        from l2s.policies.rules import SchedulePolicy

        a = cfg["agent"]
        return SchedulePolicy(a["early"], a["switch"], a["late"]), empty
    if m == "most_uncertain":
        return MostUncertainPolicy(), empty
    if m == "kmeans":
        return KMeansPolicy(cfg["agent"].get("beta", 1.0)), empty
    if m == "bandit":
        n_rules = factory_train().action_space.n
        pol = ThompsonRuleBandit(n_rules=n_rules, persistent=cfg["agent"].get("persistent", False), seed=seed,
                                 feedback=cfg["agent"].get("feedback", "proxy"))
        log = []
        if pol.persistent and cfg["train"]["episodes"] > 0:
            env = factory_train()
            for ep in range(cfg["train"]["episodes"]):
                obs, _ = env.reset(seed=10**6 + seed * 10**5 + ep)
                pol.reset()
                done, G = False, 0.0
                while not done:
                    a = pol.act(obs, env)
                    obs, r, done, _, info = env.step(a)
                    pol.observe(a, info, env)
                    G += r
                log.append({"episode": ep, "return": G})
        return pol, pd.DataFrame(log, columns=EMPTY_LOG)
    from l2s.agents.factory import train_agent  # learned methods

    return train_agent(m, factory_train(), cfg, seed, Path(cfg["out"]["dir"]))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--readout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--policy_from", default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.sets, a.seed, a.readout, a.out)
    seed_everything(a.seed)
    _, tr, va, te, factory = build(cfg)
    t0 = time.perf_counter()
    if a.policy_from:  # transfer: reuse a trained policy, no training
        from l2s.agents.factory import load_policy

        policy, train_log = load_policy(Path(a.policy_from), factory(tr)()), pd.DataFrame(columns=EMPTY_LOG)
    else:
        policy, train_log = make_policy(cfg, factory(tr), a.seed)
    train_time = time.perf_counter() - t0

    e = cfg["eval"]
    v2 = cfg["env"].get("version", 1) == 2
    grid = e.get("w_grid", [0.0, 0.25, 0.5, 0.75, 1.0]) if v2 else [None]

    def run_eval(idx, kind, n):
        return pd.concat([ev.evaluate(policy, factory(idx, w_task=w), ev.make_pool_seeds(kind, n), kind) for w in grid],
                         ignore_index=True)

    # eval.mode: "val" (selection runs; test pools are NOT touched), "test" (frozen final runs), "both";
    # "legacy" (historical default) = test always, plus validation if eval.val is true.
    mode = e.get("mode", "legacy")
    do_val = mode in ("val", "both") or (mode == "legacy" and e["val"])
    do_test = mode in ("test", "both", "legacy")
    summary, frames = {}, []
    if do_test:
        test_df = run_eval(te, "test", e["n_test_pools"])
        summary = ev.summarize(test_df)
        if v2:
            summary["tradeoff"] = ev.tradeoff_table(test_df)
        frames.append(test_df)
    if do_val:
        val_df = run_eval(va, "val", e["n_val_pools"])
        summary["val"] = ev.summarize(val_df)
        if v2:
            summary["val"]["tradeoff"] = ev.tradeoff_table(val_df)
        frames.append(val_df)
    if not do_test:  # top-level metrics refer to the validation partition in validation-only runs
        summary.update({k: v for k, v in summary["val"].items() if k != "tradeoff"})
    summary["eval_mode"], summary["evaluated_on"] = mode, [k for k, f in (("test", do_test), ("val", do_val)) if f]
    summary.update(method=cfg["method"], variant=variant_name(cfg),
                   readout="+".join(cfg["env"]["readouts"]) if v2 else cfg["env"]["readout"],
                   seed=a.seed, train_time_s=train_time, schema=int(cfg["env"].get("schema", 1)),
                   env_fingerprint=env_fingerprint(cfg),
                   split_version=int(cfg["data"].get("split_version", 1)))
    write_run(Path(a.out), copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    print(f"{summary['variant']:<16} {summary['readout']:<5} seed={a.seed} return={summary['return_mean']:.4f} "
          f"+-{summary['return_se_pools']:.4f} auc={summary['auc']:.4f}")
    return summary


if __name__ == "__main__":
    main()

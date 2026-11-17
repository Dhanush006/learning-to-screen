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
    deep_update(cfg, yaml.safe_load(open(path)) or {})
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


def build(cfg: dict):
    c = cfg["env"]
    feats = cfg["data"].get("features")
    if feats:  # common gene set shared by string / genept / both
        cfg["data"]["cache"] = str(data.common_cache_path(feats))
        cfg["data"]["obs_stats"] = f"data/cache/obs_stats_common_{feats}_v1.npz"
    ds = data.load(ROOT / cfg["data"]["cache"])
    tr, te = data.split(len(ds.genes), cfg["data"]["test_frac"], cfg["data"]["split_seed"])
    dss = data.standardized_dataset(ds, tr)
    kw = dict(pool=c["pool"], T=c["T"], B=c["B"], members=c["members"], lam=c["lam"])
    v2 = c.get("version", 1) == 2
    if v2:
        cfg["data"]["obs_stats"] = cfg["data"]["obs_stats"].replace("_v1.npz", "_v2.npz")
        kw.update(beta_max=c["beta_max"], div_max=c["div_max"])

    def make_env(idx, readout=None, w_task=None, stats=None):
        if v2:
            return MultiReadoutScreenEnv(dss, idx, tuple(c["readouts"]), c["w_task"] if w_task is None else w_task,
                                         obs_stats=stats, **kw)
        return ScreenEnv(dss, idx, readout or c["readout"], obs_stats=stats, rule_set=c.get("rule_set", "v1"), **kw)

    stats_path = ROOT / cfg["data"]["obs_stats"]
    if stats_path.exists():
        stats = ObsStats.load(stats_path)
    else:  # calibrate once on train genes with a random policy; identical for every method and readout
        stats = calibrate_obs(lambda: make_env(tr, "ifng"))
        tmp = stats_path.with_name(f"{stats_path.stem}.{os.getpid()}.tmp.npz")
        stats.save(tmp)
        os.replace(tmp, stats_path)

    def factory(idx, readout=None, w_task=None):
        return lambda: make_env(idx, readout, w_task, stats)

    return dss, tr, te, factory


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
    if m == "most_uncertain":
        return MostUncertainPolicy(), empty
    if m == "kmeans":
        return KMeansPolicy(cfg["agent"].get("beta", 1.0)), empty
    if m == "bandit":
        n_rules = factory_train().action_space.n
        pol = ThompsonRuleBandit(n_rules=n_rules, persistent=cfg["agent"].get("persistent", False), seed=seed)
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
    _, tr, te, factory = build(cfg)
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

    test_df = run_eval(te, "test", e["n_test_pools"])
    summary = ev.summarize(test_df)
    if v2:
        summary["tradeoff"] = ev.tradeoff_table(test_df)
    frames = [test_df]
    if e["val"]:
        val_df = run_eval(tr, "val", e["n_val_pools"])
        summary["val"] = ev.summarize(val_df)
        if v2:
            summary["val"]["tradeoff"] = ev.tradeoff_table(val_df)
        frames.append(val_df)
    summary.update(method=cfg["method"], variant=variant_name(cfg),
                   readout="+".join(cfg["env"]["readouts"]) if v2 else cfg["env"]["readout"],
                   seed=a.seed, train_time_s=train_time)
    write_run(Path(a.out), copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    print(f"{summary['variant']:<16} {summary['readout']:<5} seed={a.seed} return={summary['return_mean']:.4f} "
          f"+-{summary['return_se_pools']:.4f} auc={summary['auc']:.4f}")
    return summary


if __name__ == "__main__":
    main()

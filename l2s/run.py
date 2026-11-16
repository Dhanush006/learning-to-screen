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
from l2s.envs.screen_env import ScreenEnv
from l2s.logging_utils import write_run
from l2s.policies.bandit import ThompsonRuleBandit
from l2s.policies.rules import FixedRulePolicy, KMeansPolicy, MostUncertainPolicy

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
    if m in ("tabq", "sarsa") and a.get("scheme", "proto") != "proto":
        return f"{m}-{a['scheme']}"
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

    stats_path = ROOT / cfg["data"]["obs_stats"]
    if stats_path.exists():
        stats = ObsStats.load(stats_path)
    else:  # calibrate once on train genes with a random policy; identical for every method and readout
        stats = calibrate_obs(lambda: ScreenEnv(dss, tr, "ifng", **kw))
        tmp = stats_path.with_name(f"{stats_path.stem}.{os.getpid()}.tmp.npz")
        stats.save(tmp)
        os.replace(tmp, stats_path)

    def factory(idx, readout=None):
        return lambda: ScreenEnv(dss, idx, readout or c["readout"], obs_stats=stats, **kw)

    return dss, tr, te, factory


def make_policy(cfg: dict, factory_train, seed: int):
    m = cfg["method"]
    empty = pd.DataFrame(columns=EMPTY_LOG)
    if m == "random":
        return FixedRulePolicy(0), empty
    if m == "rule":
        return FixedRulePolicy(cfg["agent"]["rule"]), empty
    if m == "most_uncertain":
        return MostUncertainPolicy(), empty
    if m == "kmeans":
        return KMeansPolicy(cfg["agent"].get("beta", 1.0)), empty
    if m == "bandit":
        pol = ThompsonRuleBandit(persistent=cfg["agent"].get("persistent", False), seed=seed)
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
    test_df = ev.evaluate(policy, factory(te), ev.make_pool_seeds("test", e["n_test_pools"]), "test")
    summary = ev.summarize(test_df)
    frames = [test_df]
    if e["val"]:
        val_df = ev.evaluate(policy, factory(tr), ev.make_pool_seeds("val", e["n_val_pools"]), "val")
        summary["val"] = ev.summarize(val_df)
        frames.append(val_df)
    summary.update(method=cfg["method"], variant=variant_name(cfg), readout=cfg["env"]["readout"],
                   seed=a.seed, train_time_s=train_time)
    write_run(Path(a.out), copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    print(f"{summary['variant']:<16} {summary['readout']:<5} seed={a.seed} return={summary['return_mean']:.4f} "
          f"+-{summary['return_se_pools']:.4f} auc={summary['auc']:.4f}")
    return summary


if __name__ == "__main__":
    main()

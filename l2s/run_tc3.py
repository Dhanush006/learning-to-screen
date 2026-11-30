"""TC3 runner (schema tc3-v1): per-condition schedule clone, A2C fine-tuning and frozen evaluation.

python -m l2s.run_tc3 --config configs/tc3/hist.yaml --method clone_build --out results/tc3/clone --device cuda
python -m l2s.run_tc3 --config configs/tc3/hist.yaml --method pg --seed 0 --set tc3.condition=gru_rich --out DIR
python -m l2s.run_tc3 --config configs/tc3/hist.yaml --method eval --policy_from DIR --out DIR2 --set eval.mode=test
Stage A (laptop smoke and profiling) uses scripts/tc3_stageA.py; Stage B runs only after review (report/tc3/plan.md).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from l2s import evaluation as ev, run
from l2s.logging_utils import write_run
from l2s.run_pg import build_env, schedule_policy
from l2s.torchsim import hist


def preproc_path(cfg) -> Path:
    p = Path(cfg["tc3"]["preproc"])
    return p if p.is_absolute() else run.ROOT / p


def build_hist_env(cfg: dict, device: str, rich: bool = True, create: bool = False):
    """TC2 environment (unchanged) wrapped with tc3-v1 tokens. The preprocessing artifact (PCA mean/basis/whitening
    and s_y, fitted on TRAINING genes only) is fitted once (`create=True`, clone_build) and persisted; every later
    stage loads it and rejects data/split/statistics/action mismatches. It is never refitted silently."""
    env, readout, tr, va, te = build_env(cfg, device)
    args = (env.core.Xg, env.core.y, tr, env.mean.cpu().numpy(), env.std.cpu().numpy(), env.actions)
    path = preproc_path(cfg)
    if path.exists():
        pre = torch.load(path, map_location="cpu", weights_only=False)
        hist.check_preproc(pre, *args)
    elif create:
        pre = hist.fit_preproc(*args, k=int(cfg["tc3"]["n_proj"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pre, path)
    else:
        raise FileNotFoundError(f"missing preprocessing artifact {path}; run clone_build first")
    Zg = hist.apply_preproc(pre, env.core.Xg)
    return hist.HistEnv(env, Zg, pre["s_y"], rich=rich, preproc_id=pre["preproc_id"]), readout, tr, va, te


def make_agent(cfg, henv, kind, seed, device):
    a = cfg["agent"]
    d_sum = int(henv.env.mean.shape[0])                         # 32-dim schema-3 summary (fixed IL-2 statistics)
    ag = hist.SeqAgent(kind, henv.A, d_sum, float(a["lr"]), float(a["gamma"]), float(a["ent_coef"]),
                       float(a["clip"]), float(a["reward_scale"]), int(a["n_envs"]), seed, device)
    ag.preproc_id = henv.preproc_id
    return ag


# ----- compute ledger with hard stops: l2s/tc3_ledger.py (R006) ----------------------------------------------------
from l2s.tc3_ledger import LedgerStop, record as ledger_record, reserve as ledger_reserve  # noqa: E402,F401


def clone_reservation(cfg, conditions=hist.CONDITIONS) -> int:
    c3 = cfg["tc3"]
    return int(c3["corpus"]) + 2 * int(c3["recovery_pools"]) * len(conditions)   # recovery: clone AND schedule


def eval_campaigns(cfg) -> int:
    e = cfg["eval"]
    return (e["n_test_pools"] if e["mode"] in ("test", "both") else 0) + \
        (e["n_val_pools"] if e["mode"] in ("val", "both") else 0)


def recovery(agent, henv, va, sched, n_pools):
    """Greedy clone vs the programmed schedule on the same validation campaigns: actions, picked genes, returns."""
    seeds = ev.make_pool_seeds("val", n_pools)
    toks, A, R, _ = agent.rollout(henv, va, seeds, greedy=True)
    order_c = henv.core.order.clone()
    obs = henv.env.reset(seeds, va)
    As, ret, done = [], torch.zeros(len(seeds), device=obs.device), False
    while not done:
        a = sched(obs, henv.env)
        As.append(a)
        obs, r, done, _ = henv.env.step(a)
        ret += r
    As = torch.stack(As)
    return {"agreement_by_round": (A == As).float().mean(1).tolist(), "agreement_all": float((A == As).float().mean()),
            "identical_genes": bool(torch.equal(order_c, henv.core.order)),
            "max_return_diff": float((R.sum(0) - ret).abs().max()), "campaigns": 2 * len(seeds)}


def clone_build(cfg, henv, tr, va, out: Path, device, conditions=hist.CONDITIONS, corpus=None, rec_pools=None,
                epochs=None):
    """One schedule corpus (training genes, rich tokens) shared by every condition; same clone protocol per arm."""
    c3 = cfg["tc3"]
    corpus = int(corpus or c3["corpus"])
    n_rec = int(rec_pools or c3["recovery_pools"])
    reserve = corpus + 2 * n_rec * len(conditions)              # recovery runs the clone AND the schedule
    t_all = time.perf_counter()
    sched = schedule_policy(cfg)
    henv.rich = True
    t0 = time.perf_counter()
    toks, A, R = hist.collect_corpus(henv, tr, sched, corpus)
    log = {"corpus_campaigns": corpus, "corpus_seconds": time.perf_counter() - t0, "conditions": {}}
    out.mkdir(parents=True, exist_ok=True)
    for kind in conditions:
        henv.rich = kind == "gru_rich"
        agent = make_agent(cfg, henv, kind, 0, device)
        t1 = time.perf_counter()
        fit = hist.fit_clone(agent, toks, A, R, eps=float(c3["clone_eps"]), epochs=int(epochs or c3["clone_epochs"]),
                             lr=float(c3["clone_lr"]))
        t_fit = time.perf_counter() - t1
        t2 = time.perf_counter()
        rec = recovery(agent, henv, va, sched, n_rec)
        rec.update(fit, fit_seconds=t_fit, recovery_seconds=time.perf_counter() - t2, **agent.state()["n_params"])
        agent.save(out / f"clone_{kind}.pt", {"recovery": rec, "run_config": cfg})
        log["conditions"][kind] = rec
        print(kind, json.dumps({k: rec[k] for k in ("agreement_all", "identical_genes", "max_return_diff",
                                                    "actor", "critic", "fit_seconds")}))
    henv.rich = True
    (out / "recovery.json").write_text(json.dumps(log, indent=2))
    log["campaigns"], log["seconds"] = reserve, time.perf_counter() - t_all
    return log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc3/hist.yaml")
    ap.add_argument("--method", required=True, choices=["clone_build", "pg", "eval"])
    ap.add_argument("--policy", default="ckpt", choices=["ckpt", "schedule"])
    ap.add_argument("--policy_from", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    cfg = run.load_config(a.config, a.sets, a.seed, None, a.out)
    run.seed_everything(a.seed)
    out = Path(a.out)
    run_id = f"{a.method}:{out.as_posix()}"
    n_eval = eval_campaigns(cfg)
    # Reserve before any environment build or GPU work (R006); refused outside a launcher session.
    if a.method == "clone_build":
        ledger_reserve(cfg, run_id, "clone", clone_reservation(cfg))
    elif a.method == "pg":
        n_tr = -(-int(cfg["train"]["episodes"]) // int(cfg["agent"]["n_envs"])) * int(cfg["agent"]["n_envs"])
        ledger_reserve(cfg, run_id + ":eval", "eval", n_eval)       # uncapped first, so a cap refusal leaves no
        ledger_reserve(cfg, run_id, "train", n_tr)                   # stranded capped reservation
    else:
        ledger_reserve(cfg, run_id, "eval", n_eval)
    henv, readout, tr, va, te = build_hist_env(cfg, a.device, create=a.method == "clone_build")
    if a.method == "clone_build":
        log = clone_build(cfg, henv, tr, va, out, a.device)
        ledger_record(cfg, run_id, log["campaigns"], log["seconds"])
        return
    t0, train_log, counters = time.perf_counter(), pd.DataFrame(), {}
    kind = cfg["tc3"]["condition"]
    if a.method == "pg":
        henv.rich = kind == "gru_rich"
        agent = make_agent(cfg, henv, kind, a.seed, a.device)
        if cfg["agent"]["init"] == "clone":
            agent.load(run.ROOT / cfg["tc3"]["clone_dir"] / f"clone_{kind}.pt")
        train_log = pd.DataFrame(agent.train(henv, tr, int(cfg["train"]["episodes"])))
        out.mkdir(parents=True, exist_ok=True)
        agent.save(out / "policy.pt", {"run_config": cfg})
        policy, variant = agent, cfg.get("name") or kind
        counters = {"train_episodes": agent.episodes, "train_transitions": agent.transitions,
                    "optimizer_updates": agent.updates, **agent.state()["n_params"]}
    elif a.policy == "schedule":
        policy, variant = schedule_policy(cfg), "schedule"
    else:
        src = torch.load(Path(a.policy_from) / "policy.pt", map_location=a.device, weights_only=False)
        kind = src["condition"]
        cfg["tc3"]["condition"] = kind
        henv.rich = kind == "gru_rich"
        agent = make_agent(cfg, henv, kind, int(src["config"]["seed"]), a.device)
        agent.load(Path(a.policy_from) / "policy.pt")
        policy, variant = agent, src["run_config"].get("name") or kind
    train_time = time.perf_counter() - t0
    eval_env = henv.env if a.policy == "schedule" and a.method == "eval" else henv
    from l2s.torchsim import vec
    e, frames, summary, t1 = cfg["eval"], [], {}, time.perf_counter()
    if e["mode"] in ("test", "both"):
        df = vec.evaluate(policy, eval_env, ev.make_pool_seeds("test", e["n_test_pools"]), te, "test", readout,
                          int(e.get("batch", 100)))
        summary = ev.summarize(df)
        frames.append(df)
    if e["mode"] in ("val", "both"):
        df = vec.evaluate(policy, eval_env, ev.make_pool_seeds("val", e["n_val_pools"]), va, "val", readout,
                          int(e.get("batch", 100)))
        summary["val"] = ev.summarize(df)
        frames.append(df)
        if e["mode"] == "val":
            summary.update(summary["val"])
    summary.update(method=a.method, policy=a.policy, variant=variant, condition=kind, readout=readout, seed=a.seed,
                   train_time_s=train_time, eval_time_s=time.perf_counter() - t1, schema=hist.SCHEMA,
                   backend="torch", cycle="tc3", **counters)
    write_run(out, copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    if a.method == "pg":
        ledger_record(cfg, run_id, agent.episodes, train_time)
        ledger_record(cfg, run_id + ":eval", n_eval, time.perf_counter() - t1)
    else:
        ledger_record(cfg, run_id, n_eval, time.perf_counter() - t0)
    print(f"{variant:<14} {readout:<5} seed={a.seed} incr_hits={summary['incremental_hits_mean']:.2f} {counters}")


if __name__ == "__main__":
    main()

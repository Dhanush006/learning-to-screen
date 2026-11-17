"""TC2 runner: schedule cloning, REINFORCE / A2C training and frozen evaluation on the batched simulator.

python -m l2s.run_pg --config configs/tc2/pg.yaml --method clone_build --out results/tc2_gpu/clone --device cuda
python -m l2s.run_pg --config configs/tc2/pg.yaml --method pg --seed 0 --out DIR --set agent.algo=a2c --device cuda
python -m l2s.run_pg --config configs/tc2/pg.yaml --method eval --policy schedule --out DIR --set eval.mode=test
python -m l2s.run_pg --config configs/tc2/pg.yaml --method eval --policy ckpt --policy_from DIR --out DIR2 ...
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

from l2s import data, evaluation as ev, run
from l2s.logging_utils import write_run


def build_env(cfg: dict, device: str):
    """Same data, split, standardisation, predictor and action subset as TC1; fixed IL-2 observation statistics."""
    from l2s.torchsim import core, vec

    c, d = cfg["env"], cfg["data"]
    d["cache"] = str(data.common_cache_path(d["features"]))
    ds = data.load(run.ROOT / d["cache"])
    tr, va, te = data.split3(len(ds.genes), d["test_frac"], d.get("val_frac", 0.25), d["split_seed"])
    dss = data.standardized_dataset(ds, tr)
    readout = c["readout"]
    if d.get("independent"):          # known screen: features standardised with training-gene statistics
        ds_i, cal, pool_genes = data.load_independent(d["independent"])
        dss, readout = data.standardize_with_reference(ds_i, ds, tr), d["independent"]
        tau = data.proxy_threshold(ds_i.y[readout], cal, c["hit_frac"])      # existing 10% calibration genes
        tr, va, te = cal, pool_genes, pool_genes
    else:
        tau = data.proxy_threshold(ds.y[readout], tr, c["hit_frac"])
    Xg, G, gnorm, y = core.build_shared(dss.X, dss.y[readout], device=device)
    bc = core.BatchCore(Xg, G, gnorm, y, tau, pool=c["pool"], T=c["T"], B=c["B"], members=c["members"],
                        lam=c["lam"], hit_frac=c["hit_frac"], predictor=c["predictor"], k=int(c["k"]),
                        shrink=float(c["shrink"]), device=device)
    z = np.load(run.ROOT / d["obs_stats_fixed"])
    env = vec.BatchScreenEnv(bc, "full", z["mean"], z["std"], actions=c["actions"])
    return env, readout, tr, va, te


def schedule_policy(cfg):
    from l2s.torchsim import vec

    s = cfg["schedule"]
    return vec.schedule(s["early"], s["switch"], s["late"])


def make_agent(cfg, env, seed, device, mask=None):
    from l2s.torchsim.pg import PGAgent

    a = cfg["agent"]
    return PGAgent(env.raw.shape[-1] if env.raw is not None else 32, env.A, a["algo"], float(a["lr"]),
                   float(a["gamma"]), mask or a["obs"], float(a["ent_coef"]), float(a["clip"]),
                   float(a["reward_scale"]), int(a["n_envs"]), seed, device)


def clone_build(cfg, env, tr, va, out: Path, device):
    """Corpus on training genes -> clock-only clone + value baselines; recovery check on 50 validation pools."""
    from l2s.torchsim import pg, vec

    sched = schedule_policy(cfg)
    t0 = time.perf_counter()
    O, Tr, A, R = pg.collect_schedule_corpus(env, tr, sched, n=int(cfg["clone"]["corpus"]))
    t_corpus = time.perf_counter() - t0
    agent = make_agent(cfg, env, seed=0, device=device, mask="clock")
    bc_loss = pg.fit_clone(agent, O, A, eps=float(cfg["clone"]["eps"]), epochs=int(cfg["clone"]["epochs"]))
    critics = {}
    for name, mask, gamma in (("full_g1", "full", 1.0), ("clock_g1", "clock", 1.0), ("full_g0", "full", 0.0)):
        torch.manual_seed(0)
        net = pg.mlp(O.shape[-1], 1).to(device)
        loss = pg.fit_value(net, O, R, gamma, pg.obs_mask(O.shape[-1], mask, O.device),
                            float(cfg["agent"]["reward_scale"]), epochs=int(cfg["clone"]["epochs"]))
        critics[name] = {"state": net.state_dict(), "final_mse": loss[-1]}
    # recovery check: greedy clone vs the programmed schedule on the same 50 validation campaigns
    seeds = ev.make_pool_seeds("val", 50)
    acts, picks, rets = {}, {}, {}
    for nm, pol in (("clone", agent), ("schedule", sched)):
        obs = env.reset(seeds, va)
        A_, done, ret = [], False, torch.zeros(len(seeds), device=obs.device)
        while not done:
            a = pol(obs, env)
            A_.append(a)
            obs, r, done, _ = env.step(a)
            ret += r
        acts[nm], picks[nm], rets[nm] = torch.stack(A_).cpu().numpy(), env.core.order.clone().cpu().numpy(), \
            ret.cpu().numpy()
    agree = (acts["clone"] == acts["schedule"]).mean(1)                       # per round
    probs = torch.softmax(agent.logits(O[:, 0]), -1)                          # per round, one campaign
    rec = {"corpus_campaigns": int(cfg["clone"]["corpus"]), "corpus_seconds": t_corpus,
           "bc_final_loss": bc_loss[-1], "value_final_mse": {k: v["final_mse"] for k, v in critics.items()},
           "agreement_by_round": agree.tolist(), "agreement_all": float(agree.mean()),
           "identical_genes": bool((picks["clone"] == picks["schedule"]).all()),
           "max_return_diff": float(np.abs(rets["clone"] - rets["schedule"]).max()),
           "teacher_prob_by_round": probs.gather(1, A[:, 0].reshape(-1, 1)).squeeze(1).tolist(),
           "nonclock_first_layer_abs_max": float(agent.actor[0].weight[:, 2:].abs().max())}
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": agent.actor.state_dict(), "critics": {k: v["state"] for k, v in critics.items()},
                "recovery": rec, "config": cfg}, out / "clone.pt")
    (out / "recovery.json").write_text(json.dumps(rec, indent=2))
    pd.DataFrame({"epoch": range(1, len(bc_loss) + 1), "bc_loss": bc_loss}).to_csv(out / "bc_loss.csv", index=False)
    print(json.dumps({k: rec[k] for k in ("agreement_all", "identical_genes", "max_return_diff",
                                          "agreement_by_round", "nonclock_first_layer_abs_max")}))
    return rec


def warm_start(agent, clone_path, critic_name, device):
    d = torch.load(clone_path, map_location=device, weights_only=False)
    agent.actor.load_state_dict(d["actor"])
    agent.critic.load_state_dict(d["critics"][critic_name])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True, choices=["clone_build", "pg", "eval"])
    ap.add_argument("--policy", default="ckpt", choices=["ckpt", "schedule", "random", "clone"])
    ap.add_argument("--policy_from", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--readout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    from l2s.torchsim import vec

    cfg = run.load_config(a.config, a.sets, a.seed, a.readout, a.out)
    run.seed_everything(a.seed)
    env, readout, tr, va, te = build_env(cfg, a.device)
    env.reset([0], va)                                                         # sets env.raw (observation dim)
    out = Path(a.out)
    if a.method == "clone_build":
        clone_build(cfg, env, tr, va, out, a.device)
        return

    t0, train_log = time.perf_counter(), pd.DataFrame()
    ag = cfg["agent"]
    if a.method == "pg":
        agent = make_agent(cfg, env, a.seed, a.device)
        if ag["init"] == "clone":
            critic = {"full": "full_g1", "clock": "clock_g1"}[ag["obs"]] if float(ag["gamma"]) == 1.0 else "full_g0"
            warm_start(agent, run.ROOT / cfg["clone"]["path"], critic, a.device)
        train_log = pd.DataFrame(agent.train(env, tr, int(cfg["train"]["episodes"])))
        out.mkdir(parents=True, exist_ok=True)
        agent.save(out / "policy.pt", {"run_config": cfg})
        policy, variant = agent, cfg.get("name") or f"{ag['algo']}"
    else:
        if a.policy == "schedule":
            policy, variant = schedule_policy(cfg), cfg.get("name") or "schedule"
        elif a.policy == "random":
            policy, variant = vec.rule(0), "random"
        elif a.policy == "clone":
            agent = make_agent(cfg, env, 0, a.device, mask="clock")
            warm_start(agent, run.ROOT / cfg["clone"]["path"], "clock_g1", a.device)
            policy, variant = agent, "clone"
        else:
            src = torch.load(Path(a.policy_from) / "policy.pt", map_location=a.device, weights_only=False)
            scfg = src["run_config"]
            cfg["agent"] = scfg["agent"]
            agent = make_agent(cfg, env, int(src["config"]["seed"]), a.device)
            agent.actor.load_state_dict(src["actor"])
            agent.critic.load_state_dict(src["critic"])
            policy, variant = agent, scfg.get("name") or scfg["agent"]["algo"]
    train_time = time.perf_counter() - t0

    e = cfg["eval"]
    mode = e["mode"]
    frames, summary = [], {}
    t1 = time.perf_counter()
    if mode in ("test", "both"):
        df = vec.evaluate(policy, env, ev.make_pool_seeds("test", e["n_test_pools"]), te, "test", readout,
                          int(e.get("batch", 100)))
        summary = ev.summarize(df)
        frames.append(df)
    if mode in ("val", "both"):
        df = vec.evaluate(policy, env, ev.make_pool_seeds("val", e["n_val_pools"]), va, "val", readout,
                          int(e.get("batch", 100)))
        summary["val"] = ev.summarize(df)
        frames.append(df)
        if mode == "val":
            summary.update(summary["val"])
    counters = {}
    if a.method == "pg":
        counters = {"train_episodes": agent.episodes, "train_transitions": agent.transitions,
                    "optimizer_updates": agent.updates}
    summary.update(method=a.method, policy=a.policy, variant=variant, readout=readout, seed=a.seed,
                   train_time_s=train_time, eval_time_s=time.perf_counter() - t1, schema=3, backend="torch",
                   cycle="tc2", **counters)
    write_run(out, copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    print(f"{variant:<14} {readout:<5} seed={a.seed} incr_hits={summary['incremental_hits_mean']:.2f} "
          f"total={summary['total_hits_mean']:.2f} {counters}")


if __name__ == "__main__":
    main()

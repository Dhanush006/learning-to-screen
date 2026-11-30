"""TC4 runner (P1): A2C one-step / A2C+GAE(lambda) / PPO fine-tuning from the TC2 clone, CMA-ES schedule search, and
frozen evaluation, all on the TC2 batched simulator (same data, split, predictor, 8 actions, IL-2, observation stats).

One command:
  python -m l2s.run_tc4 --config configs/tc4/p1.yaml --method pg --seed 0 --set agent.algo=ppo --out DIR --device cuda
  python -m l2s.run_tc4 --config configs/tc4/p1.yaml --method cma --seed 0 --out DIR --device cuda
  python -m l2s.run_tc4 --config configs/tc4/p1.yaml --method eval --policy ckpt --policy_from DIR --out DIR2 ...
A whole job list in ONE process (the simulator is built once). Resumption (R012): a run is finished only when
DIR/DONE.json exists, its run identity (hash of method, policy, source, seed and the whole config except the output
path) equals the requested one, and all required artifacts exist. Finished runs are skipped. A DONE.json with another
identity, or with missing artifacts, is refused (RunConflict) and never overwritten. A directory without DONE.json is
an interrupted attempt: it is logged in DIR/ATTEMPTS.log and rerun from scratch.
Evidence consumption (R013): the selector and the analysis read a run only through `verify_line`, i.e. for a line of
the CURRENT job list, with a matching identity, all required artifacts and artifact SHA-256s equal to those recorded
in DONE.json. Simulator builds carry a unique `env_build_id`, so usage counts each build once.
  python -m l2s.run_tc4 --jobs configs/jobs/tc4/pilot.txt --device cuda
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shlex
import time
import traceback
import uuid
from pathlib import Path

import pandas as pd
import torch

from l2s import evaluation as ev, run
from l2s.logging_utils import write_run
from l2s.run_pg import build_env, schedule_policy, warm_start

METHODS = ("pg", "cma", "eval")
BASE_FILES = ("config.json", "train_log.csv", "eval_episodes.csv", "summary.json")
METHOD_FILES = {"pg": ("policy.pt",), "cma": ("schedule.json",), "eval": ()}


class RunConflict(RuntimeError):
    """An existing finished run does not match the requested run, or its evidence is incomplete."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_identity(a, cfg: dict) -> str:
    """Hash of what defines a run. For evaluations of a saved policy, the source run's identity is included, so a
    re-selected source invalidates its evaluation too."""
    src = None
    if a.policy_from:
        done = Path(a.policy_from) / "DONE.json"
        src = json.loads(done.read_text())["identity"] if done.exists() else str(a.policy_from)
    d = {"method": a.method, "policy": a.policy if a.method == "eval" else None, "source": src, "seed": a.seed,
         "cfg": {k: v for k, v in cfg.items() if k != "out"}}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def required_files(method: str) -> tuple:
    return BASE_FILES + METHOD_FILES[method]


def check_done(out: Path, ident: str, method: str) -> tuple[str, str]:
    """('verified' | 'missing' | 'conflict' | 'incomplete' | 'corrupt', detail) for a run directory."""
    done = out / "DONE.json"
    if not done.exists():
        return "missing", "no DONE.json"
    d = json.loads(done.read_text())
    if d.get("identity") != ident:
        return "conflict", f"finished identity {str(d.get('identity'))[:12]} != requested {ident[:12]}"
    miss = [f for f in required_files(method) if not (out / f).exists()]
    if miss:
        return "incomplete", f"missing {miss}"
    rec = d.get("files", {})
    bad = [f for f in required_files(method) if rec.get(f) != sha256_file(out / f)]
    if bad:
        return "corrupt", f"SHA-256 differs from DONE.json for {bad}"
    return "verified", ""


def existing_state(out: Path, ident: str, method: str) -> str:
    """'new' | 'done' | 'interrupted'; raises RunConflict for mismatched, incomplete or altered finished evidence."""
    status, detail = check_done(out, ident, method)
    if status == "verified":
        return "done"
    if status == "missing":
        return "interrupted" if out.exists() and any(out.iterdir()) else "new"
    raise RunConflict(f"{out}: {status}: {detail}; refusing to overwrite (move the directory aside to rerun)")


def resolve(path: str, root: Path | None) -> Path:
    p = Path(path)
    return p if p.is_absolute() or root is None else root / p


def verify_line(line: str, root: Path | None = None) -> dict:
    """Verify the evidence of one job-list line. Paths are resolved against `root` (the repo) when given."""
    a = parser().parse_args(shlex.split(line))
    if a.policy_from:
        a.policy_from = str(resolve(a.policy_from, root))
    cfg = run.load_config(a.config, a.sets, a.seed, None, a.out)
    out = resolve(a.out, root)
    ident = run_identity(a, cfg)
    status, detail = check_done(out, ident, a.method)
    return {"line": line, "out": out, "method": a.method, "policy": a.policy, "seed": a.seed,
            "name": cfg.get("name"), "status": status, "detail": detail, "identity": ident}


def job_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def mark_done(out: Path, ident: str, method: str) -> None:
    files = {f: sha256_file(out / f) for f in required_files(method)}
    tmp = out / "DONE.json.tmp"
    tmp.write_text(json.dumps({"identity": ident, "files": files}, indent=2))
    tmp.replace(out / "DONE.json")                                     # atomic: DONE.json is complete or absent


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--policy", default="ckpt", choices=["ckpt", "schedule", "seq", "random"])
    ap.add_argument("--policy_from", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[])
    return ap


def make_agent(cfg, env, seed, device):
    from l2s.torchsim.pg import PGAgent
    from l2s.torchsim.pg_ext import ExtAgent

    a = cfg["agent"]
    common = (env.raw.shape[-1], env.A)
    kw = dict(mask=a["obs"], ent_coef=float(a["ent_coef"]), clip=float(a["clip"]),
              reward_scale=float(a["reward_scale"]), n_envs=int(a["n_envs"]), seed=seed, device=device)
    if a["algo"] == "a2c":                      # exactly the TC2 learner (one-step TD target)
        return PGAgent(*common, "a2c", float(a["lr"]), float(a["gamma"]), **kw)
    return ExtAgent(*common, a["algo"], float(a["lr"]), float(a["gamma"]), lam=float(a["lam"]),
                    clip_eps=float(a["clip_eps"]), epochs=int(a["epochs"]), **kw)


def run_one(argv, env_cache: dict, device: str) -> dict:
    from l2s.torchsim import cmaes_sched as cs, vec

    a = parser().parse_args(argv)
    cfg = run.load_config(a.config, a.sets, a.seed, None, a.out)
    out = Path(a.out)
    ident = run_identity(a, cfg)
    state = existing_state(out, ident, a.method)
    if state == "done":
        print(f"skip (done, identity matches): {out}")
        return {"skipped": True}
    if state == "interrupted":
        print(f"interrupted earlier attempt in {out}: rerunning from scratch", flush=True)
        found = sorted(p.name for p in out.iterdir() if p.name != "ATTEMPTS.log")
        with open(out / "ATTEMPTS.log", "a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "identity": ident,
                                "found": found}) + "\n")
    key = json.dumps({"env": cfg["env"], "data": cfg["data"]}, sort_keys=True, default=str)
    if env_cache.get("key") != key:
        env_cache.clear()
        t_env = time.perf_counter()
        env_cache.update(key=key, parts=build_env(cfg, device), build_s=None, build_id=uuid.uuid4().hex)
        env, *_ = env_cache["parts"]
        env.reset([0], env_cache["parts"][3])                              # sets env.raw (observation dim)
        env_cache["build_s"] = time.perf_counter() - t_env
    env, readout, tr, va, te = env_cache["parts"]
    run.seed_everything(a.seed)
    T, A = int(cfg["env"]["T"]), env.A
    t0, train_log, counters = time.perf_counter(), pd.DataFrame(), {}
    ag = cfg["agent"]
    if a.method == "pg":
        agent = make_agent(cfg, env, a.seed, device)
        if ag["init"] == "clone":
            if ag["obs"] != "full" or float(ag["gamma"]) != 1.0:
                raise ValueError("TC4 P1 warm starts use the full observation and gamma = 1 only")
            warm_start(agent, run.ROOT / cfg["clone"]["path"], "full_g1", device)
        train_log = pd.DataFrame(agent.train(env, tr, int(cfg["train"]["episodes"])))
        out.mkdir(parents=True, exist_ok=True)
        agent.save(out / "policy.pt", {"run_config": cfg})
        policy, variant = agent, cfg.get("name") or ag["algo"]
        counters = {"train_episodes": agent.episodes, "train_transitions": agent.transitions,
                    "optimizer_updates": agent.updates}
    elif a.method == "cma":
        c, s = cfg["cma"], cfg["schedule"]
        init = cs.schedule_actions(int(s["early"]), int(s["switch"]), int(s["late"]), T)
        sched, rows = cs.search(env, tr, T, A, init, a.seed, int(c["generations"]), int(c["pools"]),
                                float(c["sigma0"]), c.get("popsize"), int(c["batch"]))
        train_log = pd.DataFrame(rows)
        out.mkdir(parents=True, exist_ok=True)
        (out / "schedule.json").write_text(json.dumps({"actions": [int(v) for v in sched], "init": init}))
        policy, variant = cs.SeqPolicy(torch.as_tensor(sched)), cfg.get("name") or "cma_schedule"
        counters = {"train_episodes": int(train_log["campaigns"].sum()), "cma_generations": len(rows),
                    "cma_schedule": " ".join(map(str, sched))}
    else:
        if a.policy == "schedule":
            policy, variant = schedule_policy(cfg), cfg.get("name") or "schedule"
        elif a.policy == "random":
            policy, variant = vec.rule(0), "random"
        elif a.policy == "seq":
            acts = json.loads((Path(a.policy_from) / "schedule.json").read_text())["actions"]
            policy, variant = cs.SeqPolicy(torch.as_tensor(acts)), cfg.get("name") or "cma_schedule"
        else:
            src = torch.load(Path(a.policy_from) / "policy.pt", map_location=device, weights_only=False)
            cfg["agent"] = src["run_config"]["agent"]
            agent = make_agent(cfg, env, int(src["config"]["seed"]), device)
            agent.actor.load_state_dict(src["actor"])
            agent.critic.load_state_dict(src["critic"])
            policy, variant = agent, src["run_config"].get("name") or cfg["agent"]["algo"]
    train_time = time.perf_counter() - t0

    e, frames, summary = cfg["eval"], [], {}
    t1 = time.perf_counter()
    if e["mode"] in ("test", "both"):
        df = vec.evaluate(policy, env, ev.make_pool_seeds("test", e["n_test_pools"]), te, "test", readout,
                          int(e.get("batch", 100)))
        summary = ev.summarize(df)
        frames.append(df)
    if e["mode"] in ("val", "both"):
        df = vec.evaluate(policy, env, ev.make_pool_seeds("val", e["n_val_pools"]), va, "val", readout,
                          int(e.get("batch", 100)))
        summary["val"] = ev.summarize(df)
        frames.append(df)
        if e["mode"] == "val":
            summary.update(summary["val"])
    summary.update(method=a.method, policy=a.policy, variant=variant, readout=readout, seed=a.seed,
                   train_time_s=train_time, eval_time_s=time.perf_counter() - t1, env_build_s=env_cache["build_s"],
                   env_build_id=env_cache["build_id"],
                   schema=3, backend="torch", cycle="tc4", device=str(device),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", **counters)
    summary["run_identity"] = ident
    summary["eval_campaigns"] = int(sum(f["pool_seed"].nunique() for f in frames))
    write_run(out, copy.deepcopy(cfg), train_log, pd.concat(frames, ignore_index=True), summary)
    mark_done(out, ident, a.method)
    print(f"{variant:<14} {readout:<5} seed={a.seed} incr_hits={summary['incremental_hits_mean']:.2f} "
          f"total={summary['total_hits_mean']:.2f} train_s={train_time:.0f} {counters}", flush=True)
    return summary


def run_jobs(path: str, device: str) -> int:
    lines = job_lines(path)
    cache, failed = {}, 0
    for i, ln in enumerate(lines, 1):
        argv = shlex.split(ln)
        print(f"[{i}/{len(lines)}] {ln}", flush=True)
        t = time.perf_counter()
        try:
            run_one(argv, cache, device)
        except Exception:                                   # keep going; the failed run has no summary.json
            failed += 1
            traceback.print_exc()
        print(f"[{i}/{len(lines)}] done in {time.perf_counter() - t:.0f} s", flush=True)
    print(f"job list finished: {len(lines)} lines, {failed} failed", flush=True)
    return failed


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--jobs" in argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--jobs", required=True)
        ap.add_argument("--device", default="cpu")
        a = ap.parse_args(argv)
        raise SystemExit(1 if run_jobs(a.jobs, a.device) else 0)
    device = "cpu"
    if "--device" in argv:
        i = argv.index("--device")
        device = argv[i + 1]
        del argv[i:i + 2]
    run_one(argv, {}, device)


if __name__ == "__main__":
    main()

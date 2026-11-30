"""TC4 P1 checks: GAE(lambda) end points, equivalence of the new learners with the TC2 learner, PPO clipping,
information boundary for the new actors, open-loop schedules and the CMA-ES search loop. Implementation checks only."""
import copy
import json as _json
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from l2s import run_tc4
from l2s.torchsim import cmaes_sched as cs, core, pg, pg_ext, vec

ACTIONS = [0, 1, 2, 3, 4, 5, 6, 8]


@pytest.fixture(scope="module")
def small():
    r = np.random.default_rng(0)
    X = r.normal(size=(500, 24)).astype(np.float32)
    y = (X[:, :3].sum(1) + r.normal(size=500)).astype(np.float32)
    return core.build_shared(X, y, "cpu"), np.arange(500)


def _env(small, T=4):
    (Xg, G, gn, y), genes = small
    bc = core.BatchCore(Xg, G, gn, y, tau=1.5, pool=300, T=T, B=8, members=3, predictor="hybrid", k=16, shrink=2.0)
    return vec.BatchScreenEnv(bc, "full", None, None, actions=ACTIONS), genes


def _clone_unmeasured(env, seed=5):
    c = env.core
    shared = {k: getattr(c, k) for k in ("Xg", "G", "gnorm", "y") if hasattr(c, k)}
    for k in shared:
        setattr(c, k, None)
    env2 = copy.deepcopy(env)
    for k, v in shared.items():
        setattr(c, k, v)
        setattr(env2.core, k, v)
    c2 = env2.core
    g = torch.Generator().manual_seed(seed)
    unm = ~c2.lab
    c2.Yp = c2.Yp.clone()
    c2.Yp[unm] = c2.Yp[unm][torch.randperm(int(unm.sum()), generator=g)] * 3
    thr = torch.quantile(c2.Yp.abs(), 1 - c2.hit_frac, dim=1)
    c2.hits = c2.Yp.abs() >= thr[:, None]
    return env2


def _batch(T=5, n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = torch.rand(T, n, generator=g)
    V = torch.randn(T, n, generator=g)
    V2 = torch.cat([V[1:], torch.zeros(1, n)])
    D = torch.zeros(T, n)
    D[-1] = 1.0
    return R, V, V2, D


def test_gae_lambda0_equals_one_step_target():
    R, V, V2, D = _batch()
    adv, tgt = pg_ext.gae(R, V, V2, D, gamma=1.0, lam=0.0)
    assert torch.allclose(tgt, pg.compute_targets(R, V2, D, "a2c", 1.0), atol=1e-6)
    assert torch.allclose(adv, tgt - V, atol=1e-6)


def test_gae_lambda1_equals_monte_carlo_return():
    R, V, V2, D = _batch()
    _, tgt = pg_ext.gae(R, V, V2, D, gamma=1.0, lam=1.0)
    assert torch.allclose(tgt, pg.discounted_returns(R, 1.0), atol=1e-5)


def test_gae_intermediate_lambda_is_weighted_nstep():
    """Two-step check by hand: A_0 = d_0 + lam * d_1 (+ lam^2 d_2 ...)."""
    R, V, V2, D = _batch(T=3, n=1)
    lam = 0.7
    d = R + V2 * (1 - D) - V
    adv, _ = pg_ext.gae(R, V, V2, D, 1.0, lam)
    assert torch.allclose(adv[0], d[0] + lam * d[1] + lam ** 2 * d[2], atol=1e-6)


def _rollout(small, agent, seeds=(1, 2, 3)):
    env, genes = _env(small)
    return agent.rollout(env, genes, list(seeds))


def test_a2c_gae_lambda0_matches_tc2_a2c(small):
    env, genes = _env(small)
    env.reset([0], genes)
    d = env.raw.shape[-1]
    base = pg.PGAgent(d, 8, "a2c", 1e-3, 1.0, "full", seed=4)
    ext = pg_ext.ExtAgent(d, 8, "a2c_gae", 1e-3, 1.0, "full", seed=4, lam=0.0)
    for p, q in zip(base.actor.parameters(), ext.actor.parameters()):
        assert torch.equal(p, q)
    batch = _rollout(small, base)
    base.update(*batch)
    ext.update(*batch)
    for net in ("actor", "critic"):
        for p, q in zip(getattr(base, net).parameters(), getattr(ext, net).parameters()):
            assert torch.allclose(p, q, atol=1e-6)


def test_ppo_one_epoch_wide_clip_matches_a2c_gae(small):
    """With one pass, rho = 1 at the start, so the clipped surrogate has the A2C+GAE gradient."""
    env, genes = _env(small)
    env.reset([0], genes)
    d = env.raw.shape[-1]
    a = pg_ext.ExtAgent(d, 8, "a2c_gae", 1e-3, 1.0, "full", seed=6, lam=0.9)
    b = pg_ext.ExtAgent(d, 8, "ppo", 1e-3, 1.0, "full", seed=6, lam=0.9, clip_eps=0.2, epochs=1)
    batch = _rollout(small, a)
    a.update(*batch)
    info = b.update(*batch)
    for net in ("actor", "critic"):
        for p, q in zip(getattr(a, net).parameters(), getattr(b, net).parameters()):
            assert torch.allclose(p, q, atol=1e-6)
    assert info["clip_frac"] == 0.0


def test_ppo_multi_epoch_reports_kl_and_clipping(small):
    env, genes = _env(small)
    env.reset([0], genes)
    ag = pg_ext.ExtAgent(env.raw.shape[-1], 8, "ppo", 5e-2, 1.0, "full", seed=2, lam=0.95, clip_eps=0.01, epochs=8)
    info = ag.update(*_rollout(small, ag))
    assert np.isfinite(info["approx_kl"]) and info["clip_frac"] > 0.0
    assert ag.last_adv_requires_grad is False
    assert ag.state()["config"]["algo"] == "ppo" and ag.state()["config"]["epochs"] == 8


@pytest.mark.parametrize("algo", ["a2c_gae", "ppo"])
def test_noninterference_new_actors(small, algo):
    env, genes = _env(small)
    env.reset([1, 2, 3], genes)
    for a in (0, 3):
        env.step(torch.full((3,), a))
    env2 = _clone_unmeasured(env)
    assert not torch.equal(env.core.hits, env2.core.hits)
    o1, o2 = env._obs(), env2._obs()
    assert torch.equal(o1, o2) and torch.equal(env.props, env2.props)
    ag = pg_ext.ExtAgent(o1.shape[-1], 8, algo, 1e-3, 1.0, "full", seed=3, lam=0.9)
    assert torch.equal(ag.logits(o1), ag.logits(o2)) and torch.equal(ag.value(o1), ag.value(o2))
    assert torch.equal(ag.act(o1), ag.act(o2))


def test_seq_policy_reproduces_programmed_schedule(small):
    env, genes = _env(small, T=4)
    seeds = [7, 8, 9]
    sched = cs.schedule_actions(0, 2, 3, 4)
    assert sched == [0, 0, 3, 3]
    res = {}
    for name, pol in (("prog", vec.schedule(0, 2, 3)), ("seq", cs.SeqPolicy(torch.tensor(sched)))):
        obs = env.reset(seeds, genes)
        acts, ret, done = [], torch.zeros(3), False
        while not done:
            a = pol(obs, env)
            acts.append(a)
            obs, r, done, _ = env.step(a)
            ret += r.float()
        res[name] = (torch.stack(acts), ret, env.core.order.clone())
    assert torch.equal(res["prog"][0], res["seq"][0]) and torch.equal(res["prog"][2], res["seq"][2])
    assert torch.allclose(res["prog"][1], res["seq"][1])


def test_returns_of_batches_candidates_like_separate_runs(small):
    env, genes = _env(small, T=4)
    tables = np.array([[0, 0, 3, 3], [3, 3, 3, 3], [0, 6, 7, 1]])
    seeds = [11, 12]
    joint = cs.returns_of(tables, env, genes, seeds, batch=4)          # chunks cut across candidates
    for i, row in enumerate(tables):
        alone = cs.returns_of(row[None], env, genes, seeds, batch=64)
        assert abs(joint[i] - alone[0]) < 1e-6


def test_encode_decode_roundtrip():
    acts = [0, 0, 3, 3, 7, 1]
    assert list(cs.decode(cs.encode(acts, 8), 6, 8)) == acts


def test_cma_search_smoke(small):
    env, genes = _env(small, T=4)
    init = cs.schedule_actions(0, 2, 3, 4)
    sched, log = cs.search(env, genes, 4, 8, init, seed=0, generations=2, pools=3, sigma0=0.5, popsize=6, batch=9)
    assert sched.shape == (4,) and sched.min() >= 0 and sched.max() < 8
    assert len(log) == 2 and all(r["campaigns"] == 18 for r in log)
    sched2, _ = cs.search(env, genes, 4, 8, init, seed=0, generations=2, pools=3, sigma0=0.5, popsize=6, batch=9)
    assert list(sched) == list(sched2)                                   # seeded: reproducible


def _fake_run(d: Path, method="pg", summary=None):
    d.mkdir(parents=True, exist_ok=True)
    for f in run_tc4.required_files(method):
        (d / f).write_text(_json.dumps(summary or {}) if f == "summary.json" else "x")


def test_resume_identity_states(tmp_path):
    a = Namespace(method="pg", policy="ckpt", policy_from=None, seed=20)
    cfg = {"agent": {"algo": "a2c_gae", "lam": 0.95}, "out": {"dir": "X"}}
    ident = run_tc4.run_identity(a, cfg)
    assert ident == run_tc4.run_identity(a, {**cfg, "out": {"dir": "elsewhere"}})      # output path not part of it
    other = run_tc4.run_identity(a, {**cfg, "agent": {"algo": "a2c_gae", "lam": 0.8}})
    assert other != ident
    d = tmp_path / "run"
    assert run_tc4.existing_state(d, ident, "pg") == "new"
    _fake_run(d)
    assert run_tc4.existing_state(d, ident, "pg") == "interrupted"                  # artifacts but no DONE.json
    run_tc4.mark_done(d, ident, "pg")
    assert run_tc4.existing_state(d, ident, "pg") == "done"
    with pytest.raises(run_tc4.RunConflict):                                         # re-selected setting
        run_tc4.existing_state(d, other, "pg")
    (d / "policy.pt").unlink()
    with pytest.raises(run_tc4.RunConflict):                                         # incomplete finished evidence
        run_tc4.existing_state(d, ident, "pg")


def test_eval_identity_follows_source_run(tmp_path):
    src = tmp_path / "src"
    _fake_run(src)
    run_tc4.mark_done(src, "aaa", "pg")
    a = Namespace(method="eval", policy="ckpt", policy_from=str(src), seed=0)
    i1 = run_tc4.run_identity(a, {})
    run_tc4.mark_done(src, "bbb", "pg")
    assert run_tc4.run_identity(a, {}) != i1


STUB = """#!/bin/bash
case "$*" in
  *pilot.txt*) exit ${PILOT_RC:-0};;
  *"tc4_jobs.py select"*) [ "${SELECT_WRITE:-1}" = 1 ] && echo new > configs/jobs/tc4/main.txt; exit ${SELECT_RC:-0};;
  *main.txt*) echo ran >> main_ran; exit ${MAIN_RC:-0};;
  *tc4_analysis.py*) exit ${AN_RC:-0};;
esac
exit 99
"""


@pytest.mark.parametrize("env,status,main_ran", [
    ({}, 0, True),                                                         # success
    ({"PILOT_RC": "1", "SELECT_RC": "1"}, 1, True),                        # partial pilot -> partial selection
    ({"SELECT_RC": "2", "SELECT_WRITE": "0"}, 1, False),                   # hard selector failure, stale list present
    ({"PILOT_RC": "1", "SELECT_RC": "1", "SELECT_WRITE": "0", "MAIN_RC": "1", "AN_RC": "1"}, 1, False),  # all fail
])
def test_stage_script_propagates_failures(tmp_path, env, status, main_ran):
    (tmp_path / "configs/jobs/tc4").mkdir(parents=True)
    (tmp_path / "configs/jobs/tc4/main.txt").write_text("stale\n")
    stub = tmp_path / "pystub"
    stub.write_text(STUB)
    stub.chmod(0o755)
    script = Path(__file__).resolve().parent.parent / "slurm/tc4_p1_stages.sh"
    r = subprocess.run(["bash", str(script)], cwd=tmp_path, env={**os.environ, "PY": str(stub), **env},
                       capture_output=True, text=True)
    assert r.returncode == status, r.stdout + r.stderr
    assert (tmp_path / "main_ran").exists() == main_ran
    assert (tmp_path / "configs/jobs/tc4/main.txt.prev").read_text() == "stale\n"     # stale list never run
    if not main_ran:
        assert not (tmp_path / "configs/jobs/tc4/main.txt").exists()



# ----- R013: evidence consumed only through verified lines of the current lists; builds counted once ---------------
def _load(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _finish(line, root, summary):
    """Fabricate a finished run for a job-list line: artifacts + DONE.json with that line's identity."""
    v = run_tc4.verify_line(line, root)
    _fake_run(v["out"], v["method"], summary)
    run_tc4.mark_done(v["out"], v["identity"], v["method"])
    return v["out"]


def _jobs(tmp_path, monkeypatch):
    jobs = _load("scripts/tc4_jobs.py", "tc4_jobs")
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    (tmp_path / "configs/jobs/tc4").mkdir(parents=True, exist_ok=True)
    return jobs


def _pilots(jobs, tmp_path, vals):
    for learner, settings in jobs.PILOT.items():
        for name, sets in settings:
            for s, v in zip(jobs.PILOT_SEEDS, vals[f"{learner}_{name}"]):
                _finish(jobs.pilot_line(learner, name, sets, s), tmp_path, {"incremental_hits_mean": v})


def test_pilot_selection_rule_and_main_list(tmp_path, monkeypatch):
    jobs = _jobs(tmp_path, monkeypatch)
    _pilots(jobs, tmp_path, {"a2c_gae_lam0.95": (37.0, 37.2), "a2c_gae_lam0.8": (37.5, 37.4),     # lam 0.8 wins
                             "ppo_eps0.2": (37.1, 37.3), "ppo_eps0.1": (37.3, 37.1)})            # tie -> eps0.2
    assert jobs.select() == 0
    sel = _json.loads((tmp_path / "report/tc4/tables/pilot_selection.json").read_text())
    assert sel["a2c_gae"]["chosen"] == "lam0.8" and sel["ppo"]["chosen"] == "eps0.2"
    main = (tmp_path / "configs/jobs/tc4/main.txt").read_text()
    assert "agent.lam=0.8" in main and "agent.clip_eps=0.2" in main and "agent.clip_eps=0.1" not in main
    assert main.count("--method cma") == 3 and main.count("--policy schedule") == 1
    assert main.count("results/tc4/final/a2c_onestep/") == 3


@pytest.mark.parametrize("damage", ["missing", "conflict", "corrupt"])
def test_selector_ignores_unverified_pilots(tmp_path, monkeypatch, damage):
    jobs = _jobs(tmp_path, monkeypatch)
    _pilots(jobs, tmp_path, {k: (37.0, 37.0) for k in ("a2c_gae_lam0.95", "a2c_gae_lam0.8", "ppo_eps0.2",
                                                       "ppo_eps0.1")})
    d = tmp_path / "results/tc4/pilot/ppo_eps0.1/seed31"
    if damage == "missing":
        (d / "DONE.json").unlink()
    elif damage == "conflict":                                     # finished under other settings
        run_tc4.mark_done(d, "other-identity", "pg")
    else:                                                          # artifact changed after DONE.json
        (d / "summary.json").write_text(_json.dumps({"incremental_hits_mean": 99.0}))
    assert jobs.select() == 1
    sel = _json.loads((tmp_path / "report/tc4/tables/pilot_selection.json").read_text())
    assert sel["ppo"]["chosen"] is None and damage in str(sel["ppo"]["scores"]["eps0.1"]["evidence"]["seed31"])
    assert "--set agent.algo=ppo" not in (tmp_path / "configs/jobs/tc4/main.txt").read_text()


def test_analysis_admits_only_current_verified_lines(tmp_path, monkeypatch):
    """Old outcomes of a re-selected setting or a dropped arm cannot reach the tables."""
    jobs = _jobs(tmp_path, monkeypatch)
    ana = _load("scripts/tc4_analysis.py", "tc4_analysis")
    monkeypatch.setattr(ana, "ROOT", tmp_path)
    _pilots(jobs, tmp_path, {"a2c_gae_lam0.95": (37.0, 37.0), "a2c_gae_lam0.8": (36.0, 36.0),
                             "ppo_eps0.2": (37.0, 37.0), "ppo_eps0.1": (36.0, 36.0)})
    assert jobs.select() == 0                                                    # lam 0.95, eps 0.2
    for ln in run_tc4.job_lines(tmp_path / "configs/jobs/tc4/main.txt"):
        _finish(ln, tmp_path, {})
    D, sched, rows = ana.evidence()
    assert set(D["a2c_gae"]) == {20, 21, 22} and set(D["ppo"]) == {20, 21, 22} and len(sched) == 1
    # a later pilot changes the selection (lam 0.8) and PPO loses a pilot run (arm dropped)
    for s in jobs.PILOT_SEEDS:
        _finish(jobs.pilot_line("a2c_gae", "lam0.8", jobs.PILOT["a2c_gae"][1][1], s), tmp_path,
                {"incremental_hits_mean": 40.0})
    (tmp_path / "results/tc4/pilot/ppo_eps0.1/seed30/DONE.json").unlink()
    assert jobs.select() == 1
    D, sched, rows = ana.evidence()
    assert D["a2c_gae"] == {}                                     # old lam 0.95 outputs: conflict, not admitted
    assert D["ppo"] == {}                                         # dropped arm: not in the list, not admitted
    assert set(D["a2c_onestep"]) == {20, 21, 22} and len(sched) == 1
    st_ = {(r["name"], r["seed"]): r["status"] for r in rows}
    assert st_[("a2c_gae", "20")] == "conflict"
    assert not any(r["name"] == "ppo" for r in rows)


def test_usage_counts_pilot_and_main_and_builds_once(tmp_path, monkeypatch):
    ana = _load("scripts/tc4_analysis.py", "tc4_analysis")
    monkeypatch.setattr(ana, "ROOT", tmp_path)
    R = tmp_path / "results/tc4"
    sm = {"train_episodes": 1000, "eval_campaigns": 100, "train_time_s": 10.0, "eval_time_s": 2.0,
          "env_build_s": 7.0, "env_build_id": "build-pilot"}
    for i in (30, 31):                                                         # two runs, one shared build
        d = R / f"pilot/ppo_eps0.2/seed{i}"
        _fake_run(d, summary=sm)
        run_tc4.mark_done(d, "x", "pg")
    d = R / "final/ppo/seed20"
    _fake_run(d, summary={**sm, "train_episodes": 4000, "eval_campaigns": 600, "env_build_id": "build-main-1"})
    run_tc4.mark_done(d, "y", "pg")
    d = R / "final/ppo/seed22"                                                  # resumed later: a new process/build
    _fake_run(d, summary={**sm, "train_episodes": 4000, "eval_campaigns": 600, "env_build_s": 6.0,
                          "env_build_id": "build-main-2"})
    run_tc4.mark_done(d, "z", "pg")
    bad = R / "final/ppo/seed21"
    _fake_run(bad, summary=sm)                                                 # no DONE.json: unfinished
    (bad / "ATTEMPTS.log").write_text(_json.dumps({"at": "t", "identity": "z", "found": []}) + "\n")
    u = ana.usage()
    assert u["pilot"]["runs"] == 2 and u["pilot"]["train_campaigns"] == 2000 and u["pilot"]["train_time_s"] == 20
    assert u["pilot"]["env_builds"] == 1 and u["pilot"]["env_build_s"] == 7.0                 # not 14
    assert u["main"]["runs"] == 2 and u["main"]["env_builds"] == 2 and u["main"]["env_build_s"] == 13.0
    assert u["combined"]["train_campaigns"] == 10000 and u["combined"]["env_build_s"] == 20.0
    assert u["unfinished_runs_unmeasured"] == ["final/ppo/seed21"]
    assert len(u["interrupted_attempts_unmeasured"]) == 1

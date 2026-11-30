"""R006: TC3 Stage B resource limits, tested with temporary ledgers and mocked clocks. No training and no GPU.

Covers duplicate outstanding ids, charged failed attempts and explicit retry, the campaign cap, near-limit GPU
sessions, concurrent reservations from separate processes, interrupted children and dead launchers, and refusal of
commands started outside a launcher session (including the real run_tc3 / learnability entry points)."""
import multiprocessing as mp
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from l2s import tc3_ledger as L

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import tc3_launch  # noqa: E402

M, G = L.PROLOG_MARGIN_S, L.KILL_GRACE_S


def cfg_for(tmp_path, cap=40, cap_s=7200.0, **kw):
    return {"tc3": {"ledger": str(tmp_path / "ledger.csv"), "cap_campaigns": cap, "cap_gpu_seconds": cap_s, **kw}}


def session(cfg, sid="s1", alloc=7200.0, t0=1000.0, now=1000.0):
    return L.open_session(L.ledger_path(cfg), cfg["tc3"]["cap_gpu_seconds"], alloc, sid, now, t0)


def test_reviewer_repro_duplicate_outstanding_id_rejected(tmp_path):
    cfg = cfg_for(tmp_path, cap=10)
    session(cfg)
    assert L.reserve(cfg, "run", "train", 10, session="s1") == 1
    with pytest.raises(L.LedgerStop, match="outstanding"):
        L.reserve(cfg, "run", "train", 10, session="s1")
    assert L.state(L.ledger_path(cfg))["campaigns"] == 10


def test_completed_never_rerun_and_failed_stays_charged(tmp_path):
    cfg = cfg_for(tmp_path, cap=100)
    path = L.ledger_path(cfg)
    session(cfg)
    L.reserve(cfg, "a", "train", 30, session="s1")
    L.record(cfg, "a", 30, 5.0)
    with pytest.raises(L.LedgerStop, match="already completed"):
        L.reserve(cfg, "a", "train", 30, session="s1")
    L.reserve(cfg, "b", "train", 30, session="s1")
    L.close_session(path, "s1", now=1100.0, t_start=1000.0, status="failed_rc1")   # child crashed: b fails
    assert L.state(path)["attempts"][("b", 1)]["status"] == "failed:failed_rc1"
    assert L.state(path)["campaigns"] == 60                                           # failed attempt still charged
    session(cfg, "s2", now=1200.0, t0=1200.0)
    with pytest.raises(L.LedgerStop, match="ledger_retry"):
        L.reserve(cfg, "b", "train", 30, session="s2")
    cfg["tc3"]["ledger_retry"] = True
    assert L.reserve(cfg, "b", "train", 30, session="s2") == 2
    assert L.state(path)["campaigns"] == 90                                           # both attempts charged
    with pytest.raises(L.LedgerStop, match="cap"):
        L.reserve(cfg, "c", "replay", 11, session="s2")
    L.reserve(cfg, "e", "eval", 10_000, session="s2")                                 # eval: outside the campaign cap


def test_actual_above_reservation_is_charged(tmp_path):
    cfg = cfg_for(tmp_path, cap=100)
    session(cfg)
    L.reserve(cfg, "a", "train", 10, session="s1")
    L.record(cfg, "a", 14, 1.0)
    assert L.state(L.ledger_path(cfg))["campaigns"] == 14


def test_commands_outside_a_session_are_refused(tmp_path, monkeypatch):
    cfg = cfg_for(tmp_path)
    monkeypatch.delenv("TC3_SESSION", raising=False)
    with pytest.raises(L.LedgerStop, match="no open GPU session"):
        L.reserve(cfg, "a", "train", 1)
    session(cfg)
    L.close_session(L.ledger_path(cfg), "s1", now=1010.0, t_start=1000.0, status="done")
    monkeypatch.setenv("TC3_SESSION", "s1")
    with pytest.raises(L.LedgerStop, match="no open GPU session"):                    # closed session
        L.reserve(cfg, "a", "train", 1)


def test_real_entry_points_refuse_before_environment_build(tmp_path, monkeypatch):
    """run_tc3 and the learnability script reserve before building anything; outside a session they stop at once."""
    from l2s import run_tc3
    monkeypatch.delenv("TC3_SESSION", raising=False)
    led = str(tmp_path / "ledger.csv")
    built = []
    monkeypatch.setattr(run_tc3, "build_hist_env", lambda *a, **k: built.append(1))
    for method in (["--method", "clone_build"], ["--method", "pg"], ["--method", "eval", "--policy", "schedule"]):
        with pytest.raises(L.LedgerStop):
            run_tc3.main(["--config", "configs/tc3/hist.yaml", *method, "--out", str(tmp_path / "o"),
                          "--set", f"tc3.ledger={led}"])
    assert built == []
    r = subprocess.run([sys.executable, "scripts/tc3_learnability.py", "--out", str(tmp_path / "l"),
                        "--set", f"tc3.ledger={led}"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "no open GPU session" in r.stderr, r.stderr[-500:]


def test_near_limit_session_admission(tmp_path):
    cfg = cfg_for(tmp_path, cap_s=7200.0)
    path = L.ledger_path(cfg)
    session(cfg, "s1", alloc=7000.0)
    L.close_session(path, "s1", now=1000.0 + 7000.0 - M, t_start=1000.0, status="done")   # charged exactly 7000
    with pytest.raises(L.LedgerStop, match="GPU cap"):
        session(cfg, "s2", alloc=7200.0, t0=9000.0, now=9000.0 + 150.0)  # 200 s left; 150 s already used by setup
    st = L.state(path)
    assert st["sessions"]["s2"]["status"] == "refused" and st["seconds"] == pytest.approx(7000 + 150 + M)
    # a job admitted near the limit is granted only what is left, never its full request
    cfg2 = cfg_for(tmp_path / "b", cap_s=7200.0)
    session(cfg2, "s1", alloc=7000.0)
    L.close_session(L.ledger_path(cfg2), "s1", now=1000.0 + 6800.0 - M, t_start=1000.0, status="done")   # 6800
    assert session(cfg2, "s2", alloc=7200.0, t0=9000.0, now=9001.0) == pytest.approx(400.0)


def test_concurrent_sessions_count_outstanding_allocations(tmp_path):
    cfg = cfg_for(tmp_path, cap_s=7200.0)
    assert session(cfg, "s1", alloc=4000.0) == 4000.0
    assert session(cfg, "s2", alloc=4000.0) == pytest.approx(3200.0)                    # shrunk to the remainder
    with pytest.raises(L.LedgerStop, match="GPU cap"):
        session(cfg, "s3", alloc=100.0)                                                 # nothing left while open
    st = L.state(L.ledger_path(cfg))
    assert st["sessions"]["s1"]["charged"] + st["sessions"]["s2"]["charged"] == pytest.approx(7200.0)  # open = full
    assert st["sessions"]["s3"] == {"alloc": 0.0, "status": "refused", "charged": M}   # refusal: startup + margin


def _race(args):
    cfg, i = args
    try:
        L.reserve(cfg, f"r{i}", "train", 10, session="s1")
        return 1
    except L.LedgerStop:
        return 0


def test_concurrent_reservations_from_processes(tmp_path):
    cfg = cfg_for(tmp_path, cap=40)
    session(cfg)
    with mp.get_context("spawn").Pool(8) as pool:
        ok = pool.map(_race, [(cfg, i) for i in range(16)])
    assert sum(ok) == 4 and L.state(L.ledger_path(cfg))["campaigns"] == 40
    cfg2 = cfg_for(tmp_path / "dup", cap=1000)
    session(cfg2)
    with mp.get_context("spawn").Pool(8) as pool:
        ok = pool.map(_race, [(cfg2, 7)] * 8)                                          # same id raced
    assert sum(ok) == 1


def test_dead_launcher_charged_full_allocation(tmp_path):
    cfg = cfg_for(tmp_path, cap=100)
    path = L.ledger_path(cfg)
    session(cfg, "s1", alloc=3000.0)
    L.reserve(cfg, "a", "train", 50, session="s1")
    st = L.state(path)                                                                   # launcher killed: no close
    assert st["seconds"] == 3000.0 and st["campaigns"] == 50
    L.reconcile_dead_session(path, "s1")
    st = L.state(path)
    assert st["seconds"] == 3000.0 and st["campaigns"] == 50
    assert st["attempts"][("a", 1)]["status"] == "failed:interrupted"


def test_launcher_kills_child_at_deadline_and_charges(tmp_path, monkeypatch):
    """Interrupted attempt with a mocked clock: the clock jumps past the deadline while the child is running."""
    monkeypatch.setattr(L, "PROLOG_MARGIN_S", 0.5)
    monkeypatch.setattr(L, "KILL_GRACE_S", 0.5)
    cfg = cfg_for(tmp_path, cap=100, cap_s=4.0)
    path = L.ledger_path(cfg)
    child = (f"{shlex.quote(sys.executable)} -c \"import sys, time; sys.path.insert(0, '{ROOT}'); from l2s import tc3_ledger as L; "
             f"L.reserve({cfg!r}, 'job', 'train', 20); time.sleep(60)\"")
    t0 = __import__("time").time()
    res = tc3_launch.run_session(path, 4.0, 10.0, [child, "true"], "", "s1", t0, log=lambda *_: None)
    took = __import__("time").time() - t0
    st = L.state(path)
    assert res["status"] == "killed_at_deadline" and len(res["ran"]) == 1 and took < 10
    assert st["attempts"][("job", 1)]["status"] == "failed:killed_at_deadline"
    assert st["campaigns"] == 20                                                         # interrupted: still charged
    assert st["sessions"]["s1"]["status"] == "killed_at_deadline"
    assert res["grant"] == 4.0 and res["charged"] <= 4.0 + 0.5                            # within allocation (+kill)


def test_launcher_stops_on_failure_and_runs_serially(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "PROLOG_MARGIN_S", 0.1)
    monkeypatch.setattr(L, "KILL_GRACE_S", 0.1)
    cfg = cfg_for(tmp_path, cap_s=100.0)
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])                                     # mocked time
    res = tc3_launch.run_session(L.ledger_path(cfg), 100.0, 50.0, ["true", "false", "true"], "", "s1", 0.0,
                                 clock=lambda: next(clock), log=lambda *_: None)
    assert res["status"] == "failed_rc1" and [r for _, r in res["ran"]] == [0, 1]
    assert res["charged"] == pytest.approx(3.0 + 0.1)


def test_frozen_launch_path(tmp_path):
    """The frozen Stage B job list runs only through the launcher, which reads the real config caps."""
    caps = tc3_launch.read_caps(str(ROOT / "configs/tc3/hist.yaml"))
    assert caps == {"ledger": "results/tc3/ledger.csv", "cap_gpu_seconds": 7200.0}
    cmds = tc3_launch.commands(str(ROOT / "configs/jobs/tc3/stageB.txt"))
    assert len(cmds) == 34 and all("--config configs/tc3/hist.yaml" in c for c in cmds if "select" not in c)
    assert "python scripts/tc3_select_schedule.py --exec" in cmds
    slurm = (ROOT / "slurm/tc3_stageB.slurm").read_text()
    body = [ln for ln in slurm.splitlines() if ln and not ln.startswith("#")]
    assert body[0].startswith("export TC3_T_START=")                                     # clock starts first
    assert "tc3_launch.py" in slurm and '--alloc_s "${ALLOC_S:-7200}"' in slurm and "--time=02:00:00" in slurm
    assert '--config "${LAUNCH_CONFIG:-configs/tc3/hist.yaml}"' in slurm
    # evaluation-only extension: same ledger, campaign cap unchanged, no capped (train/replay) commands
    ext = tc3_launch.read_caps(str(ROOT / "configs/tc3/evals_cap.yaml"))
    assert ext == {"ledger": "results/tc3/ledger.csv", "cap_gpu_seconds": 8400.0}
    assert "cap_campaigns: 40000" in (ROOT / "configs/tc3/evals_cap.yaml").read_text()
    ev = tc3_launch.commands(str(ROOT / "configs/jobs/tc3/stageB_evals.txt"))
    assert len(ev) == 5 and all("--method eval" in c and "eval.mode=test" in c and
                                "--config configs/tc3/hist.yaml" in c for c in ev)
    pre = body[:next(i for i, ln in enumerate(body) if "tc3_launch.py" in ln)]
    assert not any(k in ln for ln in pre for k in ("module load", "conda activate", "source "))  # no setup first

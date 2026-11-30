#!/usr/bin/env python3
"""TC3 Stage B launcher: the only route by which Stage B commands run (R006). Standard library only.

On one GPU allocation it (1) opens a GPU-time session in the ledger before any environment setup, (2) runs the job
list's commands serially inside that session, each preceded by the environment setup, (3) kills the running command
before the session allocation ends, and (4) closes the session, charging measured wall time since job start plus a
prolog margin. If it dies without closing, the session stays charged at its full allocation; after confirming the
job is gone, `--reconcile SID` records that and fails the session's open attempts (they stay charged).

slurm/tc3_stageB.slurm runs:
  $PY scripts/tc3_launch.py --config configs/tc3/hist.yaml --joblist configs/jobs/tc3/stageB.txt \
      --alloc_s 7200 --setup "source slurm/tc3_env.sh"
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from l2s import tc3_ledger as L  # noqa: E402  (standard library only)


def read_caps(config: str) -> dict:
    """Read tc3.ledger and tc3.cap_gpu_seconds from the config text without third-party packages. Each key must
    appear exactly once (it does in configs/tc3/hist.yaml)."""
    text = "\n".join(ln.split("#")[0] for ln in Path(config).read_text().splitlines())
    out = {}
    for key, pat in (("ledger", r"[^,}\s]+"), ("cap_gpu_seconds", r"[0-9.eE+]+")):
        m = re.findall(rf"\b{key}:\s*({pat})", text)
        if len(m) != 1:
            raise SystemExit(f"{config}: expected exactly one '{key}:' entry, found {len(m)}")
        out[key] = m[0]
    out["cap_gpu_seconds"] = float(out["cap_gpu_seconds"])
    return out


def commands(joblist: str) -> list[str]:
    return [ln.strip() for ln in Path(joblist).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def run_session(ledger: Path, cap_s: float, alloc_s: float, cmds: list[str], setup: str, sid: str, t_start: float,
                clock=time.time, log=print) -> dict:
    """Run cmds serially inside one session. Returns a summary; raises LedgerStop if the session is refused."""
    grant = L.open_session(ledger, cap_s, alloc_s, sid, clock(), t_start)
    deadline = t_start + grant - L.PROLOG_MARGIN_S - L.KILL_GRACE_S
    log(f"session {sid}: granted {grant:.0f} s from job start; children must end by +{deadline - t_start:.0f} s")
    status, ran = "done", []
    env = {**os.environ, "TC3_SESSION": sid}
    for i, cmd in enumerate(cmds, 1):
        left = deadline - clock()
        if left <= 0:
            status = "stopped_time"
            break
        log(f"[{i}/{len(cmds)}] {cmd}")
        p = subprocess.Popen(["bash", "-c", f"{setup + ' && ' if setup else ''}exec {cmd}"], env=env,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=left)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=min(10.0, L.KILL_GRACE_S / 2))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            ran.append((cmd, "killed"))
            status = "killed_at_deadline"
            break
        ran.append((cmd, rc))
        if rc != 0:
            status = f"failed_rc{rc}"
            break
    charged = L.close_session(ledger, sid, clock(), t_start, status)
    log(f"session {sid}: {status}; charged {charged:.0f} s; ran {len(ran)}/{len(cmds)}")
    return {"status": status, "charged": charged, "grant": grant, "ran": ran}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tc3/hist.yaml")
    ap.add_argument("--joblist", default="configs/jobs/tc3/stageB.txt")
    ap.add_argument("--alloc_s", type=float, default=7200.0, help="must not exceed the scheduler --time limit")
    ap.add_argument("--setup", default="", help="shell snippet run before each command (environment activation)")
    ap.add_argument("--start_line", type=int, default=1, help="1-based first job-list line to run (resume)")
    ap.add_argument("--reconcile", default=None, help="session id of a dead launcher to charge in full")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    caps = read_caps(a.config)
    ledger = L.ROOT / caps["ledger"] if not Path(caps["ledger"]).is_absolute() else Path(caps["ledger"])
    if a.status:
        st = L.state(ledger)
        print(f"campaigns charged {st['campaigns']}; GPU seconds charged/allocated {st['seconds']:.0f} "
              f"of {caps['cap_gpu_seconds']:.0f}; open sessions "
              f"{[s for s, v in st['sessions'].items() if v['status'] == 'open']}")
        return
    if a.reconcile:
        L.reconcile_dead_session(ledger, a.reconcile)
        return
    t_start = float(os.environ.get("TC3_T_START", time.time()))
    sid = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}") + f"@{int(t_start)}"
    cmds = commands(a.joblist)[a.start_line - 1:]
    try:
        res = run_session(ledger, caps["cap_gpu_seconds"], a.alloc_s, cmds, a.setup, sid, t_start)
    except L.LedgerStop as e:
        sys.exit(f"refused: {e}")
    sys.exit(0 if res["status"] == "done" else 1)


if __name__ == "__main__":
    main()

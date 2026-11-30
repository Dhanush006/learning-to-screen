"""TC3 Stage B compute ledger with hard stops (R006). Standard library only, so the launcher can reserve GPU time
before any environment setup.

The ledger is an append-only CSV of events, written under an exclusive file lock. Nothing is ever overwritten.

Two resources, two caps (plan section 10.2):
1. Training/replay campaign-equivalents (cap ``tc3.cap_campaigns``). A job reserves an *attempt* before it starts.
   Every attempt stays charged at max(reserved, actual) whatever its outcome: done, failed or interrupted. An attempt
   whose run id is still open is rejected (no duplicate outstanding ids); a completed run id is never rerun; a failed
   run id is rerun only with an explicit retry flag, and the failed attempt stays charged.
2. Summed GPU seconds (cap ``tc3.cap_gpu_seconds``). GPU time is reserved as a *session*: a wall-time allocation for
   one GPU, opened by ``scripts/tc3_launch.py`` before any environment setup. A session is admitted only if
   charged seconds + outstanding allocations of other open sessions + this allocation <= cap. While open, a session is
   charged its full allocation; on close it is charged its measured wall time from job start plus a prolog margin.
   The launcher kills its child commands before the allocation ends; the scheduler time limit is the backstop. A
   session that is never closed (node failure, scheduler kill) stays charged at its full allocation.

Stage B commands reserve campaign attempts only inside an open session (env ``TC3_SESSION``); a command started
outside a session is refused, so every launch passes through the time boundary.
"""
from __future__ import annotations

import csv
import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPPED = ("train", "clone", "replay")      # campaign cap; "eval" counts only toward GPU time
FIELDS = ["utc", "event", "id", "attempt", "kind", "campaigns", "seconds", "status", "session", "note"]
PROLOG_MARGIN_S = 30.0                     # charged per session for scheduler prolog / interpreter start
KILL_GRACE_S = 30.0                        # children are killed this long before the allocation ends


class LedgerStop(RuntimeError):
    pass


def ledger_path(cfg) -> Path | None:
    p = (cfg.get("tc3") or {}).get("ledger")
    if not p:
        return None
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _append(path: Path, **row) -> None:
    new = not path.exists()
    row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
        f.flush()
        os.fsync(f.fileno())


def state(path: Path) -> dict:
    """Fold the event log: attempts {(id, n): ...}, sessions {sid: ...}, and the charged totals."""
    att, ses = {}, {}
    for e in _events(path):
        if e["event"] == "reserve":
            att[(e["id"], int(e["attempt"]))] = {"kind": e["kind"], "reserved": int(e["campaigns"]), "actual": 0,
                                                 "status": "open", "session": e["session"]}
        elif e["event"] == "close":
            a = att[(e["id"], int(e["attempt"]))]
            a.update(status=e["status"], actual=int(e["campaigns"]))
        elif e["event"] == "session_open":
            ses[e["id"]] = {"alloc": float(e["seconds"]), "status": "open", "charged": float(e["seconds"])}
        elif e["event"] == "session_close":
            ses[e["id"]].update(status=e["status"], charged=float(e["seconds"]))
    campaigns = sum(max(a["reserved"], a["actual"]) for a in att.values() if a["kind"] in CAPPED)
    seconds = sum(s["charged"] for s in ses.values())          # open sessions count at their full allocation
    return {"attempts": att, "sessions": ses, "campaigns": campaigns, "seconds": seconds}


# ----- campaign attempts (called by the Stage B commands) ----------------------------------------------------------
def reserve(cfg, run_id: str, kind: str, campaigns: int, session: str | None = None) -> int | None:
    """Reserve one attempt for run_id. Returns the attempt number, or None when no ledger is configured."""
    path = ledger_path(cfg)
    if path is None:
        return None
    c = cfg["tc3"]
    session = session if session is not None else os.environ.get("TC3_SESSION", "")
    with _locked(path):
        st = state(path)
        if not session or st["sessions"].get(session, {}).get("status") != "open":
            raise LedgerStop(f"{run_id}: no open GPU session ({session or 'TC3_SESSION unset'}); "
                             f"Stage B commands run only through scripts/tc3_launch.py")
        mine = {n: a for (i, n), a in st["attempts"].items() if i == run_id}
        if any(a["status"] == "open" for a in mine.values()):
            raise LedgerStop(f"{run_id}: an attempt is still outstanding; duplicate reservation refused")
        if any(a["status"] == "done" for a in mine.values()):
            raise LedgerStop(f"{run_id}: already completed; refusing to rerun silently")
        if mine and not c.get("ledger_retry", False):
            raise LedgerStop(f"{run_id}: a previous attempt failed (still charged); rerun needs tc3.ledger_retry=true")
        if kind in CAPPED and st["campaigns"] + campaigns > int(c["cap_campaigns"]):
            raise LedgerStop(f"cap: {st['campaigns']} + {campaigns} > {c['cap_campaigns']} "
                             f"training/replay campaign-equivalents")
        n = len(mine) + 1
        _append(path, event="reserve", id=run_id, attempt=n, kind=kind, campaigns=int(campaigns), session=session)
        return n


def record(cfg, run_id: str, actual: int, seconds: float, status: str = "done") -> None:
    """Close the outstanding attempt of run_id. The charge stays max(reserved, actual)."""
    path = ledger_path(cfg)
    if path is None:
        return
    with _locked(path):
        st = state(path)
        open_ = [(n, a) for (i, n), a in st["attempts"].items() if i == run_id and a["status"] == "open"]
        if not open_:
            raise LedgerStop(f"{run_id}: no outstanding attempt to close")
        n, a = open_[0]
        _append(path, event="close", id=run_id, attempt=n, kind=a["kind"], campaigns=int(actual),
                seconds=float(seconds), status=status, session=a["session"])


# ----- GPU sessions (called by the launcher) -----------------------------------------------------------------------
def open_session(path: Path, cap_s: float, alloc_s: float, sid: str, now: float, t_start: float) -> float:
    """Admit a session whose clock started at t_start (job start). Returns the granted allocation in seconds, counted
    from t_start; the request is shrunk to the remaining budget and refused below 2 * (margin + grace)."""
    with _locked(path):
        st = state(path)
        if sid in st["sessions"]:
            raise LedgerStop(f"session {sid} already exists")
        remaining = float(cap_s) - st["seconds"]
        grant = min(float(alloc_s), remaining)
        need = (now - t_start) + PROLOG_MARGIN_S + KILL_GRACE_S
        if grant < max(need, 2 * (PROLOG_MARGIN_S + KILL_GRACE_S)):
            _append(path, event="session_open", id=sid, seconds=0.0, note=f"refused: remaining {remaining:.0f} s")
            _append(path, event="session_close", id=sid, seconds=(now - t_start) + PROLOG_MARGIN_S,
                    status="refused")
            raise LedgerStop(f"GPU cap: {st['seconds']:.0f} s charged or allocated, remaining {remaining:.0f} s < "
                             f"minimum session")
        _append(path, event="session_open", id=sid, seconds=grant, note=f"t_start={t_start:.3f}")
        return grant


def close_session(path: Path, sid: str, now: float, t_start: float, status: str) -> float:
    """Charge measured wall time since job start plus the prolog margin; mark the session's open attempts as failed
    (they stay charged at their reservation)."""
    charged = (now - t_start) + PROLOG_MARGIN_S
    with _locked(path):
        st = state(path)
        if st["sessions"].get(sid, {}).get("status") != "open":
            raise LedgerStop(f"session {sid} is not open")
        for (i, n), a in st["attempts"].items():
            if a["session"] == sid and a["status"] == "open":
                _append(path, event="close", id=i, attempt=n, kind=a["kind"], campaigns=0, status=f"failed:{status}",
                        session=sid)
        _append(path, event="session_close", id=sid, seconds=charged, status=status)
    return charged


def reconcile_dead_session(path: Path, sid: str) -> None:
    """For a session whose launcher died (no close event): charge the full allocation and fail its open attempts."""
    with _locked(path):
        st = state(path)
        s = st["sessions"].get(sid)
        if s is None or s["status"] != "open":
            raise LedgerStop(f"session {sid} is not open")
        for (i, n), a in st["attempts"].items():
            if a["session"] == sid and a["status"] == "open":
                _append(path, event="close", id=i, attempt=n, kind=a["kind"], campaigns=0,
                        status="failed:interrupted", session=sid)
        _append(path, event="session_close", id=sid, seconds=s["alloc"], status="interrupted_reconciled")

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).parent).decode().strip()
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def write_run(out: Path, cfg: dict, train_log: pd.DataFrame, eval_df: pd.DataFrame, summary: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    train_log.to_csv(out / "train_log.csv", index=False)
    eval_df.to_csv(out / "eval_episodes.csv", index=False)
    summary = {**summary, "config_hash": config_hash(cfg), "git_commit": git_commit()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

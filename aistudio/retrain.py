"""Scheduled retraining checks. `check` says whether a retrain is due because the dataset content
changed, and whether the daily run budget allows it. It only decides and reports; a scheduler runs the
training. Exit codes used by the CLI: 0 retrain now, 1 not needed, 3 needed but blocked by budget.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from aistudio.data.io import read_records
from aistudio.data.versioning import content_hash


def _ts(now: _dt.datetime) -> str:
    return now.astimezone(_dt.timezone.utc).isoformat(timespec="seconds")


def runs_in_window(state_file: Path, now: _dt.datetime, hours: float = 24.0) -> int:
    if not state_file.exists():
        return 0
    stamps = json.loads(state_file.read_text(encoding="utf-8")).get("runs", [])
    cutoff = now - _dt.timedelta(hours=hours)
    return sum(1 for s in stamps if _dt.datetime.fromisoformat(s) >= cutoff)


def check(run_dir: str | Path, dataset: str | Path, state_file: str | Path, *, max_runs_per_day: int = 1,
          now: _dt.datetime | None = None) -> dict:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    run = Path(run_dir)
    trained_on = json.loads((run / "result.json").read_text(encoding="utf-8")).get("data_hash")
    current = content_hash(read_records(dataset))
    changed = trained_on != current
    used = runs_in_window(Path(state_file), now)
    if not changed:
        return {"decision": "not_needed", "reason": "dataset content matches the one the run was trained on",
                "trained_on": trained_on, "current": current, "runs_last_24h": used, "exit_code": 1}
    if used >= max_runs_per_day:
        return {"decision": "blocked_by_budget", "reason": f"{used} run(s) in the last 24 hours; limit is {max_runs_per_day}",
                "trained_on": trained_on, "current": current, "runs_last_24h": used, "exit_code": 3}
    return {"decision": "retrain", "reason": "dataset content changed since the run was trained",
            "trained_on": trained_on, "current": current, "runs_last_24h": used, "exit_code": 0}


def record_run(state_file: str | Path, now: _dt.datetime | None = None) -> None:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    f = Path(state_file)
    f.parent.mkdir(parents=True, exist_ok=True)
    stamps = json.loads(f.read_text(encoding="utf-8")).get("runs", []) if f.exists() else []
    stamps.append(_ts(now))
    f.write_text(json.dumps({"runs": stamps[-100:]}, indent=2), encoding="utf-8")

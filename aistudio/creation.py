"""Guided creation: data check, plan, train, evaluate. Each step names its cost (zero, local) and what
it changes. Nothing is promoted here; promotion stays a separate, explicit command.

The good-data check reports problems in plain words, and a failing check stops the flow before any
training. Test accuracy is not shown (see flow.run)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from aistudio.data import read_records
from aistudio.data.quality import quality_flags
from aistudio.flow import FlowRefused, plan, run
from aistudio.profiles import resolve

MIN_PER_LABEL_FAIL = 5
MIN_PER_LABEL_WARN = 20
IMBALANCE_WARN = 10.0


def good_data_check(recs) -> dict[str, Any]:
    problems, warnings = [], []
    counts = Counter(r.label for r in recs)
    if len(counts) < 2:
        problems.append("need at least two labels")
    if counts:
        least = min(counts.values())
        most = max(counts.values())
        if least < MIN_PER_LABEL_FAIL:
            problems.append(f"a label has only {least} example(s); add at least {MIN_PER_LABEL_FAIL}")
        elif least < MIN_PER_LABEL_WARN:
            warnings.append(f"a label has only {least} example(s); {MIN_PER_LABEL_WARN} or more is safer")
        if least and most / least > IMBALANCE_WARN:
            warnings.append(f"labels are unbalanced ({most} vs {least}); consider class_weight = balanced")
    if len(recs) < 40:
        warnings.append(f"only {len(recs)} examples in total")
    flags = Counter(f for row in quality_flags(recs) for f in row["flags"])
    for f in ("empty", "label_conflict", "duplicate"):
        if flags.get(f):
            warnings.append(f"{flags[f]} example(s) flagged '{f}'; see `quality`")
    return {"pass": not problems, "problems": problems, "warnings": warnings,
            "label_counts": dict(sorted(counts.items())), "flag_counts": dict(flags),
            "noise_estimate": "not run; use `noise-review` for a label-noise estimate"}


def create(profile: str, data: str, run_dir: str | Path, *, dry_run: bool = False,
           overrides: dict | None = None) -> dict[str, Any]:
    from aistudio.security.gate import gate
    if not dry_run:
        gate("train", str(run_dir))
    steps = []
    recs = read_records(data)
    check = good_data_check(recs)
    steps.append({"step": "data check", "cost": 0, "changes": "nothing", "result": check})
    if not check["pass"]:
        return {"stopped_at": "data check", "steps": steps, "cost": 0}
    cfg = resolve(profile, overrides or {})
    p = plan(cfg, data)
    steps.append({"step": "plan", "cost": 0, "changes": "nothing", "result": p.as_dict()})
    if p.problems:
        return {"stopped_at": "plan", "steps": steps, "cost": 0}
    if dry_run:
        return {"stopped_at": "dry run (no training)", "steps": steps, "cost": 0}
    try:
        res = run(cfg, data, run_dir)
    except FlowRefused as exc:
        return {"stopped_at": "plan", "error": str(exc), "steps": steps, "cost": 0}
    steps.append({"step": "train and validate", "cost": 0, "changes": f"writes a run to {run_dir}",
                  "result": {k: res[k] for k in ("status", "steps", "best_val_loss", "val_accuracy")}})
    steps.append({"step": "promote", "cost": 0, "changes": "not done",
                  "result": "promotion is a separate, explicit step: `versions tag` after review"})
    return {"stopped_at": None, "steps": steps, "cost": 0, "run_dir": str(run_dir)}

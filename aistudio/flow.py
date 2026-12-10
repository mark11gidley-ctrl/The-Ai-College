"""Training flow: plan and dry run, guarded run with a post-run eval, and promotion that is blocked
when the new model is worse than the active one. Warm start is refused unless the label set and
featurizer match exactly.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aistudio.config import RunConfig
from aistudio.data import read_records, stratified_split
from aistudio.eval import evaluate_run
from aistudio.train import train

BYTES_PER_WEIGHT = 4
WEIGHT_BUFFERS = 4
SECONDS_PER_STEP_PER_16 = 0.0065   # measured on the benchmark machine, batch 16; a rough guide only


class FlowRefused(RuntimeError):
    """A safety or policy check stopped the run before any training. Message says what to change."""


@dataclass
class Plan:
    config: RunConfig
    n_train: int
    n_val: int
    n_test: int
    labels: list[str]
    memory_mb: float
    seconds_estimate: float
    cost: float
    problems: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {"n_train": self.n_train, "n_val": self.n_val, "n_test": self.n_test, "labels": self.labels,
                "memory_mb_estimate": self.memory_mb, "seconds_estimate": round(self.seconds_estimate, 1),
                "cost": self.cost, "cost_note": "local run: cost is zero" if self.cost == 0 else "",
                "problems": self.problems}


def _hash_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(cfg: RunConfig, data_path: str | Path, *, max_memory_mb: int = 0) -> Plan:
    from aistudio.data.schema import DataValidationError
    problems: list[str] = []
    try:
        recs = read_records(data_path)
    except DataValidationError as exc:
        return Plan(config=cfg, n_train=0, n_val=0, n_test=0, labels=[], memory_mb=0.0, seconds_estimate=0.0,
                    cost=0.0, problems=[str(e) for e in exc.errors])
    if not recs:
        problems.append("no records in the data file")
    labels = sorted({r.label for r in recs})
    if len(labels) < 2:
        problems.append("training needs at least two labels")
    splits = stratified_split(recs, val=cfg.split.val, test=cfg.split.test, seed=cfg.split.seed) if recs else None
    n_train = len(splits.train) if splits else 0
    memory = len(labels) * cfg.train.n_features * BYTES_PER_WEIGHT * WEIGHT_BUFFERS / 1e6
    if max_memory_mb and memory > max_memory_mb:
        problems.append(f"estimated memory {memory:.1f} MB is above compute.max_memory_mb={max_memory_mb}; "
                        f"lower n_features or raise the limit")
    steps = math.ceil(n_train / cfg.train.batch_size) * cfg.train.epochs
    seconds = steps * SECONDS_PER_STEP_PER_16 * (cfg.train.batch_size / 16)
    return Plan(config=cfg, n_train=n_train, n_val=len(splits.val) if splits else 0,
                n_test=len(splits.test) if splits else 0, labels=labels, memory_mb=round(memory, 2),
                seconds_estimate=seconds, cost=0.0, problems=problems)


def run(cfg: RunConfig, data_path: str | Path, run_dir: str | Path, *, max_memory_mb: int = 0,
        warm_start: str | Path | None = None, report_test: bool = False) -> dict[str, Any]:
    """Guarded run: refuses before training if the plan has problems, then evaluates on val and test."""
    p = plan(cfg, data_path, max_memory_mb=max_memory_mb)
    if p.problems:
        raise FlowRefused("; ".join(p.problems))
    recs = read_records(data_path)
    splits = stratified_split(recs, val=cfg.split.val, test=cfg.split.test, seed=cfg.split.seed)
    res = train(cfg, splits, run_dir, data_hash=_hash_file(data_path), warm_start=warm_start)
    val = evaluate_run(run_dir, splits.val, use_cache=False)
    out = {"status": res.status, "steps": res.steps, "best_val_loss": res.best_val_loss,
           "val_accuracy": round(val["metrics"]["accuracy"], 4),
           "warm_started": warm_start is not None, "plan": p.as_dict()}
    if report_test:  # test accuracy is reported only when asked, and should be reported once, at the end
        test = evaluate_run(run_dir, splits.test, use_cache=False)
        out["test_accuracy"] = round(test["metrics"]["accuracy"], 4)
        out["test_reported"] = True
    return out


def promotion_check(registry, name: str, version: int, *, tolerance: float = 0.0) -> dict[str, Any]:
    """Compare a version's eval accuracy with the production version. Blocked when it is lower by more
    than the tolerance. A version with no production model to compare with is allowed."""
    entry = registry.get(name, version)
    new = (entry.get("eval") or {}).get("metrics", {}).get("accuracy")
    if new is None:
        return {"allowed": False, "reason": f"{name} v{version} has no eval result; run `eval` and attach it first"}
    prod = registry.production_version(name)
    if prod is None or prod == version:
        return {"allowed": True, "reason": "no production model to compare with", "new": new}
    old = (registry.get(name, prod).get("eval") or {}).get("metrics", {}).get("accuracy")
    if old is None:
        return {"allowed": False, "reason": f"production v{prod} has no eval result to compare with"}
    if new < old - tolerance:
        return {"allowed": False, "reason": f"regression: v{version} accuracy {new:.4f} is below production "
                                             f"v{prod} {old:.4f} by more than {tolerance}", "new": new, "old": old}
    return {"allowed": True, "reason": f"v{version} {new:.4f} vs production v{prod} {old:.4f}",
            "new": new, "old": old}


def promote(registry, name: str, version: int, *, actor: str, tolerance: float = 0.0, reason: str = "") -> dict:
    check = promotion_check(registry, name, version, tolerance=tolerance)
    if not check["allowed"]:
        raise FlowRefused(check["reason"])
    registry.promote(name, version, actor=actor, reason=reason or check["reason"])
    return check

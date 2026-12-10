"""General training profiles: one-click starting points for any labelled text.

A profile is a versioned, declarative object. Changing a profile's values means bumping its
version, so old runs can say which version they used. Profiles accept any dataset that passes
validation and do not restrict label names.

Defaults were chosen on validation accuracy only (see `bench`), never on test accuracy.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aistudio.config import RunConfig, default_config

BYTES_PER_WEIGHT = 4          # float32
WEIGHT_BUFFERS = 4            # W, AdamW m, AdamW v, gradient


@dataclass(frozen=True)
class Profile:
    name: str
    version: int
    intent: str
    ngram_max: int
    n_features: int
    batch_size: int
    lr: float
    epochs: int
    patience: int
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    split_val: float = 0.15
    split_test: float = 0.15
    split_seed: int = 0
    # Sweep budget: an empty grid means no sweep. A grid is run with `sweep` and selected on validation.
    sweep_grid: dict[str, list] = field(default_factory=dict)
    sweep_seeds: int = 1
    cache: str = "mmap"           # feature cache is memory-mapped on read in every profile
    notes: str = ""
    # Phase 2 options. Left out of profile_hash at their defaults, so existing profile hashes do not change.
    optimizer: str = "adamw"
    restore_best: bool = False
    label_smoothing: float = 0.0
    class_weight: str = "none"

    def train_overrides(self) -> dict[str, Any]:
        return {"batch_size": self.batch_size, "lr": self.lr, "epochs": self.epochs,
                "patience": self.patience, "weight_decay": self.weight_decay,
                "scheduler": self.scheduler, "ngram_max": self.ngram_max, "n_features": self.n_features,
                "optimizer": self.optimizer, "restore_best": self.restore_best,
                "label_smoothing": self.label_smoothing, "class_weight": self.class_weight}


PROFILES: dict[str, Profile] = {p.name: p for p in [
    Profile(
        name="baseline-fast", version=1,
        intent="Quick first result on any labelled text.",
        ngram_max=1, n_features=2 ** 14, batch_size=32, lr=0.05, epochs=5, patience=2,
        notes="Measured with bench (3 seeds, validation): 85.0% ± 0.4 on the benchmark, the best of the four profiles."),
    Profile(
        name="balanced", version=1,
        intent="Tuned default. Use this unless you have a reason not to.",
        ngram_max=2, n_features=2 ** 16, batch_size=16, lr=0.05, epochs=10, patience=3,
        notes="Matches the current RunConfig defaults. Measured with bench (3 seeds, validation): 81.1% ± 0.5. Lower than baseline-fast on the benchmark; see docs."),
    Profile(
        name="balanced-v2", version=2,
        intent="balanced with best-epoch restore and lazy AdamW. Proposed; `balanced` is unchanged.",
        ngram_max=2, n_features=2 ** 16, batch_size=16, lr=0.05, epochs=10, patience=3,
        optimizer="lazy_adamw", restore_best=True,
        notes="Validation only, 3 seeds: 85.9% ± 0.4 (restore_best with lazy_adamw) versus 81.1% ± 0.5 for balanced v1. Selection used the validation split, so these numbers are optimistic; a test run is needed before any claim."),
    Profile(
        name="thorough", version=1,
        intent="More search for better quality. Slower.",
        ngram_max=2, n_features=2 ** 16, batch_size=16, lr=0.05, epochs=15, patience=4,
        sweep_grid={"lr": [0.02, 0.05, 0.1], "weight_decay": [0.0, 1e-4, 1e-2]}, sweep_seeds=3,
        notes="3-gram is excluded until it is measured with several seeds."),
    Profile(
        name="low-memory", version=1,
        intent="Runs on small machines.",
        ngram_max=1, n_features=2 ** 14, batch_size=8, lr=0.05, epochs=10, patience=3,
        notes="Measured with bench (3 seeds, validation): 81.9% ± 0.7 on the benchmark. No sweep."),
]}


def list_profiles() -> list[Profile]:
    return [PROFILES[k] for k in sorted(PROFILES)]


def get_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[name]


def resolve(name: str, overrides: dict[str, Any] | None = None) -> RunConfig:
    """Profile values plus explicit overrides (overrides win). Returns a validated RunConfig."""
    p = get_profile(name)
    train = p.train_overrides()
    train.update(overrides or {})
    split = {"val": p.split_val, "test": p.split_test, "seed": p.split_seed}
    return default_config(name=p.name, train=train, split=split)


def estimate_memory_mb(name: str, n_classes: int) -> float:
    """Approximate resident memory for the weights and optimiser state, in megabytes.
    The feature cache is memory-mapped, so it is not counted here."""
    p = get_profile(name)
    return round(n_classes * p.n_features * BYTES_PER_WEIGHT * WEIGHT_BUFFERS / 1e6, 2)


def profile_hash(name: str) -> str:
    p = get_profile(name)
    fields = {k: getattr(p, k) for k in sorted(p.__dataclass_fields__)}
    defaults = {"optimizer": "adamw", "restore_best": False, "label_smoothing": 0.0, "class_weight": "none"}
    for k, d in defaults.items():
        if fields.get(k) == d:
            fields.pop(k, None)  # keeps hashes of profiles written before these fields existed
    raw = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def describe(name: str, n_classes: int | None = None) -> dict[str, Any]:
    p = get_profile(name)
    out = {"name": p.name, "version": p.version, "hash": profile_hash(name), "intent": p.intent,
           "featurizer": {"ngram_max": p.ngram_max, "n_features": p.n_features},
           "training": p.train_overrides(),
           "split": {"val": p.split_val, "test": p.split_test, "seed": p.split_seed},
           "sweep": {"grid": p.sweep_grid, "seeds": p.sweep_seeds} if p.sweep_grid else None,
           "cache": p.cache, "notes": p.notes}
    if n_classes:
        out["memory_mb_estimate"] = estimate_memory_mb(name, n_classes)
    return out


def train_profile(name: str, data_path: str | Path, run_dir: str | Path, *, seed: int | None = None,
                  overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train with a profile through the same path as every other run."""
    import hashlib as _h

    from aistudio.data import read_records, stratified_split
    from aistudio.train import train

    p = get_profile(name)
    recs = read_records(data_path)
    if not recs:
        raise ValueError(f"{data_path}: no records")
    cfg_over = dict(overrides or {})
    if seed is not None:
        cfg_over["seed"] = seed
    cfg = resolve(name, cfg_over)
    digest = _h.sha256(Path(data_path).read_bytes()).hexdigest()
    splits = stratified_split(recs, val=p.split_val, test=p.split_test, seed=p.split_seed)
    res = train(cfg, splits, run_dir, data_hash=digest)
    return {"profile": name, "profile_version": p.version, "status": res.status, "steps": res.steps,
            "best_val_loss": res.best_val_loss, "labels": res.labels, "data_hash": digest}


def add_commands(sub) -> None:
    pr = sub.add_parser("profiles", help="general training profiles: list, show, train")
    act = pr.add_subparsers(dest="action", required=True)
    ls = act.add_parser("list"); ls.add_argument("--json", action="store_true"); ls.set_defaults(fn=_cmd_list)
    sh = act.add_parser("show"); sh.add_argument("name"); sh.add_argument("--classes", type=int)
    sh.add_argument("--json", action="store_true"); sh.set_defaults(fn=_cmd_show)
    tr = act.add_parser("train"); tr.add_argument("name"); tr.add_argument("data"); tr.add_argument("run_dir")
    tr.add_argument("--seed", type=int); tr.set_defaults(fn=_cmd_train)


def _cmd_list(args) -> int:
    rows = [describe(p.name) for p in list_profiles()]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"{r['name']:<14} v{r['version']}  {r['intent']}")
    return 0


def _cmd_show(args) -> int:
    print(json.dumps(describe(args.name, args.classes), indent=2))
    return 0


def _cmd_train(args) -> int:
    print(json.dumps(train_profile(args.name, args.data, args.run_dir, seed=args.seed), indent=2, default=str))
    return 0

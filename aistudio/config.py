"""Versioned, validated run configuration.

Every training run is described by one RunConfig. The canonical hash of the
config is stored with the run, so any result can be traced back to the exact
settings that produced it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_VERSION = 1

SCHEDULERS = ("constant", "linear", "cosine")
PRECISIONS = ("fp32", "fp16_emulated")
MODELS = ("logreg",)  # the config trainer; PyTorch families train through `family train-torch`

SECRET_HINTS = ("password", "secret", "token", "api_key", "apikey", "private_key")
ENV_REF = re.compile(r"^\$\{env:([A-Z_][A-Z0-9_]*)\}$")


class ConfigError(ValueError):
    """Raised with the dotted path of the offending field."""


@dataclass
class SplitConfig:
    val: float = 0.1
    test: float = 0.1
    seed: int = 0
    stratify: bool = True


@dataclass
class TrainConfig:
    lr: float = 0.05
    weight_decay: float = 1e-4
    epochs: int = 10
    batch_size: int = 16
    warmup_steps: int = 0
    scheduler: str = "cosine"
    grad_clip: float = 1.0
    grad_accum: int = 1
    precision: str = "fp32"
    checkpoint_every_steps: int = 0  # 0 = checkpoint only at epoch ends
    keep_top_k: int = 2
    patience: int = 3
    spike_factor: float = 4.0
    seed: int = 0
    ngram_max: int = 2
    n_features: int = 2 ** 16
    # Added in Phase 2. Defaults are left out of config_hash, so existing configs keep their hash.
    optimizer: str = "adamw"            # "adamw" (dense) or "lazy_adamw" (updates only features seen in the batch)
    label_smoothing: float = 0.0        # 0 disables; must be in [0, 0.5)
    class_weight: str = "none"          # "none" or "balanced" (inverse class frequency on the training split)
    restore_best: bool = False          # save the best-validation-loss epoch's weights, not the last epoch's


OPTIMIZERS = ("adamw", "lazy_adamw")
CLASS_WEIGHTS = ("none", "balanced")
_HASH_OMIT_IF_DEFAULT = {"optimizer": "adamw", "label_smoothing": 0.0, "class_weight": "none", "restore_best": False}


@dataclass
class EvalConfig:
    metrics: list[str] = field(default_factory=lambda: ["accuracy", "macro_f1"])
    regression_prompts: str | None = None
    safety_probes: str | None = None
    cache: bool = True


@dataclass
class HardwareConfig:
    device: str = "cpu"
    gpu_hourly_rate: float = 0.0
    budget_limit: float | None = None


@dataclass
class RunConfig:
    config_version: int = CONFIG_VERSION
    name: str = "run"
    model: str = "logreg"
    dataset_hash: str = ""
    split: SplitConfig = field(default_factory=SplitConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    tags: list[str] = field(default_factory=list)

    # ----- construction -------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunConfig":
        if not isinstance(raw, dict):
            raise ConfigError("config: must be a mapping")
        _reject_secrets(raw, "config")
        version = raw.get("config_version", CONFIG_VERSION)
        if version != CONFIG_VERSION:
            raise ConfigError(f"config_version: {version} is not supported (expected {CONFIG_VERSION})")
        cfg = cls(
            config_version=version,
            name=_str(raw, "name", "run", "config.name"),
            model=_choice(raw, "model", MODELS, "logreg", "config.model"),
            dataset_hash=_str(raw, "dataset_hash", "", "config.dataset_hash"),
            split=_build(SplitConfig, raw.get("split"), "config.split"),
            train=_build(TrainConfig, raw.get("train"), "config.train"),
            eval=_build(EvalConfig, raw.get("eval"), "config.eval"),
            hardware=_build(HardwareConfig, raw.get("hardware"), "config.hardware"),
            tags=[str(t) for t in raw.get("tags", [])],
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | os.PathLike) -> "RunConfig":
        text = Path(path).read_text(encoding="utf-8")
        raw = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
        return cls.from_dict(_expand_env(raw or {}))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def dump(self, path: str | os.PathLike) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=True), encoding="utf-8")

    def config_hash(self) -> str:
        d = self.to_dict()
        for key, default in _HASH_OMIT_IF_DEFAULT.items():
            if d["train"].get(key) == default:
                d["train"].pop(key, None)  # keeps hashes of configs written before these fields existed
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ----- validation ---------------------------------------------------
    def validate(self) -> None:
        t, s = self.train, self.split
        _check(0 < t.lr <= 10, "config.train.lr", "must be in (0, 10]")
        _check(t.weight_decay >= 0, "config.train.weight_decay", "must be >= 0")
        _check(t.epochs >= 1, "config.train.epochs", "must be >= 1")
        _check(t.batch_size >= 1, "config.train.batch_size", "must be >= 1")
        _check(t.warmup_steps >= 0, "config.train.warmup_steps", "must be >= 0")
        _check(t.scheduler in SCHEDULERS, "config.train.scheduler", f"must be one of {SCHEDULERS}")
        _check(t.grad_clip >= 0, "config.train.grad_clip", "must be >= 0 (0 disables clipping)")
        _check(t.grad_accum >= 1, "config.train.grad_accum", "must be >= 1")
        _check(t.precision in PRECISIONS, "config.train.precision", f"must be one of {PRECISIONS}")
        _check(t.checkpoint_every_steps >= 0, "config.train.checkpoint_every_steps", "must be >= 0")
        _check(t.keep_top_k >= 1, "config.train.keep_top_k", "must be >= 1")
        _check(t.patience >= 0, "config.train.patience", "must be >= 0")
        _check(t.spike_factor > 1, "config.train.spike_factor", "must be > 1")
        _check(t.ngram_max in (1, 2, 3), "config.train.ngram_max", "must be 1, 2 or 3")
        _check(t.n_features >= 256, "config.train.n_features", "must be >= 256")
        _check(t.optimizer in OPTIMIZERS, "config.train.optimizer", f"must be one of {OPTIMIZERS}")
        _check(0 <= t.label_smoothing < 0.5, "config.train.label_smoothing", "must be in [0, 0.5)")
        _check(t.class_weight in CLASS_WEIGHTS, "config.train.class_weight", f"must be one of {CLASS_WEIGHTS}")
        _check(0 <= s.val < 1 and 0 <= s.test < 1, "config.split", "val and test fractions must be in [0, 1)")
        _check(s.val + s.test < 1, "config.split", "val + test must be < 1")
        h = self.hardware
        _check(h.gpu_hourly_rate >= 0, "config.hardware.gpu_hourly_rate", "must be >= 0")
        _check(h.budget_limit is None or h.budget_limit >= 0, "config.hardware.budget_limit", "must be >= 0")
        e = self.eval
        _check(all(isinstance(m, str) for m in e.metrics), "config.eval.metrics", "must be a list of names")


# ----- helpers ----------------------------------------------------------
def _check(ok: bool, path: str, msg: str) -> None:
    if not ok:
        raise ConfigError(f"{path}: {msg}")


def _str(raw: dict, key: str, default: str, path: str) -> str:
    v = raw.get(key, default)
    if not isinstance(v, str):
        raise ConfigError(f"{path}: must be a string")
    return v


def _choice(raw: dict, key: str, choices: tuple, default: str, path: str) -> str:
    v = raw.get(key, default)
    if v not in choices:
        raise ConfigError(f"{path}: must be one of {choices}, got {v!r}")
    return v


def _type_ok(default: Any, value: Any) -> bool:
    """True if `value` may stand in for a field whose default is `default`.

    None defaults accept anything; floats accept ints; bools never stand in for numbers.
    """
    if default is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, type(default))


def _build(cls, raw: Any, path: str):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: must be a mapping")
    known = {f for f in cls.__dataclass_fields__}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s) {unknown}; valid fields are {sorted(known)}")
    defaults = cls()
    kwargs = {}
    for k, v in raw.items():
        if v is not None and not _type_ok(getattr(defaults, k), v):
            default = getattr(defaults, k)
            raise ConfigError(f"{path}.{k}: expected {type(default).__name__}, got {type(v).__name__}")
        kwargs[k] = v
    obj = cls(**kwargs)
    if isinstance(obj, TrainConfig):
        obj.lr = float(obj.lr)
    if isinstance(obj, HardwareConfig) and obj.budget_limit is not None:
        obj.budget_limit = float(obj.budget_limit)
    return obj


def _reject_secrets(node: Any, path: str) -> None:
    """Secrets must come from the environment, never from a committed config."""
    if isinstance(node, dict):
        for k, v in node.items():
            kp = f"{path}.{k}"
            if any(h in str(k).lower() for h in SECRET_HINTS) and isinstance(v, str) and v and not ENV_REF.match(v):
                raise ConfigError(f"{kp}: looks like a secret; use ${{env:NAME}} instead of a literal value")
            _reject_secrets(v, kp)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _reject_secrets(v, f"{path}[{i}]")


def _expand_env(node: Any) -> Any:
    """Resolve ${env:NAME} references; a missing variable is an error."""
    if isinstance(node, dict):
        return {k: _expand_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_env(v) for v in node]
    if isinstance(node, str):
        m = ENV_REF.match(node)
        if m:
            if m.group(1) not in os.environ:
                raise ConfigError(f"environment variable {m.group(1)} is not set")
            return os.environ[m.group(1)]
    return node


def default_config(**overrides: Any) -> RunConfig:
    raw = copy.deepcopy(asdict(RunConfig()))
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k].update(v)
        else:
            raw[k] = v
    return RunConfig.from_dict(raw)

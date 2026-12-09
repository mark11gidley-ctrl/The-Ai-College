"""Dataset classification, per-dataset policy, and retention.

Every dataset file has a sidecar `<file>.meta.json`. A dataset with no sidecar is
unclassified, and training refuses it until it is classified. The defaults are chosen to
err on the side of privacy:

- sensitive: 90-day retention, never used for training unless allow_training is set,
  never sent to hosted APIs or cloud backends (allow_remote false).
- scraped: training allowed, but a PII scan is required first (see `data scan-pii`).
- public, original: training allowed; remote use allowed for public only.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any

CLASSES = ("public", "original", "sensitive", "scraped")
SENSITIVE_RETENTION_DAYS = 90


class PolicyError(RuntimeError):
    pass


def meta_path(data_path: str | Path) -> Path:
    p = Path(data_path)
    return p.with_name(p.name + ".meta.json")


def read_meta(data_path: str | Path) -> dict[str, Any] | None:
    mp = meta_path(data_path)
    return json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None


def write_meta(data_path: str | Path, classification: str, *, retention_days: int | None = None,
               allow_training: bool | None = None, allow_remote: bool | None = None,
               source_url: str | None = None, now: _dt.datetime | None = None) -> dict[str, Any]:
    if classification not in CLASSES:
        raise PolicyError(f"classification must be one of {CLASSES}")
    now = now or _dt.datetime.now(_dt.timezone.utc)
    sensitive = classification == "sensitive"
    if retention_days is None and sensitive:
        retention_days = SENSITIVE_RETENTION_DAYS
    if allow_training is None:
        allow_training = not sensitive
    if allow_remote is None:
        allow_remote = classification == "public"
    meta = {
        "classification": classification,
        "retention_days": retention_days,
        "allow_training": bool(allow_training),
        "allow_remote": bool(allow_remote),
        "source_url": source_url,
        "classified_at": now.isoformat(timespec="seconds"),
    }
    meta_path(data_path).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def check_training(meta: dict[str, Any] | None, *, allow_sensitive_flag: bool = False) -> None:
    if meta is None:
        raise PolicyError("dataset is unclassified; run `aistudio data classify` first")
    if not meta["allow_training"] and not (allow_sensitive_flag and meta["classification"] == "sensitive"):
        raise PolicyError(
            f"dataset is {meta['classification']} and allow_training is false; "
            "re-classify with --allow-training, or pass --allow-sensitive for this run"
        )


def check_remote(meta: dict[str, Any] | None) -> None:
    if meta is None or not meta["allow_remote"]:
        raise PolicyError("dataset may not be sent to hosted APIs or cloud backends")


def is_expired(meta: dict[str, Any] | None, now: _dt.datetime | None = None) -> bool:
    if not meta or not meta.get("retention_days"):
        return False
    now = now or _dt.datetime.now(_dt.timezone.utc)
    classified = _dt.datetime.fromisoformat(meta["classified_at"])
    return now - classified > _dt.timedelta(days=meta["retention_days"])

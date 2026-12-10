"""API keys for the local server: random tokens shown once, stored as SHA-256 hashes only.

Each key has scopes, an expiry and a revocation flag. A per-key token-bucket rate limit applies.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

SCOPES = ("read", "classify", "train", "eval", "register", "promote")


class KeyError_(Exception):
    pass


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"keys": {}}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def issue(path: str | Path, name: str, scopes: list[str], days: int = 30) -> str:
    bad = [s for s in scopes if s not in SCOPES]
    if bad:
        raise KeyError_(f"unknown scope(s) {bad}; choose from {list(SCOPES)}")
    if not 1 <= days <= 365:
        raise KeyError_("expiry must be between 1 and 365 days")
    p = Path(path)
    data = _load(p)
    if any(k["name"] == name and not k["revoked"] for k in data["keys"].values()):
        raise KeyError_(f"an active key named {name!r} already exists; revoke it first")
    token = "ais_" + secrets.token_urlsafe(32)
    data["keys"][_hash(token)[:16]] = {
        "name": name, "hash": _hash(token), "scopes": sorted(scopes), "revoked": False,
        "created": _now().isoformat(timespec="seconds"),
        "expires": (_now() + _dt.timedelta(days=days)).isoformat(timespec="seconds"),
    }
    _save(p, data)
    return token  # shown once; only the hash is stored


def verify(path: str | Path, token: str, scope: str) -> dict:
    data = _load(Path(path))
    digest = _hash(token)
    for rec in data["keys"].values():
        if hmac.compare_digest(rec["hash"], digest):
            if rec["revoked"]:
                raise KeyError_("key revoked")
            if _now() >= _dt.datetime.fromisoformat(rec["expires"]):
                raise KeyError_("key expired")
            if scope not in rec["scopes"]:
                raise KeyError_(f"key lacks scope {scope!r}")
            return {"name": rec["name"], "scopes": rec["scopes"]}
    raise KeyError_("unknown key")


def revoke(path: str | Path, name: str) -> int:
    p = Path(path)
    data = _load(p)
    n = 0
    for rec in data["keys"].values():
        if rec["name"] == name and not rec["revoked"]:
            rec["revoked"] = True
            n += 1
    if n == 0:
        raise KeyError_(f"no active key named {name!r}")
    _save(p, data)
    return n


def listing(path: str | Path) -> list[dict]:
    return [{k: v for k, v in rec.items() if k != "hash"} for rec in _load(Path(path))["keys"].values()]


class RateLimiter:
    """Token bucket per key name. capacity tokens, refilled at rate per second."""

    def __init__(self, capacity: int = 60, rate: float = 1.0, clock=time.monotonic):
        self.capacity, self.rate, self.clock = capacity, rate, clock
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        tokens, last = self._buckets.get(key, (float(self.capacity), now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1:
            self._buckets[key] = (tokens, now)
            return False
        self._buckets[key] = (tokens - 1, now)
        return True

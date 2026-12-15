"""Local accounts for more than one person. Off by default: the solo admin default keeps working,
and nothing here is used unless someone adds accounts.

- Passwords: scrypt (from the standard library, no extra needed), 16-byte salt, stored as hash only.
- Sessions: random token shown once; only its SHA-256 is stored. Sessions expire.
- CSRF: a per-session token derived with HMAC from the session token. Forms must echo it.
- Throttling: MAX_FAILURES wrong passwords lock the account for LOCK_SECONDS.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

ROLES = ("viewer", "trainer", "admin")
MIN_PASSWORD = 12
MAX_FAILURES = 5
LOCK_SECONDS = 15 * 60
SESSION_SECONDS = 8 * 60 * 60
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}


_DUMMY_SALT = secrets.token_bytes(16)


class AccountError(ValueError):
    pass


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"users": {}, "sessions": {}}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)


def add_user(path: Path, name: str, password: str, role: str = "viewer", now: float | None = None) -> None:
    if role not in ROLES:
        raise AccountError(f"role must be one of {ROLES}")
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"password must be at least {MIN_PASSWORD} characters")
    data = _load(path)
    if name in data["users"]:
        raise AccountError(f"user '{name}' already exists")
    salt = secrets.token_bytes(16)
    data["users"][name] = {"role": role, "salt": base64.b64encode(salt).decode(),
                           "hash": base64.b64encode(_hash(password, salt)).decode(),
                           "disabled": False, "failures": 0, "locked_until": 0.0}
    _save(path, data)


def _user(data: dict, name: str) -> dict:
    if name not in data["users"]:
        raise AccountError(f"no such user '{name}'")
    return data["users"][name]


def set_disabled(path: Path, name: str, disabled: bool) -> None:
    data = _load(path)
    _user(data, name)["disabled"] = disabled
    if disabled:  # a disabled account keeps no live sessions
        data["sessions"] = {k: v for k, v in data["sessions"].items() if v["user"] != name}
    _save(path, data)


def reset_password(path: Path, name: str, new_password: str) -> None:
    if len(new_password) < MIN_PASSWORD:
        raise AccountError(f"password must be at least {MIN_PASSWORD} characters")
    data = _load(path)
    u = _user(data, name)
    salt = secrets.token_bytes(16)
    u.update(salt=base64.b64encode(salt).decode(), hash=base64.b64encode(_hash(new_password, salt)).decode(),
             failures=0, locked_until=0.0)
    data["sessions"] = {k: v for k, v in data["sessions"].items() if v["user"] != name}
    _save(path, data)


def list_users(path: Path) -> list[dict]:
    data = _load(path)
    return [{"name": n, "role": u["role"], "disabled": u["disabled"]} for n, u in sorted(data["users"].items())]


def login(path: Path, name: str, password: str, now: float | None = None) -> str | None:
    """Returns a session token, or None. Failures are counted; the account locks after MAX_FAILURES."""
    t = time.time() if now is None else now
    data = _load(path)
    u = data["users"].get(name)
    if u is None or u["disabled"]:
        _hash(password, _DUMMY_SALT)  # same work as a real check, so timing doesn't reveal which names exist
        return None
    if u["locked_until"] > t:
        return None
    salt = base64.b64decode(u["salt"])
    ok = hmac.compare_digest(_hash(password, salt), base64.b64decode(u["hash"]))
    if not ok:
        u["failures"] += 1
        if u["failures"] >= MAX_FAILURES:
            u["failures"], u["locked_until"] = 0, t + LOCK_SECONDS
        _save(path, data)
        return None
    u["failures"], u["locked_until"] = 0, 0.0
    token = secrets.token_urlsafe(32)
    data["sessions"][hashlib.sha256(token.encode()).hexdigest()] = {"user": name, "expires": t + SESSION_SECONDS}
    _save(path, data)
    return token


def _sid(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def session_user(path: Path, token: str, now: float | None = None) -> str | None:
    t = time.time() if now is None else now
    data = _load(path)
    s = data["sessions"].get(_sid(token))
    if not s or s["expires"] <= t:
        return None
    if data["users"].get(s["user"], {}).get("disabled"):
        return None
    return s["user"]


def logout(path: Path, token: str) -> None:
    data = _load(path)
    data["sessions"].pop(_sid(token), None)
    _save(path, data)


def csrf_token(session_token: str) -> str:
    return hmac.new(session_token.encode(), b"csrf", hashlib.sha256).hexdigest()


def verify_csrf(session_token: str, presented: str) -> bool:
    return hmac.compare_digest(csrf_token(session_token), presented or "")

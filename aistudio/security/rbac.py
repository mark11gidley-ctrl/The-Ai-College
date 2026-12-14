"""Role-based access: viewer, trainer, admin. Solo use still goes through the checks.

The current user comes from AISTUDIO_USER (default "owner"), or from the signed-in account when the
Studio runs with accounts. Roles come from .aistudio/roles.json, a JSON object {user: role}; the key "*" sets the role of anyone
not listed. A user
that file doesn't name, but who has a local account (.aistudio/accounts.json beside it), gets the
account's role; a disabled account gets no permissions. With neither file, the default user is admin,
so a solo installation works without setup. Denied attempts are written to the audit log.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PERMISSIONS = {
    "viewer": {"read"},
    "trainer": {"read", "train", "eval", "classify", "register"},
    "admin": {"read", "train", "eval", "classify", "register", "delete", "purge", "promote",
              "rollback", "encrypt", "configure"},
    "none": set(),  # a disabled account
}


class PermissionDenied(PermissionError):
    pass


def current_user(environ=None) -> str:
    env = os.environ if environ is None else environ
    return env.get("AISTUDIO_USER", "owner")


def _account_role(user: str, roles_file: Path) -> str | None:
    accounts = roles_file.with_name("accounts.json")
    if not accounts.exists():
        return None
    try:
        rec = json.loads(accounts.read_text(encoding="utf-8")).get("users", {}).get(user)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict):
        return None
    if rec.get("disabled"):
        return "none"
    return rec.get("role") if rec.get("role") in PERMISSIONS else None


def role_of(user: str, roles_file: str | Path) -> str:
    path = Path(roles_file)
    roles = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if not (roles and user in roles):
        account = _account_role(user, path)
        if account is not None:
            return account
    if roles is None:
        return "admin"  # solo default
    if user not in roles:
        # "*" sets the role of anyone not listed; a shared project sets it to "none" to stay private.
        default = roles.get("*", "viewer" if roles else "admin")
        if default not in PERMISSIONS:
            raise ValueError(f"unknown default role {default!r}")
        return default
    role = roles[user]
    if role not in PERMISSIONS:
        raise ValueError(f"unknown role {role!r} for {user}")
    return role


def require(permission: str, *, user: str, roles_file: str | Path, audit=None, target: str = "") -> str:
    role = role_of(user, roles_file)
    if permission in PERMISSIONS[role]:
        return role
    if audit is not None:
        audit.append(user, "denied", target or permission, {"permission": permission, "role": role})
    raise PermissionDenied(f"{user} ({role}) may not {permission}")

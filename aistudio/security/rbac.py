"""Role-based access: viewer, trainer, admin. Solo use still goes through the checks.

The current user comes from AISTUDIO_USER (default "owner"). Roles come from
.aistudio/roles.json, a JSON object {user: role}. With no roles file, the default user is admin,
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
}


class PermissionDenied(PermissionError):
    pass


def current_user(environ=None) -> str:
    env = os.environ if environ is None else environ
    return env.get("AISTUDIO_USER", "owner")


def role_of(user: str, roles_file: str | Path) -> str:
    path = Path(roles_file)
    if not path.exists():
        return "admin"  # solo default
    roles = json.loads(path.read_text(encoding="utf-8"))
    if user not in roles:
        return "viewer" if roles else "admin"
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

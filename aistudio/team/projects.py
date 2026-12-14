"""Shared projects. Each project is a folder under projects/ with its own .aistudio folder, so it has its
own roles, audit log, library and registry. Every command already reads those from the folder it runs in,
so working inside a project keeps its models private to its members.

    projects/
      fraud-checks/
        .aistudio/project.json   name, who made it, when
        .aistudio/roles.json     its members and their roles
        .aistudio/audit.log      what happened in it

Workspace admins are admins in every project, so someone can always manage it. Anyone not listed in a
project's roles has no access to it.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

from aistudio.security.rbac import PERMISSIONS, role_of

PROJECTS = Path("projects")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,39}$")


class ProjectError(ValueError):
    pass


def project_dir(name: str, root: str | Path = ".") -> Path:
    if not NAME.match(name or ""):
        raise ProjectError("a project name is 2 to 40 lower-case letters, digits and dashes")
    return Path(root) / PROJECTS / name


def _roles_path(pdir: Path) -> Path:
    return pdir / ".aistudio" / "roles.json"


def _read_roles(pdir: Path) -> dict[str, str]:
    p = _roles_path(pdir)
    roles = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    roles.pop("*", None)
    return roles


def _write_roles(pdir: Path, roles: dict[str, str]) -> None:
    p = _roles_path(pdir)
    tmp = p.with_suffix(".tmp")
    out = {"*": "none", **dict(sorted(roles.items()))}   # anyone not listed has no access
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(p)


def workspace_admins(root: str | Path = ".") -> list[str]:
    p = Path(root) / ".aistudio" / "roles.json"
    roles = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return sorted(u for u, r in roles.items() if r == "admin" and u != "*")


def create(name: str, creator: str, root: str | Path = ".", description: str = "") -> dict:
    pdir = project_dir(name, root)
    if pdir.exists():
        raise ProjectError(f"project {name} already exists")
    (pdir / ".aistudio").mkdir(parents=True)
    (pdir / "data").mkdir()
    (pdir / "runs").mkdir()
    roles = {u: "admin" for u in workspace_admins(root)}
    roles[creator] = "admin"
    _write_roles(pdir, roles)
    meta = {"name": name, "created_by": creator, "description": description[:500],
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    (pdir / ".aistudio" / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {**meta, "folder": str(pdir), "members": roles}


def members(name: str, root: str | Path = ".") -> dict[str, str]:
    pdir = project_dir(name, root)
    if not (pdir / ".aistudio" / "project.json").exists():
        raise ProjectError(f"no project called {name}")
    return _read_roles(pdir)


def role_in(name: str, user: str, root: str | Path = ".") -> str:
    """The user's role in the project: a workspace admin is admin; anyone unlisted has none."""
    if user in workspace_admins(root):
        return "admin"
    return members(name, root).get(user, "none")


def require_in(name: str, permission: str, user: str, root: str | Path = ".") -> str:
    from aistudio.security.audit import AuditLog
    from aistudio.security.rbac import PermissionDenied
    role = role_in(name, user, root)
    if permission not in PERMISSIONS[role]:
        AuditLog(project_dir(name, root) / ".aistudio" / "audit.log").append(
            user, "denied", f"project:{name}", {"permission": permission, "role": role})
        raise PermissionDenied(f"{user} is {role if role != 'none' else 'not a member'} in {name} "
                               f"and cannot {permission} there")
    return role


def set_member(name: str, user: str, role: str, root: str | Path = ".") -> dict[str, str]:
    if role not in ("viewer", "trainer", "admin"):
        raise ProjectError("role must be viewer, trainer or admin")
    if not re.match(r"^[A-Za-z0-9._@-]{1,64}$", user):
        raise ProjectError("that is not a valid user name")
    roles = members(name, root)
    roles[user] = role
    _write_roles(project_dir(name, root), roles)
    return roles


def remove_member(name: str, user: str, root: str | Path = ".") -> dict[str, str]:
    roles = members(name, root)
    if user not in roles:
        raise ProjectError(f"{user} is not in {name}")
    del roles[user]
    if not any(r == "admin" for r in roles.values()) and not workspace_admins(root):
        raise ProjectError(f"{user} is the last admin of {name}; add another admin first")
    _write_roles(project_dir(name, root), roles)
    return roles


def list_projects(user: str, root: str | Path = ".") -> list[dict]:
    base = Path(root) / PROJECTS
    out = []
    if not base.is_dir():
        return out
    for pdir in sorted(base.iterdir()):
        mf = pdir / ".aistudio" / "project.json"
        if not mf.exists():
            continue
        role = role_in(pdir.name, user, root)
        if role == "none":
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        runs = pdir / "runs"
        out.append({"name": pdir.name, "your_role": role, "description": meta.get("description", ""),
                    "members": len(_read_roles(pdir)),
                    "runs": sum(1 for r in runs.iterdir() if r.is_dir()) if runs.is_dir() else 0})
    return out


def workspace_role(user: str, root: str | Path = ".") -> str:
    return role_of(user, Path(root) / ".aistudio" / "roles.json")

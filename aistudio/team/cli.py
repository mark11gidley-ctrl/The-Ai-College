"""`aistudio team` (shared projects) and `aistudio admin` (workspace policy, health check, audit export).

Creating a project needs train in the workspace; managing its members needs admin in that project.
Reading the policy needs read; changing it, the check and the audit export need configure (admins)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from aistudio import exitcodes

ROOT = Path(".")
DATA_SUFFIXES = (".jsonl", ".csv", ".txt", ".json", ".enc")


def _me() -> str:
    from aistudio.security.rbac import current_user
    return current_user()


def _need(project: str, permission: str) -> str:
    from aistudio.team.projects import require_in
    return require_in(project, permission, _me(), ROOT)


def _project_audit(project: str, action: str, target: str, details: dict) -> None:
    from aistudio.security.audit import record_action
    from aistudio.team.projects import project_dir
    _need(project, "configure")
    record_action(action, target, details, path=project_dir(project, ROOT) / ".aistudio" / "audit.log")


def _out(obj) -> int:
    print(json.dumps(obj, indent=2))
    return exitcodes.OK


# ---- team ---------------------------------------------------------------------------------------------

def _create(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.team.projects import create
    gate("train", f"project:{a.name}")
    res = create(a.name, _me(), ROOT, a.description or "")
    record_action("team.project.create", a.name, {"by": _me()})
    return _out(res)


def _list(a) -> int:
    from aistudio.security.gate import gate
    from aistudio.team.projects import list_projects
    gate("read", "projects")
    return _out(list_projects(_me(), ROOT))


def _members(a) -> int:
    from aistudio.team.projects import members
    _need(a.name, "read")
    return _out(members(a.name, ROOT))


def _add(a) -> int:
    from aistudio.team.projects import set_member
    _need(a.name, "configure")
    roles = set_member(a.name, a.user, a.role, ROOT)
    _project_audit(a.name, "team.member.set", a.user, {"role": a.role, "by": _me()})
    return _out(roles)


def _remove(a) -> int:
    from aistudio.team.projects import remove_member
    _need(a.name, "configure")
    roles = remove_member(a.name, a.user, ROOT)
    _project_audit(a.name, "team.member.remove", a.user, {"by": _me()})
    return _out(roles)


# ---- admin --------------------------------------------------------------------------------------------

def _policy_show(a) -> int:
    from aistudio.security.gate import gate
    from aistudio.team.policy import load
    gate("read", "policy")
    return _out(load(ROOT))


def _policy_set(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.team.policy import set_value
    gate("configure", f"policy:{a.key}")
    try:
        value = json.loads(a.value)
    except json.JSONDecodeError:
        value = a.value
    res = set_value(a.key, value, ROOT)
    record_action("admin.policy.set", a.key, {"value": res[a.key]})
    return _out(res)


def _audit_logs(root: Path) -> list[tuple[str, Path]]:
    logs = [("", root / ".aistudio" / "audit.log")]
    base = root / "projects"
    if base.is_dir():
        logs += [(p.name, p / ".aistudio" / "audit.log") for p in sorted(base.iterdir())
                 if (p / ".aistudio" / "project.json").exists()]
    return logs


def _datasets(root: Path) -> list[Path]:
    """Files with a classification sidecar, outside .git and .aistudio."""
    out = []
    for meta in root.rglob("*.meta.json"):
        if any(part in (".git", ".aistudio", "node_modules") for part in meta.parts):
            continue
        out.append(meta.with_name(meta.name[: -len(".meta.json")]))
    return sorted(out)


def health(root: Path) -> dict:
    from aistudio.security.audit import AuditLog
    from aistudio.security.classify import is_expired, read_meta
    from aistudio.team.policy import load, retention_problems
    from aistudio.team.projects import workspace_admins
    pol = load(root)
    problems: list[str] = []
    roles_file = root / ".aistudio" / "roles.json"
    if not roles_file.exists():
        problems.append("no roles file: everyone using this workspace is an admin")
    elif not workspace_admins(root):
        problems.append("no workspace admin is named in .aistudio/roles.json")
    if pol["require_accounts"] and not (root / ".aistudio" / "accounts.json").exists():
        problems.append("the policy requires sign-in accounts, but none exist yet (aistudio users add)")
    audits = []
    for project, path in _audit_logs(root):
        ok, bad = AuditLog(path).verify()
        audits.append({"project": project or "(workspace)", "ok": ok, "first_bad_line": bad})
        if not ok:
            problems.append(f"the audit log for {project or 'the workspace'} has been changed at line {bad}")
    data = _datasets(root)
    expired = [str(f) for f in data if is_expired(read_meta(f))]
    if expired:
        problems.append(f"{len(expired)} dataset(s) are past their retention date")
    too_long = retention_problems(data, root)
    if too_long:
        problems.append(f"{len(too_long)} sensitive dataset(s) are kept longer than the policy allows")
    return {"ok": not problems, "problems": problems, "policy": pol, "admins": workspace_admins(root),
            "audit_logs": audits, "datasets": len(data), "expired": expired, "retention_over_policy": too_long}


def _check(a) -> int:
    from aistudio.security.gate import gate
    gate("configure", "admin check")
    res = health(ROOT)
    print(json.dumps(res, indent=2))
    return exitcodes.OK if res["ok"] else exitcodes.VALIDATION


def _export(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", "audit export")
    rows = 0
    with open(a.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "project", "actor", "action", "target", "details"])
        for project, path in _audit_logs(ROOT):
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                if a.since and e.get("ts", "") < a.since:
                    continue
                cells = [e.get("ts", ""), project, e.get("actor", ""), e.get("action", ""), e.get("target", ""),
                         json.dumps(e.get("details", {}), sort_keys=True)]
                # a cell starting with = + - @ would run as a formula in a spreadsheet
                w.writerow(["'" + c if c and c[0] in "=+-@" else c for c in map(str, cells)])
                rows += 1
    record_action("admin.audit.export", a.output, {"rows": rows, "since": a.since})
    return _out({"file": a.output, "rows": rows})


def add_team_commands(sub) -> None:
    t = sub.add_parser("team", help="shared projects with their own members and roles").add_subparsers(
        dest="action", required=True)
    p = t.add_parser("project", help="create and manage shared projects").add_subparsers(dest="pact", required=True)
    c = p.add_parser("create"); c.add_argument("name"); c.add_argument("--description"); c.set_defaults(fn=_create)
    p.add_parser("list", help="projects you belong to").set_defaults(fn=_list)
    m = p.add_parser("members"); m.add_argument("name"); m.set_defaults(fn=_members)
    ad = p.add_parser("add", help="add a member or change their role")
    ad.add_argument("name"); ad.add_argument("user")
    ad.add_argument("--role", required=True, choices=("viewer", "trainer", "admin")); ad.set_defaults(fn=_add)
    rm = p.add_parser("remove"); rm.add_argument("name"); rm.add_argument("user"); rm.set_defaults(fn=_remove)

    a = sub.add_parser("admin", help="workspace policy, health check and audit export").add_subparsers(
        dest="action", required=True)
    pol = a.add_parser("policy").add_subparsers(dest="pact", required=True)
    pol.add_parser("show").set_defaults(fn=_policy_show)
    ps = pol.add_parser("set", help="set one policy; VALUE is JSON (true, 50, [\"admin\"], null)")
    ps.add_argument("key"); ps.add_argument("value"); ps.set_defaults(fn=_policy_set)
    a.add_parser("check", help="find problems: roles, audit logs, retention").set_defaults(fn=_check)
    ex = a.add_parser("audit-export", help="every audit log, as one CSV")
    ex.add_argument("-o", "--output", required=True); ex.add_argument("--since", help="ISO date, e.g. 2026-12-01")
    ex.set_defaults(fn=_export)

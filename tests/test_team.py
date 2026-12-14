import csv
import json

import pytest

from aistudio.cli import main
from aistudio.security.classify import write_meta
from aistudio.security.rbac import role_of
from aistudio.team import policy, projects


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"ana": "admin", "ben": "trainer", "cat": "viewer"}))
    return tmp_path


def as_user(monkeypatch, name):
    monkeypatch.setenv("AISTUDIO_USER", name)


def test_star_sets_the_role_of_unlisted_users(tmp_path):
    f = tmp_path / "roles.json"
    f.write_text(json.dumps({"a": "admin"}))
    assert role_of("zed", f) == "viewer"
    f.write_text(json.dumps({"a": "admin", "*": "none"}))
    assert role_of("zed", f) == "none" and role_of("a", f) == "admin"


def test_a_project_is_private_to_its_members(ws, monkeypatch, capsys):
    as_user(monkeypatch, "ben")
    assert main(["team", "project", "create", "fraud-checks", "--description", "card fraud"]) == 0
    roles = json.loads((ws / "projects" / "fraud-checks" / ".aistudio" / "roles.json").read_text())
    assert roles == {"*": "none", "ana": "admin", "ben": "admin"}
    # inside the project folder, ordinary commands use the project's roles
    pdir = ws / "projects" / "fraud-checks" / ".aistudio" / "roles.json"
    assert role_of("cat", pdir) == "none"
    as_user(monkeypatch, "cat")
    capsys.readouterr()
    assert main(["team", "project", "list"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["team", "project", "members", "fraud-checks"]) == 3
    as_user(monkeypatch, "ben")
    assert main(["team", "project", "add", "fraud-checks", "cat", "--role", "viewer"]) == 0
    as_user(monkeypatch, "cat")
    capsys.readouterr()
    assert main(["team", "project", "list"]) == 0
    [p] = json.loads(capsys.readouterr().out)
    assert p["name"] == "fraud-checks" and p["your_role"] == "viewer"
    assert main(["team", "project", "add", "fraud-checks", "dan", "--role", "admin"]) == 3   # viewers cannot
    log = (ws / "projects" / "fraud-checks" / ".aistudio" / "audit.log").read_text()
    assert "team.member.set" in log and "denied" in log


def test_viewers_cannot_create_projects_and_names_are_checked(ws, monkeypatch):
    as_user(monkeypatch, "cat")
    assert main(["team", "project", "create", "mine"]) == 3
    with pytest.raises(projects.ProjectError):
        projects.project_dir("../escape")
    with pytest.raises(projects.ProjectError):
        projects.project_dir("A")


def test_workspace_admins_always_manage_and_last_admin_stays(ws):
    projects.create("ops", "ben", ws)
    assert projects.role_in("ops", "ana", ws) == "admin"
    (ws / ".aistudio" / "roles.json").write_text(json.dumps({"ben": "trainer"}))   # no workspace admin now
    projects.create("solo", "ben", ws)
    assert projects.members("solo", ws) == {"ben": "admin"}
    with pytest.raises(projects.ProjectError, match="last admin"):
        projects.remove_member("solo", "ben", ws)
    with pytest.raises(projects.ProjectError):
        projects.set_member("ops", "eve", "superuser", ws)


def test_policy_values_are_checked_and_only_admins_change_them(ws, monkeypatch, capsys):
    as_user(monkeypatch, "ben")
    assert main(["admin", "policy", "set", "monthly_spend_cap", "20"]) == 3
    as_user(monkeypatch, "ana")
    assert main(["admin", "policy", "set", "monthly_spend_cap", "20"]) == 0
    assert main(["admin", "policy", "set", "publish_roles", '["admin"]']) == 0
    assert main(["admin", "policy", "set", "monthly_spend_cap", "-5"]) != 0
    assert main(["admin", "policy", "set", "no_such_thing", "1"]) != 0
    pol = policy.load(ws)
    assert pol["monthly_spend_cap"] == 20.0 and pol["publish_roles"] == ["admin"]
    assert "admin.policy.set" in (ws / ".aistudio" / "audit.log").read_text()


def test_policy_limits_only_tighten(ws):
    assert policy.spend_cap(50.0, ws) == 50.0
    policy.set_value("monthly_spend_cap", 20, ws)
    assert policy.spend_cap(50.0, ws) == 20.0 and policy.spend_cap(5.0, ws) == 5.0
    policy.set_value("monthly_token_cap", 1000, ws)
    assert policy.check_hosted(5000, ws) == 1000
    policy.set_value("allow_hosted_models", False, ws)
    with pytest.raises(PermissionError, match="switched off"):
        policy.check_hosted(10, ws)
    policy.set_value("publish_roles", ["admin"], ws)
    with pytest.raises(PermissionError, match="only admin"):
        policy.check_publish("trainer", ws)
    policy.check_publish("admin", ws)


def test_hosted_teacher_obeys_the_policy(ws):
    from aistudio.distill import hosted_teacher
    policy.set_value("allow_hosted_models", False, ws)
    data = ws / "d.jsonl"
    data.write_text("{}\n")
    write_meta(data, "public")
    with pytest.raises(PermissionError):
        hosted_teacher(name="t", url="https://example.invalid/v1", model="m", key_env="K", price_in=1, price_out=1,
                       monthly_tokens=10, data_file=data, root=ws)


def test_admin_check_finds_problems(ws, monkeypatch, capsys):
    as_user(monkeypatch, "ana")
    assert main(["admin", "check"]) == 0
    data = ws / "people.jsonl"
    data.write_text("{}\n")
    write_meta(data, "sensitive", retention_days=365)
    assert main(["admin", "policy", "set", "max_retention_days", "30"]) == 0
    assert main(["admin", "policy", "set", "require_accounts", "true"]) == 0
    log = ws / ".aistudio" / "audit.log"
    lines = log.read_text().splitlines()
    lines[0] = lines[0].replace("ana", "mallory")
    log.write_text("\n".join(lines) + "\n")
    capsys.readouterr()
    assert main(["admin", "check"]) == 2
    res = json.loads(capsys.readouterr().out)
    text = " ".join(res["problems"])
    assert "kept longer than the policy" in text and "accounts" in text and "has been changed" in text
    as_user(monkeypatch, "ben")
    assert main(["admin", "check"]) == 3


def test_audit_export_covers_projects_and_defuses_formulas(ws, monkeypatch):
    as_user(monkeypatch, "ana")
    assert main(["team", "project", "create", "ops"]) == 0
    assert main(["team", "project", "add", "ops", "=cmd", "--role", "viewer"]) != 0   # not a valid user name
    assert main(["team", "project", "add", "ops", "ben", "--role", "trainer"]) == 0
    assert main(["admin", "audit-export", "-o", "audit.csv"]) == 0
    rows = list(csv.DictReader(open(ws / "audit.csv", encoding="utf-8")))
    assert {r["project"] for r in rows} == {"", "ops"}
    assert any(r["action"] == "team.member.set" and r["project"] == "ops" for r in rows)
    assert all(not r["details"].startswith(("=", "+", "-", "@")) for r in rows)

import json
import pytest

from aistudio import apikeys as K
from aistudio import exitcodes as E
from aistudio import schedule_render as S
from aistudio.security.audit import AuditLog
from aistudio.security.rbac import PermissionDenied, require


def test_api_key_is_hashed_scoped_and_revocable(tmp_path):
    path = tmp_path / "keys.json"
    token = K.issue(path, "ci", ["read"], days=7)
    assert token not in path.read_text()  # only the hash is stored
    assert K.verify(path, token, "read")["name"] == "ci"
    with pytest.raises(K.KeyError_, match="lacks scope"):
        K.verify(path, token, "train")
    K.revoke(path, "ci")
    with pytest.raises(K.KeyError_, match="revoked"):
        K.verify(path, token, "read")


def test_api_key_expiry_and_bad_input(tmp_path):
    path = tmp_path / "keys.json"
    token = K.issue(path, "short", ["read"], days=1)
    data = json.loads(path.read_text())
    for rec in data["keys"].values():
        rec["expires"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(data))
    with pytest.raises(K.KeyError_, match="expired"):
        K.verify(path, token, "read")
    with pytest.raises(K.KeyError_, match="unknown scope"):
        K.issue(path, "x", ["root"])
    with pytest.raises(K.KeyError_, match="between 1 and 365"):
        K.issue(path, "y", ["read"], days=0)


def test_rate_limiter_refills_over_time():
    now = [0.0]
    rl = K.RateLimiter(capacity=2, rate=1.0, clock=lambda: now[0])
    assert rl.allow("k") and rl.allow("k")
    assert not rl.allow("k")
    now[0] += 1.0
    assert rl.allow("k")


def test_audit_verify_reports_first_broken_line(tmp_path):
    log = AuditLog(tmp_path / "audit.log")
    for i in range(3):
        log.append("owner", "act", f"t{i}")
    lines = (tmp_path / "audit.log").read_text().splitlines()
    lines[1] = lines[1].replace('"t1"', '"tX"')
    (tmp_path / "audit.log").write_text("\n".join(lines) + "\n")
    assert log.verify() == (False, 2)


def test_viewer_is_denied_and_denial_is_audited(tmp_path):
    roles = tmp_path / "roles.json"
    roles.write_text(json.dumps({"bob": "viewer"}))
    log = AuditLog(tmp_path / "audit.log")
    with pytest.raises(PermissionDenied):
        require("delete", user="bob", roles_file=roles, audit=log, target="x")
    assert "denied" in (tmp_path / "audit.log").read_text()


def test_exit_code_mapping():
    assert E.code_for(PermissionDenied("no")) == E.BLOCKED
    assert E.code_for(ValueError("bad")) == E.VALIDATION
    assert E.code_for(RuntimeError("boom")) == E.INTERNAL
    assert E.NAMES[E.OK] == "success"


def test_schedule_render_only_returns_text():
    out = S.render("cron", name="nightly", schedule="0 3 * * *", command=["python3", "-m", "aistudio", "cache", "status"], workdir="/srv/ais")
    assert out.startswith("# nightly") and "0 3 * * *" in out
    with pytest.raises(ValueError):
        S.render("cron", name="bad", schedule="daily", command=["x"], workdir="/")

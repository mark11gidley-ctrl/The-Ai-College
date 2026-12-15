import json
import os
import time

import pytest

from aistudio import onsite
from aistudio.cli import main
from aistudio.security.accounts import add_user
from aistudio.security.crypto import KEY_ENV, generate_key
from aistudio.team import policy


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AISTUDIO_USER", "ana")
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"ana": "admin", "ben": "trainer"}))
    (tmp_path / "tls").mkdir()
    (tmp_path / "tls" / "cert.pem").write_text("CERT")
    key = tmp_path / "tls" / "key.pem"
    key.write_text("KEY")
    os.chmod(key, 0o600)
    return tmp_path


def _init(*extra):
    return main(["server", "init", "--host", "0.0.0.0", "--tls-cert", "tls/cert.pem", "--tls-key", "tls/key.pem",
                 *extra])


def test_init_writes_config_deploy_files_and_turns_on_sign_in(ws):
    assert _init() == 0
    cfg = json.loads((ws / ".aistudio" / "server.json").read_text())
    assert cfg["host"] == "0.0.0.0" and cfg["port"] == 8443 and cfg["format"] == onsite.FORMAT
    unit = (ws / "deploy" / "aicollege.service").read_text()
    assert "ExecStart=" in unit and "-m aistudio server start" in unit
    assert "NoNewPrivileges=true" in unit and f"ReadWritePaths={ws.resolve().as_posix()}" in unit
    assert "OnCalendar=" in (ws / "deploy" / "aicollege-backup.timer").read_text()
    compose = (ws / "deploy" / "docker-compose.yml").read_text()
    assert "read_only: true" in compose and "no-new-privileges:true" in compose and '"8443:8443"' in compose
    assert policy.load(ws)["require_accounts"] is True
    assert "server.init" in (ws / ".aistudio" / "audit.log").read_text()
    # a second init refuses rather than overwrite, and --force replaces
    assert _init() == 2
    assert _init("--force", "--port", "9443") == 0
    assert json.loads((ws / ".aistudio" / "server.json").read_text())["port"] == 9443


def test_init_refuses_network_without_https_and_bad_values(ws):
    assert main(["server", "init", "--host", "0.0.0.0"]) == 2
    assert not (ws / ".aistudio" / "server.json").exists()
    assert main(["server", "init", "--host", "127.0.0.1"]) == 0  # loopback may skip HTTPS
    with pytest.raises(onsite.ServerError, match="port"):
        onsite.init(ws, host="0.0.0.0", port=70000, tls_cert="c", tls_key="k", force=True)
    with pytest.raises(onsite.ServerError, match="host"):
        onsite.init(ws, host="evil\nExecStart=/bin/sh", tls_cert="c", tls_key="k", force=True)
    with pytest.raises(onsite.ServerError, match="service file"):
        onsite.init(ws, host="0.0.0.0", tls_cert="c\nUser=root", tls_key="k", force=True)
    with pytest.raises(onsite.ServerError, match="Linux user"):
        onsite.init(ws, host="0.0.0.0", tls_cert="c", tls_key="k", service_user="root; rm", force=True)


def test_only_admins_can_set_up_the_server(ws, monkeypatch):
    monkeypatch.setenv("AISTUDIO_USER", "ben")
    assert _init() == 3
    assert main(["server", "doctor"]) == 3
    assert not (ws / ".aistudio" / "server.json").exists()


def test_doctor_blocks_until_the_server_is_safe(ws, monkeypatch, capsys):
    monkeypatch.delenv(KEY_ENV, raising=False)
    assert main(["server", "doctor"]) == 2
    first = json.loads(capsys.readouterr().out)
    assert "config" in first["blocking"]
    assert _init() == 0
    capsys.readouterr()
    assert main(["server", "doctor"]) == 2
    rep = json.loads(capsys.readouterr().out)
    assert rep["blocking"] == ["admin-account", "workspace-health"]
    add_user(ws / ".aistudio" / "accounts.json", "ana", "a long enough password", role="admin")
    rep = onsite.doctor(ws, environ={})
    assert rep["ready"] is True
    assert set(rep["warnings"]) == {"backup-key", "recent-backup"}
    if os.name == "posix":
        os.chmod(ws / "tls" / "key.pem", 0o644)
        rep = onsite.doctor(ws, environ={})
        assert rep["blocking"] == ["key-permissions"] and "chmod 600" in rep["checks"][2]["detail"]
        os.chmod(ws / "tls" / "key.pem", 0o600)
    (ws / "tls" / "cert.pem").unlink()
    assert onsite.doctor(ws, environ={})["blocking"] == ["https"]


def test_start_refuses_while_a_blocking_check_fails(ws, capsys):
    assert _init() == 0
    capsys.readouterr()
    assert main(["server", "start"]) == 2
    err = capsys.readouterr().err
    assert "admin-account" in err and "not starting" in err


def test_backup_rotates_and_doctor_sees_it(ws, monkeypatch, capsys):
    assert _init("--keep", "2") == 0
    add_user(ws / ".aistudio" / "accounts.json", "ana", "a long enough password", role="admin")
    (ws / "data").mkdir()
    (ws / "data" / "a.jsonl").write_text('{"text": "hi", "label": "x"}\n')
    key = generate_key()
    monkeypatch.setenv(KEY_ENV, key)
    from aistudio.security.crypto import load_key
    k = load_key()
    t0 = time.time()
    names = [onsite.backup(ws, key=k, now=t0 + i)["archive"] for i in range(3)]
    left = sorted(p.name for p in (ws / "backups").iterdir())
    assert len(left) == 2 and os.path.basename(names[0]) not in left
    from aistudio.security.backup import verify
    res = verify(ws / "backups" / left[-1], k)
    assert res["ok"] and res["files"] >= 2
    capsys.readouterr()
    assert main(["server", "backup"]) == 0
    assert "server.backup" in (ws / ".aistudio" / "audit.log").read_text()
    rep = onsite.doctor(ws, environ={KEY_ENV: key})
    assert rep["ready"] and rep["warnings"] == []
    old = time.time() - 3 * 24 * 3600
    for p in (ws / "backups").iterdir():
        os.utime(p, (old, old))
    assert onsite.doctor(ws, environ={KEY_ENV: key})["warnings"] == ["recent-backup"]


def test_admin_page_is_for_admins_only(ws):
    from aistudio.team.page import AdminPageError, admin_page
    from aistudio.webui import App
    assert _init() == 0
    html = admin_page(App(ws, token="t", user="ana"))
    assert "Workspace health" in html and "On-site server" in html and "admin-account" in html
    with pytest.raises(AdminPageError):
        admin_page(App(ws, token="t", user="ben"))

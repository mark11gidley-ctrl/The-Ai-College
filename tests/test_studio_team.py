"""Phase 5, part 2: Studio team mode. Everyone signs in with a local account and acts with its role."""
import http.client
import json
import re
import ssl
import threading
import urllib.parse

import pytest

from aistudio.security import accounts
from aistudio.security.rbac import require, role_of, PermissionDenied
from aistudio.webui import UIError, serve
from tests.test_phase6_ui import _project
from tests.test_serve_tls import OPENSSL, _cert

PW = "correct horse battery"
START = "start-token"


def _accounts(root):
    path = root / ".aistudio" / "accounts.json"
    accounts.add_user(path, "alice", PW, role="admin")
    accounts.add_user(path, "bob", PW, role="viewer")
    return path


@pytest.fixture
def team(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _accounts(root)
    httpd = serve(root, "127.0.0.1", 0, token=START, accounts=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, root
    httpd.shutdown()


def _req(httpd, method, path, form=None, cookie=None, ctx=None):
    port = httpd.server_address[1]
    conn = (http.client.HTTPSConnection("127.0.0.1", port, context=ctx, timeout=10) if ctx
            else http.client.HTTPConnection("127.0.0.1", port, timeout=10))
    body = urllib.parse.urlencode(form).encode() if form is not None else None
    headers = {"Content-Type": "application/x-www-form-urlencoded"} if body is not None else {}
    if cookie:
        headers["Cookie"] = cookie
    conn.request(method, path, body=body, headers=headers)
    r = conn.getresponse()
    out = r.status, r.read().decode(), r.getheader("Location"), r.getheader("Set-Cookie")
    conn.close()
    return out


def _login(httpd, name, password=PW, ctx=None):
    code, _, loc, cookie = _req(httpd, "POST", "/login",
                                {"csrf": "start-token", "name": name, "password": password}, ctx=ctx)
    assert code == 303 and loc == "/", code
    return cookie, cookie.split(";")[0]


def _csrf(page):
    return re.search(r"name='csrf' value='([^']+)'", page).group(1)


def test_team_mode_needs_an_account(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    with pytest.raises(UIError, match="at least one account"):
        serve(root, "127.0.0.1", 0, accounts=True)


def test_network_needs_team_mode_and_tls(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    with pytest.raises(UIError, match="team mode") as e:
        serve(root, "0.0.0.0", 0)
    assert "TLS" in str(e.value)
    _accounts(root)
    with pytest.raises(UIError, match="TLS"):
        serve(root, "0.0.0.0", 0, accounts=True)
    with pytest.raises(UIError, match="both"):
        serve(root, "127.0.0.1", 0, accounts=True, tls_cert="x.pem")


def test_pages_need_sign_in(team):
    httpd, _ = team
    code, _, loc, _ = _req(httpd, "GET", "/")
    assert code == 303 and loc == "/login"
    code, body, _, _ = _req(httpd, "GET", "/login")
    assert code == 200 and "Sign in" in body and "type='password'" in body
    code, body, _, _ = _req(httpd, "POST", "/predict", {"csrf": "start-token", "run": "demo-run", "text": "x"})
    assert code == 403 and "Sign in again" in body


def test_wrong_password_and_stale_form(team):
    httpd, root = team
    code, body, _, cookie = _req(httpd, "POST", "/login", {"csrf": "start-token", "name": "alice", "password": "nope"})
    assert code == 401 and cookie is None and "name and password didn&#x27;t match" in body
    code, body, _, _ = _req(httpd, "POST", "/login", {"csrf": "wrong", "name": "alice", "password": PW})
    assert code == 403 and "out of date" in body
    code, body, _, _ = _req(httpd, "POST", "/login", {"csrf": "start-token", "name": "nobody", "password": PW})
    assert code == 401 and "name and password didn&#x27;t match" in body  # same message, so names can't be guessed
    log = (root / ".aistudio" / "audit.log").read_text()
    assert "login.failed" in log and PW not in log


def test_sign_in_acts_as_the_account(team):
    httpd, root = team
    set_cookie, cookie = _login(httpd, "alice")
    assert "HttpOnly" in set_cookie and "SameSite=Strict" in set_cookie and "Secure" not in set_cookie
    code, body, _, _ = _req(httpd, "GET", "/predict", cookie=cookie)
    assert code == 200 and "Signed in as alice" in body and "Sign out" in body
    token = _csrf(body)
    assert token != "start-token"  # forms carry the session's own token
    code, body, _, _ = _req(httpd, "POST", "/predict", {"csrf": "start-token", "run": "demo-run", "text": "hi"}, cookie)
    assert code == 403
    code, body, _, _ = _req(httpd, "POST", "/predict", {"csrf": token, "run": "demo-run", "text": "good great"}, cookie)
    assert code == 200
    events = [json.loads(line) for line in (root / ".aistudio" / "audit.log").read_text().splitlines()]
    assert any(e.get("actor") == "alice" and e.get("action") == "classify" for e in events)


def test_viewer_account_cannot_train(team):
    httpd, _ = team
    _, cookie = _login(httpd, "bob")
    code, body, _, _ = _req(httpd, "GET", "/train", cookie=cookie)
    token = _csrf(body)
    code, body, _, _ = _req(httpd, "POST", "/train", {"csrf": token, "preset": "support-triage",
                                                      "data": "x.jsonl", "run": "r2", "seed": "1"}, cookie)
    assert "bob (viewer) may not train" in body


def test_sign_out_ends_the_session(team):
    httpd, _ = team
    _, cookie = _login(httpd, "alice")
    _, body, _, _ = _req(httpd, "GET", "/", cookie=cookie)
    code, _, _, _ = _req(httpd, "POST", "/logout", {"csrf": "bad"}, cookie)
    assert code == 403
    code, _, loc, cleared = _req(httpd, "POST", "/logout", {"csrf": _csrf(body)}, cookie)
    assert code == 303 and loc == "/login" and "Max-Age=0" in cleared
    code, _, loc, _ = _req(httpd, "GET", "/", cookie=cookie)
    assert code == 303 and loc == "/login"


def test_disabled_account_is_signed_out(team):
    httpd, root = team
    _, cookie = _login(httpd, "alice")
    accounts.set_disabled(root / ".aistudio" / "accounts.json", "alice", True)
    code, _, loc, _ = _req(httpd, "GET", "/", cookie=cookie)
    assert code == 303 and loc == "/login"


def test_roles_come_from_accounts_unless_the_roles_file_names_the_user(tmp_path):
    roles = tmp_path / ".aistudio" / "roles.json"
    acc = tmp_path / ".aistudio" / "accounts.json"
    accounts.add_user(acc, "carol", PW, role="trainer")
    assert role_of("carol", roles) == "trainer"
    assert role_of("owner", roles) == "admin"  # solo default unchanged
    roles.write_text(json.dumps({"carol": "admin", "owner": "admin"}))
    assert role_of("carol", roles) == "admin"
    roles.write_text(json.dumps({"owner": "admin"}))
    assert role_of("carol", roles) == "trainer"
    accounts.set_disabled(acc, "carol", True)
    with pytest.raises(PermissionDenied):
        require("read", user="carol", roles_file=roles)


@pytest.mark.skipif(OPENSSL is None, reason="openssl not installed")
def test_team_mode_over_https_sets_a_secure_cookie(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _accounts(root)
    cert, key = _cert(tmp_path)
    httpd = serve(root, "127.0.0.1", 0, token=START, accounts=True, tls_cert=str(cert), tls_key=str(key))
    assert httpd.scheme == "https"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        ctx = ssl.create_default_context(cafile=str(cert))
        set_cookie, cookie = _login(httpd, "alice", ctx=ctx)
        assert "Secure" in set_cookie
        code, body, _, _ = _req(httpd, "GET", "/", cookie=cookie, ctx=ctx)
        assert code == 200 and "Signed in as alice" in body
    finally:
        httpd.shutdown()

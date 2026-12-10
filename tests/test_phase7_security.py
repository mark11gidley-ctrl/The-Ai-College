import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from aistudio import apikeys as K
from aistudio.data import Record
from aistudio.registry import Registry
from aistudio.serve import make_server
from tests.test_serve import _run


@pytest.fixture
def keyed(tmp_path):
    reg = Registry(tmp_path / "reg")
    reg.register("clf", _run(tmp_path, "r1"), license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me")
    keys = tmp_path / "keys.json"
    httpd, srv = make_server(reg, ["clf"], host="127.0.0.1", port=0, rate_capacity=1000, rate_refill=1000,
                             api_keys_file=str(keys), key_rate_capacity=3, key_rate_refill=0.0001)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", keys, srv
    httpd.shutdown()


def _post(base, text, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + "/predict", data=json.dumps({"text": text}).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_no_key_is_refused(keyed):
    base, keys, _ = keyed
    code, body = _post(base, "where is my parcel")
    assert code == 401 and "missing API key" in body["error"]


def test_valid_key_with_classify_scope_is_accepted(keyed):
    base, keys, _ = keyed
    token = K.issue(keys, "app", ["classify"], days=7)
    code, body = _post(base, "where is my parcel", token)
    assert code == 200 and "label" in body or "version" in body


def test_wrong_scope_is_forbidden(keyed):
    base, keys, _ = keyed
    token = K.issue(keys, "reader", ["read"], days=7)
    code, body = _post(base, "where is my parcel", token)
    assert code == 403 and "scope" in body["error"]


def test_revoked_key_is_refused(keyed):
    base, keys, _ = keyed
    token = K.issue(keys, "gone", ["classify"], days=7)
    K.revoke(keys, "gone")
    code, body = _post(base, "where is my parcel", token)
    assert code == 401 and "revoked" in body["error"]


def test_expired_key_is_refused(keyed):
    base, keys, _ = keyed
    token = K.issue(keys, "old", ["classify"], days=1)
    data = json.loads(keys.read_text())
    for rec in data["keys"].values():
        rec["expires"] = "2000-01-01T00:00:00+00:00"
    keys.write_text(json.dumps(data))
    code, body = _post(base, "where is my parcel", token)
    assert code == 401 and "expired" in body["error"]


def test_per_key_rate_limit_applies(keyed):
    base, keys, _ = keyed
    token = K.issue(keys, "busy", ["classify"], days=7)
    codes = [_post(base, f"where is my parcel {i}", token)[0] for i in range(6)]
    assert 429 in codes and codes[0] == 200


def test_denials_are_audited(keyed, tmp_path):
    base, keys, srv = keyed
    _post(base, "x")
    assert srv.metrics["auth_denied"] >= 1


# Functions that write audit entries but do not change state. Each needs its reason.
READ_ONLY_AUDITED = {
    "cli_ops.py:cmd_serve": "server: serves requests and audits denials only; it changes no data",
    "inference_cli.py:_registry": "helper: builds a Registry handle; its callers (_tag, _restore) are gated",
}


def test_every_audited_mutation_is_role_checked():
    """Any function that writes an audit entry must also run a role gate, unless it is listed as
    read-only above with a reason. Calls on an injected callback (self._audit) are excluded: the caller
    that supplies the callback is the one that must be gated."""
    import ast
    root = Path(__file__).resolve().parents[1] / "aistudio"
    offenders, seen = [], set()
    for path in root.rglob("*.py"):
        src = path.read_text(encoding="utf-8")
        if "record_action(" not in src and "_audit(" not in src and ".append(" not in src:
            continue
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.FunctionDef):
                continue
            body = ast.get_source_segment(src, node) or ""
            writes = ("record_action(" in body or "_audit(" in body.replace("self._audit(", "")
                      or "_audit().append(" in body)
            gated = "gate(" in body or "require(" in body or "_need(" in body
            key = f"{path.relative_to(root)}:{node.name}"
            if writes and not gated and node.name not in ("_audit", "record_action", "_emit"):
                if key in READ_ONLY_AUDITED:
                    seen.add(key)
                else:
                    offenders.append(key)
    assert not offenders, f"audited mutations without a role gate: {offenders}"
    stale = set(READ_ONLY_AUDITED) - seen
    assert not stale, f"READ_ONLY_AUDITED entries that no longer match: {stale}"


def test_every_mutating_cli_command_checks_a_role():
    """Static check over the CLI modules: a function that mutates state must call a role check, or be on
    the read-only list. A new mutating command that skips the check fails this test."""
    import ast
    # Read-only by inspection: they read runs or data and print results, and change no stored state.
    read_only = {"cmd_images", "cmd_preview", "cmd_lock",   # lock reports; preview and images read
                 "cmd_compare",                              # reads two runs and prints the win rate
                 "cmd_serve"}                                # serves registered models; no writes
    root = Path(__file__).resolve().parents[1] / "aistudio"
    checked = {}
    for path in ("cli_ops.py", "inference_cli.py"):
        src = (root / path).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("cmd_") or (
                    isinstance(node, ast.FunctionDef) and node.name in ("_promote", "_register", "_tag", "_restore")):
                body = ast.get_source_segment(src, node)
                checked[f"{path}:{node.name}"] = ("_need(" in body or "require(" in body)
    mutating_names = [k for k in checked if k.split(":")[1] not in read_only]
    missing = [k for k in mutating_names if not checked[k]]
    assert not missing, f"commands that mutate state without a role check: {missing}"

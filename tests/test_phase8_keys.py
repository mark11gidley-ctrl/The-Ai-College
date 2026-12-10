"""Serving API keys from the CLI: issue prints the token once, list shows no secret, revoke works,
viewers are refused, and serve accepts --api-keys."""
import json

from aistudio import apikeys
from aistudio.cli import build_parser, main


def test_issue_prints_token_once_and_stores_only_hash(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["keys", "issue", "app-1", "--scope", "classify"]) == 0
    out = capsys.readouterr().out
    token = [line for line in out.splitlines() if line.startswith("ais_")][0]
    stored = (tmp_path / ".aistudio" / "api_keys.json").read_text()
    assert token not in stored  # only the hash is on disk
    assert apikeys.verify(tmp_path / ".aistudio" / "api_keys.json", token, "classify")["name"] == "app-1"


def test_list_never_shows_secret_or_hash(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["keys", "issue", "app-1"])
    token = [l for l in capsys.readouterr().out.splitlines() if l.startswith("ais_")][0]
    assert main(["keys", "list"]) == 0
    listed = capsys.readouterr().out
    assert token not in listed and '"hash"' not in listed
    assert json.loads(listed)[0]["name"] == "app-1"


def test_revoke_makes_the_key_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["keys", "issue", "app-1"])
    token = [l for l in capsys.readouterr().out.splitlines() if l.startswith("ais_")][0]
    assert main(["keys", "revoke", "app-1"]) == 0
    try:
        apikeys.verify(tmp_path / ".aistudio" / "api_keys.json", token, "classify")
    except apikeys.KeyError_ as exc:
        assert "revoked" in str(exc)
    else:
        raise AssertionError("revoked key was accepted")


def test_viewer_cannot_issue_keys(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"alice": "viewer"}))
    monkeypatch.setenv("AISTUDIO_USER", "alice")
    assert main(["keys", "issue", "app-1"]) == 3
    assert not (tmp_path / ".aistudio" / "api_keys.json").exists()
    audit = (tmp_path / ".aistudio" / "audit.log").read_text()
    assert '"denied"' in audit and "configure" in audit


def test_serve_accepts_api_keys_flag():
    args = build_parser().parse_args(["serve", "m1", "--api-keys", "keys.json", "--key-rate-capacity", "5"])
    assert args.api_keys == "keys.json" and args.key_rate_capacity == 5


def test_tampered_audit_log_exits_with_validation_failure(tmp_path, monkeypatch, capsys):
    import json as _json
    monkeypatch.chdir(tmp_path)
    main(["keys", "issue", "app-1"])
    capsys.readouterr()
    log = tmp_path / ".aistudio" / "audit.log"
    assert main(["audit", "verify"]) == 0
    lines = log.read_text().splitlines()
    entry = _json.loads(lines[0])
    entry["target"] = "tampered"
    lines[0] = _json.dumps(entry)
    log.write_text("\n".join(lines) + "\n")
    assert main(["audit", "verify"]) == 2

"""Workstream 9 (part): plugin folders. Installing never imports or runs plugin code."""
import json

import pytest

from aistudio import plugins as P


def _make(tmp_path, name="demo", body="VALUE = 1\n", extra=None):
    d = tmp_path / name
    d.mkdir()
    (d / "main.py").write_text(body, encoding="utf-8")
    P.make_manifest(d, name=name, version="0.1.0", entry="main.py")
    return d


def test_valid_plugin_verifies(tmp_path):
    d = _make(tmp_path)
    res = P.verify(d)
    assert res["ok"] and res["problems"] == []


def test_tampered_file_fails_verification(tmp_path):
    d = _make(tmp_path)
    (d / "main.py").write_text("import os\n", encoding="utf-8")
    res = P.verify(d)
    assert not res["ok"]
    assert any("checksum mismatch main.py" in p for p in res["problems"])


def test_unlisted_file_is_reported(tmp_path):
    d = _make(tmp_path)
    (d / "extra.py").write_text("x", encoding="utf-8")
    assert any("unlisted file extra.py" in p for p in P.verify(d)["problems"])


def test_manifest_path_traversal_refused(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / P.MANIFEST).write_text(json.dumps({"name": "bad", "version": "1", "entry": "../x.py",
                                           "files": {"../x.py": "0" * 64}}), encoding="utf-8")
    res = P.verify(d)
    assert not res["ok"]


def test_entry_must_be_listed(tmp_path):
    d = _make(tmp_path)
    data = json.loads((d / P.MANIFEST).read_text())
    data["entry"] = "other.py"
    (d / P.MANIFEST).write_text(json.dumps(data))
    assert not P.verify(d)["ok"]


def test_install_copies_verified_plugin(tmp_path):
    d = _make(tmp_path)
    root = tmp_path / "plugins"
    res = P.install(d, root)
    assert res["installed"] == "demo"
    assert (root / "demo" / "main.py").exists()


def test_install_refuses_tampered_plugin_and_writes_nothing(tmp_path):
    d = _make(tmp_path)
    (d / "main.py").write_text("boom", encoding="utf-8")
    root = tmp_path / "plugins"
    with pytest.raises(P.PluginError, match="refusing to install"):
        P.install(d, root)
    assert not root.exists()


def test_install_twice_refused(tmp_path):
    d = _make(tmp_path)
    root = tmp_path / "plugins"
    P.install(d, root)
    with pytest.raises(P.PluginError, match="already installed"):
        P.install(d, root)


def test_install_does_not_import_plugin_code(tmp_path, monkeypatch):
    sentinel = tmp_path / "ran.txt"
    d = _make(tmp_path, body=f"open({str(sentinel)!r}, 'w').write('x')\n")
    P.install(d, tmp_path / "plugins")
    P.list_installed(tmp_path / "plugins")
    assert not sentinel.exists()


def test_list_installed_reports_each_folder(tmp_path):
    d = _make(tmp_path)
    root = tmp_path / "plugins"
    P.install(d, root)
    rows = P.list_installed(root)
    assert [r["folder"] for r in rows] == ["demo"] and rows[0]["ok"]


def test_cli_plugin_verify_and_list(tmp_path, monkeypatch, capsys):
    from aistudio.cli import build_parser
    d = _make(tmp_path)
    args = build_parser().parse_args(["plugin", "verify", str(d)])
    assert args.fn(args) == 0
    assert '"ok": true' in capsys.readouterr().out

"""Phase 5, part 3: shared presets, and plugins that run once trusted."""
import json

import pytest

from aistudio import plugin_runner as R
from aistudio.plugins import PluginError, install, make_manifest, verify
from aistudio.presets import PRESETS, export_preset, get_preset, install_preset


# ---- presets ---------------------------------------------------------------
def test_export_and_install_a_preset(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "presets").mkdir()
    (a / "presets" / "plant-care.json").write_text(json.dumps({
        "name": "plant-care", "title": "Plant care", "description": "Sort plant questions",
        "labels": {"water": ["water", "dry"], "light": ["sun", "shade"]}, "train": {"epochs": 7}}))
    shared = export_preset("plant-care", tmp_path / "plant-care.preset.json", a)
    path = install_preset(shared, b)
    p = get_preset("plant-care", b)
    assert path.exists() and sorted(p.labels) == ["light", "water"] and p.train["epochs"] == 7
    assert install_preset(shared, b) == path  # same contents again: fine


def test_install_refuses_tampering_builtins_and_clashes(tmp_path):
    builtin = next(iter(PRESETS))
    shared = export_preset(builtin, tmp_path / "x.json", tmp_path)
    with pytest.raises(ValueError, match="built-in"):
        install_preset(shared, tmp_path)
    doc = json.loads(shared.read_text())
    doc["preset"]["name"] = "renamed"
    shared.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="checksum"):
        install_preset(shared, tmp_path)
    (tmp_path / "presets").mkdir()
    (tmp_path / "presets" / "renamed.json").write_text(json.dumps({
        "name": "renamed", "title": "Mine", "description": "d", "labels": {"a": ["x"], "b": ["y"]}}))
    good = dict(doc)
    good["sha256"] = R.hashlib.sha256(json.dumps(doc["preset"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    shared.write_text(json.dumps(good))
    with pytest.raises(FileExistsError, match="different preset"):
        install_preset(shared, tmp_path)
    shared.write_text("{}")
    with pytest.raises(ValueError, match="not a shared preset"):
        install_preset(shared, tmp_path)


# ---- plugins ---------------------------------------------------------------
def _plugin(tmp_path, code=None, name="tidy"):
    src = tmp_path / "src" / name
    R.scaffold(src, name)
    if code is not None:
        (src / "main.py").write_text(code)
        make_manifest(src, name, "0.1.0", "main.py")
    root = tmp_path / "plugins"
    install(src, root)
    return root


RECS = [{"id": "1", "text": "  hello   there ", "label": "greet"}, {"id": "2", "text": "   "}]


def test_scaffold_is_a_valid_transform_plugin(tmp_path):
    R.scaffold(tmp_path / "p", "tidy")
    man = json.loads((tmp_path / "p" / "plugin.json").read_text())
    assert man["kind"] == "transform" and verify(tmp_path / "p")["ok"]
    with pytest.raises(PluginError, match="not empty"):
        R.scaffold(tmp_path / "p", "tidy")


def test_untrusted_plugin_does_not_run(tmp_path):
    root = _plugin(tmp_path)
    with pytest.raises(PluginError, match="not trusted"):
        R.run_transform(root, "tidy", RECS)


def test_trusted_plugin_runs_and_output_is_checked(tmp_path):
    root = _plugin(tmp_path)
    R.trust(root, "tidy", by="owner")
    out = R.run_transform(root, "tidy", RECS)
    assert out == [{"id": "1", "text": "hello there", "label": "greet"}]
    assert verify(root / "tidy")["ok"]  # running wrote nothing into the plugin's folder


def test_changed_plugin_loses_trust(tmp_path):
    root = _plugin(tmp_path)
    R.trust(root, "tidy", by="owner")
    (root / "tidy" / "main.py").write_text("print('{}')")
    with pytest.raises(PluginError, match="changed or are missing"):
        R.run_transform(root, "tidy", RECS)
    make_manifest(root / "tidy", "tidy", "0.2.0", "main.py")  # re-hashed, but not re-trusted
    with pytest.raises(PluginError, match="changed since it was trusted"):
        R.run_transform(root, "tidy", RECS)
    assert R.untrust(root, "tidy") and not R.untrust(root, "tidy")


def test_plugin_gets_no_secrets_and_a_clean_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    code = ("import json, os, sys\n"
            "json.load(sys.stdin)\n"
            "json.dump({'records': [{'text': json.dumps({'key': os.environ.get('OPENAI_API_KEY'),"
            " 'files': os.listdir('.')})}]}, sys.stdout)\n")
    root = _plugin(tmp_path, code)
    R.trust(root, "tidy", by="owner")
    seen = json.loads(R.run_transform(root, "tidy", RECS)[0]["text"])
    assert seen == {"key": None, "files": []}


@pytest.mark.parametrize("code, match", [
    ("import sys\nsys.stdin.read()\nprint('not json')\n", "did not write JSON"),
    ("import sys\nsys.stdin.read()\nprint('{\"records\": [{\"x\": 1}]}')\n", "needs a 'text' string"),
    ("import sys\nsys.stdin.read()\nsys.exit('broken on purpose')\n", "broken on purpose"),
])
def test_bad_plugin_output_is_refused(tmp_path, code, match):
    root = _plugin(tmp_path, code)
    R.trust(root, "tidy", by="owner")
    with pytest.raises(PluginError, match=match):
        R.run_transform(root, "tidy", RECS)


def test_slow_plugin_is_stopped(tmp_path):
    root = _plugin(tmp_path, "import time\ntime.sleep(30)\n")
    R.trust(root, "tidy", by="owner")
    with pytest.raises(PluginError, match="longer than"):
        R.run_transform(root, "tidy", RECS, timeout=1)


def test_unknown_kind_cannot_be_trusted(tmp_path):
    src = tmp_path / "src" / "odd"
    R.scaffold(src, "odd")
    make_manifest(src, "odd", "0.1.0", "main.py", kind="exporter")
    install(src, tmp_path / "plugins")
    with pytest.raises(PluginError, match="unknown plugin kind"):
        R.trust(tmp_path / "plugins", "odd", by="owner")


def test_plugin_cli_run(tmp_path, monkeypatch, capsys):
    from aistudio.cli import main
    monkeypatch.chdir(tmp_path)
    R.scaffold(tmp_path / "src", "tidy")
    assert main(["plugin", "install", "src"]) == 0
    (tmp_path / "in.jsonl").write_text("\n".join(json.dumps(r) for r in RECS))
    assert main(["plugin", "run", "tidy", "--input", "in.jsonl", "--output", "out.jsonl"]) == 2
    assert main(["plugin", "trust", "tidy"]) == 0
    assert main(["plugin", "run", "tidy", "--input", "in.jsonl", "--output", "out.jsonl"]) == 0
    out = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert out == [{"id": "1", "text": "hello there", "label": "greet"}]
    log = (tmp_path / ".aistudio" / "audit.log").read_text()
    assert "plugin.trust" in log and "plugin.run" in log

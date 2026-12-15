"""Workstream 10: packaging and release artefacts. These tests read the files; they do not build an image."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_runs_as_non_root_and_keeps_code_read_only():
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^USER aistudio$", text, re.M)
    assert "useradd" in text
    assert "chmod -R a-w /app" in text
    assert 'ENTRYPOINT ["aistudio"]' in text
    assert "--requirement" not in text and "COPY tests" not in text  # tests are not shipped


def test_dockerignore_keeps_secrets_and_runs_out_of_the_image():
    ignore = (ROOT / ".dockerignore").read_text().split()
    for item in [".aistudio", "accounts.json", "sources.json", "*.enc", ".git"]:
        assert item in ignore


def test_ci_is_manual_only_and_covers_three_oses():
    wf = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    on = wf.get(True, wf.get("on"))
    assert on == {"workflow_dispatch": None} or set(on) == {"workflow_dispatch"}
    oses = wf["jobs"]["test"]["strategy"]["matrix"]["os"]
    assert {"ubuntu-latest", "macos-latest", "windows-latest"} <= set(oses)
    perms = wf["permissions"]
    assert perms == {"contents": "read"}


def test_changelog_version_matches_pyproject():
    py = (ROOT / "pyproject.toml").read_text()
    version = re.search(r'^version = "([^"]+)"', py, re.M).group(1)
    assert f"## {version}" in (ROOT / "CHANGELOG.md").read_text()


def test_release_checklist_does_not_publish_by_itself():
    text = (ROOT / "docs/release-checklist.md").read_text()
    assert "Tag only when the owner asks" in text


def test_openapi_file_parses():
    doc = yaml.safe_load((ROOT / "docs/openapi.yaml").read_text())
    assert doc["openapi"].startswith("3.")


def test_exe_workflow_is_manual_windows_and_smoke_tests():
    wf = yaml.safe_load((ROOT / ".github/workflows/build-exe.yml").read_text())
    on = wf.get(True, wf.get("on"))
    assert set(on) == {"workflow_dispatch"} and wf["permissions"] == {"contents": "read"}
    job = wf["jobs"]["windows-exe"]
    assert job["runs-on"] == "windows-latest"
    text = (ROOT / ".github/workflows/build-exe.yml").read_text()
    assert "--check" in text and "presets list" in text and "upload-artifact" in text


def test_exe_entry_routes_no_args_to_hub_and_passes_commands_through(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ai_hub_exe", ROOT / "scripts" / "ai_hub_exe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = []
    monkeypatch.setattr("aistudio.cli.main", lambda argv=None: seen.append(argv) or 0)
    monkeypatch.setattr("aistudio.desktop.load_webview", lambda: None)
    for argv in ([], ["--check"], ["presets", "list"]):
        monkeypatch.setattr("sys.argv", ["ai-hub.exe", *argv])
        assert mod.main() == 0
    assert seen == [["hub"], ["hub", "--check"], ["presets", "list"]]


def test_exe_opens_the_desktop_window_when_pywebview_is_bundled(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ai_hub_exe", ROOT / "scripts" / "ai_hub_exe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = []
    monkeypatch.setattr("aistudio.cli.main", lambda argv=None: seen.append(argv) or 0)
    monkeypatch.setattr("aistudio.desktop.load_webview", lambda: object())
    monkeypatch.setattr("sys.argv", ["ai-hub.exe"])
    assert mod.main() == 0 and seen == [["desktop"]]


def test_frozen_preflight_does_not_need_source_files(tmp_path, monkeypatch):
    import sys
    from aistudio.hub import preflight
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    checks = {c["name"]: c for c in preflight(tmp_path)}
    assert checks["repository files present"]["ok"] and checks["docs present"]["ok"]


def test_every_third_party_import_is_declared_as_a_dependency():
    """Regression: cryptography was imported at start-up but missing from pyproject, so a fresh install crashed."""
    import ast
    import sys
    import tomllib
    declared = {re.split(r"[<>=!~\[ ]", d)[0].lower() for d in
                tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]}
    pip_for = {"yaml": "pyyaml", "PIL": "pillow"}
    optional = {"torch", "transformers", "pyarrow", "keyring", "openpyxl", "pytest"}
    found = set()
    for p in (ROOT / "aistudio").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module and node.level == 0 else []
            for n in names:
                top = n.split(".")[0]
                if top not in sys.stdlib_module_names and top != "aistudio" and top not in optional:
                    found.add(pip_for.get(top, top).lower())
    assert found <= declared, f"imported but not declared in pyproject: {sorted(found - declared)}"


def test_installers_check_every_required_package():
    from aistudio.hub import REQUIRED_PACKAGES
    sh = (ROOT / "install.sh").read_text(encoding="utf-8")
    ps = (ROOT / "install.ps1").read_text(encoding="utf-8")
    for module, pip_name in REQUIRED_PACKAGES:
        assert f"{module}:{pip_name}" in sh
        assert f"'{module}','{pip_name}'" in ps


def test_workflows_do_not_install_the_platform_specific_lockfile():
    """requirements.lock was made on Linux (pillow 13.0.0.post1 has no Windows build) and needs Python 3.12+."""
    for f in [".github/workflows/ci.yml", ".github/workflows/build-exe.yml", "scripts/build_exe.ps1"]:
        assert "requirements.lock" not in (ROOT / f).read_text(encoding="utf-8"), f


def test_release_workflow_only_makes_a_draft_after_tests():
    import yaml
    wf = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    triggers = wf.get("on", wf.get(True))
    assert list(triggers) == ["workflow_dispatch"]
    jobs = wf["jobs"]
    assert jobs["windows-app"]["needs"] == "test"
    text = (ROOT / ".github/workflows/release.yml").read_text()
    assert "--draft" in text and "desktop --check" in text and ".[desktop]" in text


def test_release_notes_use_the_version_section_or_unreleased():
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts" / "release_notes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = "# Changelog\n\n## Unreleased\n\n- new thing\n\n## 0.1.0 (unreleased)\n\n- old thing\n"
    assert "new thing" in mod.notes("1.0.0", log) and "old thing" not in mod.notes("1.0.0", log)
    assert "old thing" in mod.notes("0.1.0", log)
    assert "Run anyway" in mod.notes("1.0.0", log)
    assert mod.main(["not-a-version"]) == 2

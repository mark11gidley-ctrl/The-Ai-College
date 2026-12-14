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
    for argv in ([], ["--check"], ["presets", "list"]):
        monkeypatch.setattr("sys.argv", ["ai-hub.exe", *argv])
        assert mod.main() == 0
    assert seen == [["hub"], ["hub", "--check"], ["presets", "list"]]


def test_frozen_preflight_does_not_need_source_files(tmp_path, monkeypatch):
    import sys
    from aistudio.hub import preflight
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    checks = {c["name"]: c for c in preflight(tmp_path)}
    assert checks["repository files present"]["ok"] and checks["docs present"]["ok"]

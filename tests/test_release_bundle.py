"""The release bundle: contents, exclusions, checksum, and that the bundled launcher's preflight passes."""
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_release", ROOT / "scripts" / "build_release.py")
BR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BR)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    return BR.build(out), out


def test_bundle_has_launchers_installers_and_app(bundle):
    res, _ = bundle
    names = zipfile.ZipFile(res["zip"]).namelist()
    prefix = f"the-ai-college-{res['version']}/"
    for must in ["ai-hub", "ai-hub.cmd", "install.sh", "install.ps1", "aistudio/cli.py", "aistudio/hub.py", "docs/quickstart.md"]:
        assert prefix + must in names, must


def test_bundle_excludes_state_tests_and_caches(bundle):
    res, _ = bundle
    names = zipfile.ZipFile(res["zip"]).namelist()
    for bad in ["/.aistudio/", "/tests/", "__pycache__", "/.git/", "accounts.json", "sources.json", ".enc", "/pid"]:
        assert not any(bad in n for n in names), bad


def test_checksum_file_matches_zip(bundle):
    res, out = bundle
    line = (out / (Path(res["zip"]).name + ".sha256")).read_text().split()
    assert line[0] == hashlib.sha256(Path(res["zip"]).read_bytes()).hexdigest() == res["sha256"]


def test_leak_scan_refuses_to_bundle_a_secret(tmp_path, monkeypatch):
    bad = tmp_path / "x.txt"
    bad.write_text("key AKIA" + "A" * 16)
    assert BR.leaks(bad)
    monkeypatch.setattr(BR, "collect", lambda: [bad])
    with pytest.raises(SystemExit, match="refusing"):
        BR.build(tmp_path / "out")


def test_bundled_hub_preflight_passes_from_extracted_copy(bundle, tmp_path):
    res, _ = bundle
    zipfile.ZipFile(res["zip"]).extractall(tmp_path)
    root = tmp_path / f"the-ai-college-{res['version']}"
    from aistudio.hub import preflight
    checks = {c["name"]: c["ok"] for c in preflight(root)}
    assert checks["repository files present"] and checks["docs present"]

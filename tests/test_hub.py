"""The AI Hub: setup check, escaped page, loopback-only GET-only server, and installer syntax."""
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from aistudio import hub

ROOT = Path(__file__).resolve().parents[1]


def test_preflight_reports_each_check_with_a_name_and_status():
    checks = hub.preflight(ROOT)
    names = {c["name"] for c in checks}
    assert {"Python 3.10 or newer", "numpy installed", "repository files present",
            "state folder writable", "docs present"} <= names
    assert all(isinstance(c["ok"], bool) for c in checks)


def test_preflight_flags_a_folder_that_is_not_the_repo(tmp_path):
    checks = {c["name"]: c for c in hub.preflight(tmp_path)}
    assert checks["repository files present"]["ok"] is False
    assert checks["docs present"]["ok"] is False


def test_hub_page_escapes_detail_text_and_links_the_studio_and_browser_app():
    checks = [{"name": "x", "ok": False, "detail": "<script>alert(1)</script>"}]
    page = hub.hub_page(checks, "http://127.0.0.1:8765/", ROOT)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert 'href="http://127.0.0.1:8765/"' in page
    assert hub.BROWSER_APP_URL in page
    assert "Something needs fixing" in page


def test_hub_page_says_ready_when_every_check_passes():
    page = hub.hub_page([{"name": "x", "ok": True, "detail": "fine"}], "http://127.0.0.1:8765/", ROOT)
    assert "Everything is ready." in page


def test_hub_server_serves_only_the_page_on_loopback():
    server = ThreadingHTTPServer(("127.0.0.1", 0), hub._handler("<p>hi</p>"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/") as r:
            assert r.status == 200 and b"<p>hi</p>" in r.read()
        try:
            urlopen(Request(base + "/", data=b"x", method="POST"))
            raise AssertionError("POST should be refused")
        except HTTPError as exc:
            assert exc.code == 405
        try:
            urlopen(base + "/nope")
            raise AssertionError("unknown path should be 404")
        except HTTPError as exc:
            assert exc.code == 404
    finally:
        server.shutdown()
        server.server_close()


def _bash() -> str | None:
    """A real bash. On Windows, `bash` on PATH is often the WSL launcher, which fails without a Linux
    distribution installed, so use Git for Windows' bash there and skip if it is missing."""
    if sys.platform != "win32":
        return shutil.which("bash")
    for p in (Path(r"C:\Program Files\Git\bin\bash.exe"), Path(r"C:\Program Files (x86)\Git\bin\bash.exe")):
        if p.exists():
            return str(p)
    return None


def test_installer_and_launcher_have_valid_shell_syntax():
    bash = _bash()
    if bash is None:
        pytest.skip("no bash on this machine")
    for script in ("install.sh", "ai-hub"):
        subprocess.run([bash, "-n", script], check=True, cwd=ROOT)


def test_hub_check_command_exit_code(capsys):
    from aistudio.cli import main
    code = main(["hub", "--check", "--root", str(ROOT)])
    out = capsys.readouterr().out
    assert "numpy installed" in out
    assert code in (0, 2)


def test_windows_launcher_and_installer_exist_and_call_the_hub():
    cmd = (ROOT / "ai-hub.cmd").read_text(encoding="utf-8")
    assert "aistudio hub" in cmd and 'cd /d "%~dp0"' in cmd
    ps1 = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "ai-hub.cmd" in ps1 and "numpy" in ps1 and "ErrorActionPreference" in ps1

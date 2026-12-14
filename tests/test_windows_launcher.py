"""Static checks for the Windows launcher and installer. These run on any OS; they cannot run cmd.exe here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cmd_launcher_checks_version_before_using_python():
    text = (ROOT / "ai-hub.cmd").read_text(encoding="utf-8")
    assert "sys.version_info[:2] >= (3, 10)" in text
    # the old unchecked `where python` path must not run the hub without a version check
    assert "where python >nul" not in text


def test_cmd_launcher_uses_crlf_line_endings():
    raw = (ROOT / "ai-hub.cmd").read_bytes()
    assert b"\r\n" in raw and raw.count(b"\n") == raw.count(b"\r\n")


def test_installer_ps1_uses_crlf_and_no_bash_only_syntax():
    raw = (ROOT / "install.ps1").read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n")
    text = raw.decode("utf-8")
    assert "/dev/tty" not in text and "#!/" not in text


def test_no_posix_only_calls_in_package_without_guard():
    import re
    offenders = []
    for p in (ROOT / "aistudio").rglob("*.py"):
        if p.name == "jobs.py":
            continue  # guarded by os.name checks, see tests/test_jobs.py
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"os\.kill\(|signal\.SIGKILL|start_new_session", line):
                offenders.append(f"{p.relative_to(ROOT)}:{i}")
    assert not offenders, offenders

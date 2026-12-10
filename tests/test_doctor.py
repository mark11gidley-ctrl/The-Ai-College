import base64
import os
import subprocess
import sys
from pathlib import Path

from aistudio.security.crypto import generate_key

ROOT = Path(__file__).resolve().parents[1]


def _doctor(tmp_path, env_extra=None):
    env = {**os.environ, "PYTHONPATH": str(ROOT), **(env_extra or {})}
    return subprocess.run([sys.executable, "-m", "aistudio", "doctor"], capture_output=True, text=True,
                          cwd=str(tmp_path), env=env)


def test_doctor_runs_and_reports_key_as_absent_when_unset(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "AISTUDIO_KEY"}
    out = subprocess.run([sys.executable, "-m", "aistudio", "doctor"], capture_output=True, text=True,
                         cwd=str(tmp_path), env={**env, "PYTHONPATH": str(ROOT)})
    assert "AISTUDIO_KEY: not set" in out.stdout


def test_doctor_never_prints_the_key_value(tmp_path):
    key = generate_key()
    out = _doctor(tmp_path, {"AISTUDIO_KEY": key})
    assert key not in out.stdout and key not in out.stderr
    assert "32-byte key" in out.stdout


def test_bad_key_fails_with_a_fix_line_and_no_value(tmp_path):
    out = _doctor(tmp_path, {"AISTUDIO_KEY": "not-a-key!!"})
    assert out.returncode == 1
    assert "not valid base64" in out.stdout and "not-a-key" not in out.stdout
    assert "fix: regenerate with" in out.stdout


def test_short_key_is_flagged(tmp_path):
    short = base64.b64encode(b"x" * 16).decode()
    out = _doctor(tmp_path, {"AISTUDIO_KEY": short})
    assert out.returncode == 1 and "decodes to 16 bytes" in out.stdout


def test_every_failing_check_prints_exactly_one_fix(tmp_path):
    out = _doctor(tmp_path, {"AISTUDIO_KEY": "bad!"})
    lines = out.stdout.splitlines()
    failing = [i for i, l in enumerate(lines) if l.startswith("[!!]")]
    fixes = [l for l in lines if l.strip().startswith("fix:")]
    assert failing and len(fixes) == len(failing)

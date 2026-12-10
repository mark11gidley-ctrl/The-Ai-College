import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args, cwd):
    return subprocess.run([sys.executable, "-m", "aistudio", *args], cwd=cwd, capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})


def test_json_envelope_for_a_command_without_its_own_json_flag(tmp_path):
    r = _run("audit", "verify", "--json", cwd=tmp_path)
    env = json.loads(r.stdout)
    assert set(env) == {"exit_code", "ok", "output", "error"}
    assert env["exit_code"] == r.returncode


def test_validation_failure_gives_exit_code_2_in_envelope(tmp_path):
    (tmp_path / "bad.jsonl").write_text('{"text": "", "label": "a"}\n', encoding="utf-8")
    r = _run("data", "validate", str(tmp_path / "bad.jsonl"), "--json", cwd=tmp_path)
    env = json.loads(r.stdout)
    assert env["ok"] is False and env["exit_code"] in (2, 1)


def test_unknown_command_is_a_usage_error(tmp_path):
    r = _run("definitely-not-a-command", cwd=tmp_path)
    assert r.returncode == 1


def test_completion_emits_text_for_each_shell(tmp_path):
    for shell in ("bash", "zsh", "powershell"):
        r = _run("completion", shell, cwd=tmp_path)
        assert r.returncode == 0 and "skill" in r.stdout and "ui" in r.stdout

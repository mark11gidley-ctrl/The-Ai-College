import json
import sys
from pathlib import Path

import pytest

from aistudio.config import default_config
from aistudio.data import Record, write_records
from aistudio.jobs import CloudBackend, LocalBackend, SshBackend

ROOT = Path(__file__).resolve().parents[1]


def _inputs(tmp_path):
    recs = [Record(text=f"where is parcel {i}", label="tracking") for i in range(10)] + \
           [Record(text=f"refund this jacket {i}", label="returns") for i in range(10)]
    data = tmp_path / "d.jsonl"
    write_records(recs, data)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: job\ntrain:\n  epochs: 2\n  batch_size: 4\n  lr: 0.2\n  n_features: 1024\n"
                   "  checkpoint_every_steps: 0\n", encoding="utf-8")
    return cfg, data


def test_ssh_backend_refuses_unsafe_host_and_paths():
    with pytest.raises(TypeError):
        SshBackend()  # host and remote root are required
    with pytest.raises(ValueError):
        SshBackend("bad host; rm -rf /", "/srv/jobs")
    with pytest.raises(ValueError):
        SshBackend("ok-host", "relative/path")


def test_cloud_backend_refuses_without_a_client():
    from aistudio.jobs import MissingExtra
    with pytest.raises(MissingExtra, match="CloudClient"):
        CloudBackend()


def test_local_job_runs_to_completion_and_fetch_returns_run(tmp_path):
    cfg, data = _inputs(tmp_path)
    run = tmp_path / "run"
    b = LocalBackend(tmp_path / "jobs")
    # the CLI needs a classified dataset; classify it as public for this test
    from aistudio.security.classify import write_meta
    write_meta(data, "public")
    job = b.submit({"config": str(cfg), "data": str(data), "run_dir": str(run)})
    state = b.wait(job, timeout=120)
    assert state == "completed", b.logs(job)
    assert b.fetch(job) == run
    assert json.loads((run / "result.json").read_text())["status"] == "completed"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM cannot be caught on Windows, so cancel there stops the run without a final checkpoint")
def test_cancel_sends_sigterm_so_the_run_checkpoints_and_pauses(tmp_path):
    cfg, data = _inputs(tmp_path)
    from aistudio.security.classify import write_meta
    write_meta(data, "public")
    run = tmp_path / "run"
    # enough epochs that the run is still going when we cancel
    cfg.write_text(cfg.read_text().replace("epochs: 2", "epochs: 400"), encoding="utf-8")
    b = LocalBackend(tmp_path / "jobs")
    job = b.submit({"config": str(cfg), "data": str(data), "run_dir": str(run)})
    import time
    deadline = time.time() + 60
    while not (run / "checkpoints").exists() and time.time() < deadline:
        time.sleep(0.1)
    time.sleep(0.5)
    b.cancel(job)
    state = b.wait(job, timeout=120)
    assert state == "paused", b.logs(job)
    assert (run / "checkpoints" / "last.npz").exists()


def test_windows_liveness_never_sends_signal_zero(monkeypatch):
    """On Windows os.kill(pid, 0) can send CTRL_C_EVENT; pid_alive must use tasklist instead."""
    from aistudio import jobs as J
    calls = []

    class R:
        stdout = '"4242","python.exe","1234","Console","1","10,000 K"\n'

    monkeypatch.setattr(J.os, "name", "nt")
    monkeypatch.setattr(J.os, "kill", lambda *a: calls.append(a))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: R())
    assert J.pid_alive(4242) is True
    assert J.pid_alive(9999) is False
    assert calls == []


def test_windows_detach_uses_new_process_group(monkeypatch):
    from aistudio import jobs as J
    monkeypatch.setattr(J.os, "name", "nt")
    kw = J._detach_kwargs()
    assert "creationflags" in kw and "start_new_session" not in kw
    monkeypatch.setattr(J.os, "name", "posix")
    assert J._detach_kwargs() == {"start_new_session": True}


def test_status_rechecks_exit_record_when_wrapper_is_gone(tmp_path, monkeypatch):
    """The wrapper can write exit.json and quit between status()'s two checks; that is not a crash."""
    import aistudio.jobs as jobs
    b = LocalBackend(tmp_path / "jobs")
    d = tmp_path / "jobs" / "j1"
    d.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (d / "job.json").write_text(json.dumps({"spec": {"run_dir": str(run)}}), encoding="utf-8")
    (d / "wrapper.pid").write_text("12345", encoding="utf-8")

    def wrapper_finishes_now(pid):
        (d / "exit.json").write_text(json.dumps({"returncode": 0}), encoding="utf-8")
        return False

    monkeypatch.setattr(jobs, "pid_alive", wrapper_finishes_now)
    assert b.status("j1") == "completed"

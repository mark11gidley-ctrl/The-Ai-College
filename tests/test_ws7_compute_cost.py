"""Workstream 7: SSH job backend against a local fake host, cloud backend interface, cost preflight,
the monthly hard stop, and fixture-backed hosted-provider calls. No real host, account or network."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aistudio import cost
from aistudio.jobs import CloudBackend, CloudClient, MissingExtra, SshBackend
from aistudio.providers import BudgetExhausted, ProviderClient


ssh_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the fake host runs POSIX shell commands locally; the real backend targets a Linux host")


# ---- fake host: runs ssh commands locally with sh, and scp as a local copy ----------------------
def fake_host_runner(argv):
    if argv[0] == "ssh":
        p = subprocess.run(["sh", "-c", argv[2]], capture_output=True, text=True, timeout=60)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    if argv[0] == "scp":
        src = argv[2].split(":", 1)[1]
        dst = argv[3]
        shutil.copytree(src, dst)
        return 0, ""
    raise AssertionError(f"unexpected command {argv[0]}")


def _backend(tmp_path):
    return SshBackend("fake-host", str(tmp_path / "remote"), local_root=tmp_path / "fetched",
                      runner=fake_host_runner)


def _spec(tmp_path, ok=True):
    run = tmp_path / "remote_runs" / "r1"
    body = f"mkdir -p {run} && echo '{{\"status\": \"completed\"}}' > {run}/result.json"
    if not ok:
        body = "exit 3"
    return {"command": ["sh", "-c", body], "run_dir": str(run)}


def _wait(b, job):
    import time
    for _ in range(200):
        s = b.status(job)
        if s != "running":
            return s
        time.sleep(0.05)
    raise AssertionError("job did not finish")


# ---- SSH backend ---------------------------------------------------------------------------------
@ssh_only
def test_ssh_job_completes_and_reports_result_status(tmp_path):
    b = _backend(tmp_path)
    job = b.submit(_spec(tmp_path))
    assert _wait(b, job) == "completed"


@ssh_only
def test_ssh_failed_job_reports_failed(tmp_path):
    b = _backend(tmp_path)
    job = b.submit(_spec(tmp_path, ok=False))
    assert _wait(b, job) == "failed"


@ssh_only
def test_ssh_fetch_copies_the_run_folder_back(tmp_path):
    b = _backend(tmp_path)
    job = b.submit(_spec(tmp_path))
    _wait(b, job)
    local = b.fetch(job)
    assert (local / "result.json").exists()


@ssh_only
def test_ssh_logs_are_returned(tmp_path):
    b = _backend(tmp_path)
    job = b.submit({"command": ["sh", "-c", "echo hello from the host"], "run_dir": str(tmp_path / "none")})
    _wait(b, job)
    assert "hello from the host" in b.logs(job)


@ssh_only
def test_ssh_unknown_job_is_a_key_error(tmp_path):
    b = _backend(tmp_path)
    with pytest.raises(KeyError):
        b.status("not-a-job")


@ssh_only
def test_ssh_refuses_a_failed_submit(tmp_path):
    def refuse(argv):
        return 255, "connection refused"
    b = SshBackend("fake-host", str(tmp_path / "remote"), runner=refuse)
    with pytest.raises(RuntimeError, match="connection refused"):
        b.submit({"command": ["true"], "run_dir": "/x"})


@ssh_only
def test_ssh_cancel_stops_a_running_job(tmp_path):
    b = _backend(tmp_path)
    job = b.submit({"command": ["sh", "-c", "sleep 30"], "run_dir": str(tmp_path / "none")})
    assert b.status(job) == "running"
    b.cancel(job)
    import time
    for _ in range(100):
        if b.status(job) != "running":
            break
        time.sleep(0.05)
    assert b.status(job) != "running"


# ---- cloud backend interface ---------------------------------------------------------------------
class MemoryCloud(CloudClient):
    def __init__(self):
        self.jobs = {}

    def submit(self, spec):
        jid = f"cloud-{len(self.jobs) + 1}"
        self.jobs[jid] = {"spec": spec, "state": "completed"}
        return jid

    def status(self, job_id):
        return self.jobs[job_id]["state"]

    def logs(self, job_id):
        return "logs for " + job_id

    def cancel(self, job_id):
        self.jobs[job_id]["state"] = "cancelled"

    def fetch(self, job_id):
        return Path("/nonexistent") / job_id


def test_cloud_backend_delegates_to_its_client():
    b = CloudBackend(MemoryCloud())
    job = b.submit({"config": "c", "data": "d", "run_dir": "r"})
    assert b.status(job) == "completed" and b.logs(job).startswith("logs for")
    b.cancel(job)
    assert b.status(job) == "cancelled"


# ---- cost preflight and budget ------------------------------------------------------------------
def _client(tmp_path, budget=10_000, transport=None):
    return ProviderClient("fake", transport or (lambda p, m: ("ok", 10, 5)), price_in_per_mtok=1.0,
                          price_out_per_mtok=2.0, monthly_token_budget=budget,
                          usage_log=tmp_path / "usage.jsonl", sleep=lambda s: None)


def test_estimate_is_arithmetic_on_length_and_max_tokens():
    est = cost.estimate(["a" * 400, "b" * 800], max_tokens=100, price_in_per_mtok=1.0, price_out_per_mtok=2.0)
    assert est["calls"] == 2 and est["tokens_in"] == 100 + 200 and est["tokens_out_max"] == 200
    assert est["cost_max"] == pytest.approx(300 / 1e6 * 1.0 + 200 / 1e6 * 2.0, rel=1e-6)


def test_preflight_refuses_a_batch_that_would_exceed_the_budget(tmp_path):
    c = _client(tmp_path, budget=500)
    with pytest.raises(BudgetExhausted):
        cost.preflight(c, ["x" * 4000] * 10, max_tokens=100)


def test_preflight_passes_and_reports_remaining(tmp_path):
    c = _client(tmp_path, budget=100_000)
    out = cost.preflight(c, ["hello world"], max_tokens=50)
    assert out["tokens_budget_remaining"] > 0


def test_hard_stop_after_monthly_budget_is_used(tmp_path):
    c = _client(tmp_path, budget=200)
    c.call("first prompt " * 3, max_tokens=50)  # records usage
    with pytest.raises(BudgetExhausted):
        for i in range(50):
            c.call(f"more prompt {i} " * 10, max_tokens=50)


# ---- fixture-backed provider ----------------------------------------------------------------------
def test_fixture_transport_replays_recorded_responses(tmp_path):
    fx = tmp_path / "fx.json"
    cost.record_fixtures(fx, [("summarise this", "a short summary", 12, 4)], max_tokens=64)
    c = _client(tmp_path, transport=cost.fixture_transport(fx))
    text, usage = c.call("summarise this", max_tokens=64)
    assert text == "a short summary" and usage.tokens_in == 12


def test_unrecorded_prompt_fails_loudly(tmp_path):
    fx = tmp_path / "fx.json"
    cost.record_fixtures(fx, [("known", "ok", 1, 1)], max_tokens=64)
    c = _client(tmp_path, transport=cost.fixture_transport(fx))
    with pytest.raises(KeyError, match="fixture"):
        c.call("never recorded", max_tokens=64)


def test_fixture_is_keyed_by_max_tokens(tmp_path):
    fx = tmp_path / "fx.json"
    cost.record_fixtures(fx, [("p", "t", 1, 1)], max_tokens=64)
    with pytest.raises(KeyError):
        cost.fixture_transport(fx)("p", 128)

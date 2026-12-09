"""Job interface: submit, status, logs, cancel, fetch. The app does not depend on the backend.

Implemented: LocalBackend. Its job runs in a wrapper process that forwards SIGTERM to the
training process, so cancel triggers a checkpoint (the preemption path) rather than losing work.

Not implemented: SshBackend and CloudBackend. They raise NotImplementedError with the reason,
because this environment has no network and no remote host or cloud account.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from aistudio.config import RunConfig  # noqa: F401  (kept for typing consumers)

TERMINAL = {"completed", "early_stopped", "incomplete", "paused", "budget_exceeded", "failed", "cancelled"}


class JobBackend(ABC):
    @abstractmethod
    def submit(self, spec: dict) -> str: ...

    @abstractmethod
    def status(self, job_id: str) -> str: ...

    @abstractmethod
    def logs(self, job_id: str) -> str: ...

    @abstractmethod
    def cancel(self, job_id: str) -> None: ...

    @abstractmethod
    def fetch(self, job_id: str) -> Path: ...


class LocalBackend(JobBackend):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, job_id: str) -> Path:
        d = self.root / job_id
        if not d.exists():
            raise KeyError(f"no job {job_id}")
        return d

    def submit(self, spec: dict) -> str:
        """spec: {"config": path, "data": path, "run_dir": path, "allow_sensitive": bool}"""
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = self.root / job_id
        d.mkdir(parents=True)
        cmd = [sys.executable, "-m", "aistudio", "train", spec["config"], spec["data"], spec["run_dir"]]
        if spec.get("allow_sensitive"):
            cmd.append("--allow-sensitive")
        (d / "job.json").write_text(json.dumps({"spec": spec, "cmd": cmd, "submitted": time.time()}, indent=2))
        log = open(d / "stdout.log", "w")
        wrapper = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("_job_wrapper.py")), str(d), *cmd],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[1]),
            start_new_session=True,
        )
        (d / "wrapper.pid").write_text(str(wrapper.pid))
        return job_id

    def status(self, job_id: str) -> str:
        d = self._dir(job_id)
        exit_file = d / "exit.json"
        if exit_file.exists():
            exit_info = json.loads(exit_file.read_text())
            if exit_info.get("returncode") not in (0, None):
                return "failed"
            run_result = Path(json.loads((d / "job.json").read_text())["spec"]["run_dir"]) / "result.json"
            if run_result.exists():
                return json.loads(run_result.read_text())["status"]
            return "failed"
        pid = int((d / "wrapper.pid").read_text())
        try:
            os.kill(pid, 0)
            return "running"
        except ProcessLookupError:
            return "failed"  # wrapper died without writing an exit record

    def logs(self, job_id: str) -> str:
        p = self._dir(job_id) / "stdout.log"
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def cancel(self, job_id: str) -> None:
        d = self._dir(job_id)
        if self.status(job_id) != "running":
            return
        os.kill(int((d / "wrapper.pid").read_text()), signal.SIGTERM)

    def fetch(self, job_id: str) -> Path:
        d = self._dir(job_id)
        run_dir = Path(json.loads((d / "job.json").read_text())["spec"]["run_dir"])
        if not (run_dir / "result.json").exists():
            raise FileNotFoundError(f"job {job_id} has no finished result yet")
        return run_dir

    def wait(self, job_id: str, timeout: float = 600.0, poll: float = 0.2) -> str:
        end = time.time() + timeout
        while time.time() < end:
            state = self.status(job_id)
            if state != "running":
                return state
            time.sleep(poll)
        raise TimeoutError(f"job {job_id} still running after {timeout}s")


class SshBackend(JobBackend):
    def __init__(self, *_, **__):
        raise NotImplementedError("SSH backend needs a reachable host; none is available in this environment")

    def submit(self, spec): raise NotImplementedError
    def status(self, job_id): raise NotImplementedError
    def logs(self, job_id): raise NotImplementedError
    def cancel(self, job_id): raise NotImplementedError
    def fetch(self, job_id): raise NotImplementedError


class CloudBackend(JobBackend):
    def __init__(self, *_, **__):
        raise NotImplementedError("cloud backend needs an account and network; not available here, and "
                                  "a paid run also needs a cost estimate approved first")

    def submit(self, spec): raise NotImplementedError
    def status(self, job_id): raise NotImplementedError
    def logs(self, job_id): raise NotImplementedError
    def cancel(self, job_id): raise NotImplementedError
    def fetch(self, job_id): raise NotImplementedError

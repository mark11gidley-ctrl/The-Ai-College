"""Job interface: submit, status, logs, cancel, fetch. The app does not depend on the backend.

LocalBackend runs jobs on this machine in a wrapper process that forwards SIGTERM to training, so
cancel checkpoints instead of losing work. SshBackend runs jobs on a host you configure through ssh
and scp, or through an injected runner (the tests use a local fake host). CloudBackend delegates to a
CloudClient you provide; no cloud client ships with this package, and without one it refuses.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable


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


def _detach_kwargs() -> dict:
    """Start the job in its own process group so Ctrl+C in the terminal does not reach it.
    On POSIX that is a new session; on Windows it is CREATE_NEW_PROCESS_GROUP."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def pid_alive(pid: int) -> bool:
    """True when a process with this id exists. Never sends a signal to check.

    On Windows, os.kill(pid, 0) is not a probe (signal 0 maps to CTRL_C_EVENT and can reach the
    wrong process group), so we ask tasklist instead."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import subprocess as _sp
        try:
            out = _sp.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                          capture_output=True, text=True, timeout=10).stdout
        except (OSError, _sp.SubprocessError):
            return False
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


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
        (d / "job.json").write_text(json.dumps({"spec": spec, "cmd": cmd, "submitted": time.time()}, indent=2), encoding="utf-8")
        log = open(d / "stdout.log", "w")
        wrapper = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("_job_wrapper.py")), str(d), *cmd],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(__file__).resolve().parents[1]),
            **_detach_kwargs(),
        )
        (d / "wrapper.pid").write_text(str(wrapper.pid), encoding="utf-8")
        return job_id

    def status(self, job_id: str) -> str:
        d = self._dir(job_id)
        exit_file = d / "exit.json"
        if exit_file.exists():
            exit_info = json.loads(exit_file.read_text(encoding="utf-8"))
            if exit_info.get("returncode") not in (0, None):
                return "failed"
            run_result = Path(json.loads((d / "job.json").read_text(encoding="utf-8"))["spec"]["run_dir"]) / "result.json"
            if run_result.exists():
                return json.loads(run_result.read_text(encoding="utf-8"))["status"]
            return "failed"
        pid = int((d / "wrapper.pid").read_text(encoding="utf-8"))
        if pid_alive(pid):
            return "running"
        # The wrapper may have written its exit record and quit between the check above and this one,
        # so look once more before calling it a crash.
        if exit_file.exists():
            return self.status(job_id)
        return "failed"  # wrapper died without writing an exit record

    def logs(self, job_id: str) -> str:
        p = self._dir(job_id) / "stdout.log"
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def cancel(self, job_id: str) -> None:
        d = self._dir(job_id)
        if self.status(job_id) != "running":
            return
        os.kill(int((d / "wrapper.pid").read_text(encoding="utf-8")), signal.SIGTERM)

    def fetch(self, job_id: str) -> Path:
        d = self._dir(job_id)
        run_dir = Path(json.loads((d / "job.json").read_text(encoding="utf-8"))["spec"]["run_dir"])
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


HOST_RE = re.compile(r"^[A-Za-z0-9._@-]+$")


def _subprocess_runner(argv: list[str]) -> tuple[int, str]:
    p = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


class SshBackend(JobBackend):
    """Runs jobs on a remote host. Paths in the spec are remote paths; the host must already have the
    config and data. Remote layout: <remote_root>/<job_id>/ with job.json, stdout.log, pid, exit_code."""

    def __init__(self, host: str, remote_root: str, *, local_root: str | Path = ".aistudio/fetched",
                 runner: Callable[[list[str]], tuple[int, str]] | None = None, python: str = "python3"):
        if not HOST_RE.match(host or ""):
            raise ValueError("host must be a plain host name or alias from your ssh config")
        if not str(remote_root).startswith("/") or any(c in str(remote_root) for c in "\\\n;|&`$"):
            raise ValueError("remote_root must be an absolute path with no shell metacharacters")
        self.host = host
        self.remote_root = str(remote_root).rstrip("/")
        self.local_root = Path(local_root)
        self.runner = runner or _subprocess_runner
        self.python = python

    def _sh(self, cmd: str) -> tuple[int, str]:
        return self.runner(["ssh", self.host, cmd])

    def _dir(self, job_id: str) -> str:
        if not re.match(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$", job_id):
            raise KeyError(f"no job {job_id}")
        return f"{self.remote_root}/{job_id}"

    def submit(self, spec: dict) -> str:
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = self._dir(job_id)
        if spec.get("command"):
            argv = list(spec["command"])
        else:
            argv = [self.python, "-m", "aistudio", "train", spec["config"], spec["data"], spec["run_dir"]]
            if spec.get("allow_sensitive"):
                argv.append("--allow-sensitive")
        body = json.dumps({"spec": spec, "cmd": argv, "submitted": time.time()}, indent=2)
        # Only the job itself runs in the background, with all its output detached, so the ssh call returns.
        cmd = (f"mkdir -p {shlex.quote(d)} && cd {shlex.quote(d)} && printf %s {shlex.quote(body)} > job.json && "
               f"( ( {shlex.join(argv)} ; echo $? > exit_code.tmp ; mv exit_code.tmp exit_code ) "
               f"> stdout.log 2>&1 & echo $! > pid ) "
               f"</dev/null >/dev/null 2>&1")
        rc, out = self._sh(cmd)
        if rc != 0:
            raise RuntimeError(f"remote submit failed: {out.strip()[:300]}")
        return job_id

    def _job_info(self, job_id: str) -> dict:
        rc, out = self._sh(f"cat {shlex.quote(self._dir(job_id))}/job.json")
        if rc != 0:
            raise KeyError(f"no job {job_id}")
        return json.loads(out)

    def status(self, job_id: str) -> str:
        d = shlex.quote(self._dir(job_id))
        probe = (f"cd {d} 2>/dev/null || {{ echo MISSING; exit 0; }}; "
                 "if [ -f exit_code ]; then echo \"EXIT $(cat exit_code)\"; "
                 "elif [ ! -f pid ]; then echo RUNNING; "  # submitted, not yet started
                 "elif kill -0 $(cat pid) 2>/dev/null; then echo RUNNING; "
                 # The job may have finished between the two checks above: look for its exit code again
                 # before calling it failed. The code is written to a temp file and renamed, so a reader
                 # never sees a half-written file.
                 "elif [ -f exit_code ]; then echo \"EXIT $(cat exit_code)\"; else echo \"EXIT 1\"; fi")
        rc, out = self._sh(probe)
        lines = out.strip().splitlines()
        state = lines[-1] if lines else "MISSING"
        if state == "MISSING":
            raise KeyError(f"no job {job_id}")
        if state == "RUNNING":
            return "running"
        if state == "EXIT 0":
            run_dir = self._job_info(job_id)["spec"].get("run_dir")
            if run_dir:
                rc2, res = self._sh(f"cat {shlex.quote(run_dir)}/result.json")
                if rc2 == 0:
                    return json.loads(res)["status"]
        return "failed"

    def logs(self, job_id: str) -> str:
        rc, out = self._sh(f"cat {shlex.quote(self._dir(job_id))}/stdout.log 2>/dev/null")
        return out if rc == 0 else ""

    def cancel(self, job_id: str) -> None:
        if self.status(job_id) != "running":
            return
        self._sh(f"kill $(cat {shlex.quote(self._dir(job_id))}/pid)")

    def fetch(self, job_id: str) -> Path:
        run_dir = self._job_info(job_id)["spec"].get("run_dir")
        if not run_dir:
            raise FileNotFoundError(f"job {job_id} has no run directory")
        dest = self.local_root / job_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        rc, out = self.runner(["scp", "-r", f"{self.host}:{run_dir}", str(dest)])
        if rc != 0:
            raise FileNotFoundError(f"could not copy {run_dir} from {self.host}: {out.strip()[:200]}")
        return dest

    def wait(self, job_id: str, timeout: float = 600.0, poll: float = 0.2) -> str:
        end = time.time() + timeout
        while time.time() < end:
            state = self.status(job_id)
            if state != "running":
                return state
            time.sleep(poll)
        raise TimeoutError(f"job {job_id} still running after {timeout}s")


class MissingExtra(RuntimeError):
    pass


class CloudClient(ABC):
    """What a cloud backend needs from a provider client. Implement it for your account."""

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


class CloudBackend(JobBackend):
    """Delegates every call to a CloudClient. Without one it refuses, and nothing is connected."""

    def __init__(self, client: CloudClient | None = None):
        if client is None:
            raise MissingExtra("the cloud backend needs a CloudClient for your account; none is configured. "
                               "Nothing is connected by default.")
        self.client = client

    def submit(self, spec: dict) -> str:
        return self.client.submit(spec)

    def status(self, job_id: str) -> str:
        return self.client.status(job_id)

    def logs(self, job_id: str) -> str:
        return self.client.logs(job_id)

    def cancel(self, job_id: str) -> None:
        self.client.cancel(job_id)

    def fetch(self, job_id: str) -> Path:
        return self.client.fetch(job_id)

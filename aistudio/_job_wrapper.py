"""Runs one job command, forwards SIGTERM to it, and records its exit code.

Usage: python _job_wrapper.py JOB_DIR CMD...
"""
import json
import signal
import subprocess
import sys
from pathlib import Path


def main():
    job_dir = Path(sys.argv[1])
    cmd = sys.argv[2:]
    child = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)

    def forward(signum, frame):
        child.send_signal(signal.SIGTERM)  # the child checkpoints at the next step, then exits

    signal.signal(signal.SIGTERM, forward)
    rc = child.wait()
    (job_dir / "exit.json").write_text(json.dumps({"returncode": rc}), encoding="utf-8")


if __name__ == "__main__":
    main()

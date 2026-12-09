"""Child process for test_kill_resume.py: trains, then SIGKILLs itself at a given step."""
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_kill_resume import cfg  # noqa: E402
from tests.test_train import make_splits  # noqa: E402
from aistudio.train import train  # noqa: E402

run_dir, every, crash_at = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def log(event):
    if event.get("event") == "step" and event["step"] == crash_at:
        os.kill(os.getpid(), signal.SIGKILL)


train(cfg(every), make_splits(), run_dir, data_hash="kill-test", log=log)
print("finished without being killed", file=sys.stderr)
sys.exit(1)

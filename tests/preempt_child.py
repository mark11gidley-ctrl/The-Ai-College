"""Child process for the SIGTERM preemption test: installs the handler, trains, and gets SIGTERM."""
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aistudio.train import train  # noqa: E402
from aistudio.train.loop import install_sigterm_handler  # noqa: E402
from tests.test_kill_resume import cfg  # noqa: E402
from tests.test_train import make_splits  # noqa: E402

install_sigterm_handler()


def log(event):
    if event.get("event") == "step" and event["step"] == 5:
        os.kill(os.getpid(), signal.SIGTERM)  # what a cloud shutdown would send


res = train(cfg(5), make_splits(), sys.argv[1], data_hash="kill-test", log=log)
print("STATUS", res.status, flush=True)

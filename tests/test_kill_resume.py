"""Real SIGKILL tests: the training process kills itself mid-run, then we resume.

Unlike the in-process fault injection in test_train.py, the child process here dies
with SIGKILL, so nothing in it can run cleanup code. The resumed weights must still
match an uninterrupted run exactly.
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aistudio.config import default_config
from aistudio.train import CheckpointStore, train

from tests.test_train import make_splits

CHILD = Path(__file__).with_name("kill_child.py")
ROOT = Path(__file__).resolve().parents[1]


def cfg(every):
    return default_config(name="kill", train={
        "epochs": 4, "batch_size": 4, "lr": 0.2, "grad_accum": 2, "n_features": 2 ** 12,
        "seed": 3, "scheduler": "cosine", "warmup_steps": 2, "checkpoint_every_steps": every,
        "keep_top_k": 2, "patience": 99,
    })


def weights(run_dir):
    z = np.load(Path(run_dir) / "model_state.npz")
    return z["W"], z["b"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals: Windows has no SIGKILL, and SIGTERM cannot be caught to checkpoint")
def test_sigkill_mid_run_then_resume_matches_clean_run(tmp_path):
    crash_at = 7  # the run has 12 steps; checkpoints at 5 and 10 mean resume replays a few steps
    proc = subprocess.run(
        [sys.executable, str(CHILD), str(tmp_path / "crash"), "5", str(crash_at)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == -signal.SIGKILL, proc.stderr
    assert (tmp_path / "crash" / "checkpoints" / "last.npz").exists()

    splits = make_splits()
    train(cfg(5), splits, tmp_path / "clean", data_hash="kill-test")
    events = []
    res = train(cfg(5), splits, tmp_path / "crash", data_hash="kill-test", log=events.append)
    resumed = [e for e in events if e["event"] == "resumed"]
    assert resumed and 0 < resumed[0]["step"] <= crash_at
    assert crash_at - resumed[0]["step"] <= 5  # never lose more than one interval
    assert res.status == "completed"

    cw, cb = weights(tmp_path / "clean")
    rw, rb = weights(tmp_path / "crash")
    assert np.array_equal(cw, rw) and np.array_equal(cb, rb)


def test_stale_tmp_from_interrupted_save_is_removed(tmp_path):
    d = tmp_path / "ck"
    d.mkdir()
    (d / "last.npz.tmp").write_bytes(b"partial")
    (d / "manifest.json.tmp").write_text("{", encoding="utf-8")
    store = CheckpointStore(d)
    assert sorted(store.removed_stale_tmp) == ["last.npz.tmp", "manifest.json.tmp"]
    assert not list(d.glob("*.tmp"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals: Windows has no SIGKILL, and SIGTERM cannot be caught to checkpoint")
def test_checkpoint_interval_controls_lost_work(tmp_path):
    # With a checkpoint every 2 steps, a kill at step 7 should lose at most 2 steps.
    proc = subprocess.run(
        [sys.executable, str(CHILD), str(tmp_path / "w"), "2", "7"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == -signal.SIGKILL
    events = []
    train(cfg(2), make_splits(), tmp_path / "w", data_hash="kill-test", log=events.append)
    step = [e for e in events if e["event"] == "resumed"][0]["step"]
    assert 7 - step <= 2


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals: Windows has no SIGKILL, and SIGTERM cannot be caught to checkpoint")
def test_sigterm_preemption_checkpoints_and_resume_matches(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "tests" / "preempt_child.py"), str(tmp_path / "pre")],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "STATUS paused" in proc.stdout, proc.stdout + proc.stderr
    assert (tmp_path / "pre" / "checkpoints" / "last.npz").exists()

    splits = make_splits()
    train(cfg(5), splits, tmp_path / "clean", data_hash="kill-test")
    events = []
    res = train(cfg(5), splits, tmp_path / "pre", data_hash="kill-test", log=events.append)
    assert res.status == "completed"
    assert [e for e in events if e["event"] == "resumed"][0]["step"] == 5
    cw, cb = weights(tmp_path / "clean")
    pw, pb = weights(tmp_path / "pre")
    assert np.array_equal(cw, pw) and np.array_equal(cb, pb)

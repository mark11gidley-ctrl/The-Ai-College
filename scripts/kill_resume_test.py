"""Phase 0 kill test: run training in a subprocess, SIGKILL it, then resume.

Usage:
  python3 scripts/kill_resume_test.py <run_dir> <checkpoint_every_steps> [kill_after_seconds]

Run the same command twice: the first call is killed by the harness that launched it
(see docs/phase0-audit.md for the exact procedure); the second resumes from the last
checkpoint and prints STATUS when finished.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aistudio.config import default_config  # noqa: E402
from aistudio.data import Record, stratified_split  # noqa: E402
from aistudio.train import train  # noqa: E402


def main():
    run = pathlib.Path(sys.argv[1])
    every = int(sys.argv[2])
    recs = [Record(text=f"word{i % 97} token{i % 1013} item {i} tail{i % 31} extra", label=str(i % 4))
            for i in range(40000)]
    splits = stratified_split(recs, val=0.05, test=0.05, seed=0)
    cfg = default_config(name="kill", train={"epochs": 8, "batch_size": 64, "lr": 0.1,
                                             "n_features": 2 ** 16,
                                             "checkpoint_every_steps": every, "keep_top_k": 2})

    def log(event):
        if event.get("event") == "resumed":
            print("RESUMED at step", event.get("step"), flush=True)

    res = train(cfg, splits, run, data_hash="kill", log=log)
    print("STATUS", res.status, "steps", res.steps, flush=True)


if __name__ == "__main__":
    main()

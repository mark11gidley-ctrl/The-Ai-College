"""Phase 0 smoke test: timed clean -> split -> train on a tiny synthetic set.

Run from anywhere:  python3 scripts/smoke_phase0.py
Prints timings, throughput, validation accuracy, and peak RSS as JSON.
"""
import json
import pathlib
import resource
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aistudio.config import default_config  # noqa: E402
from aistudio.data import CleanConfig, Record, clean, stratified_split  # noqa: E402
from aistudio.train import train  # noqa: E402


def main():
    recs = []
    for i in range(300):
        recs.append(Record(text=f"where is my parcel tracking number {i} please", label="tracking"))
        recs.append(Record(text=f"I want to return this jacket for a refund {i}", label="returns"))
        recs.append(Record(text=f"what time are you open on saturday {i}", label="hours"))

    t0 = time.time()
    kept, _ = clean(recs, CleanConfig())
    t_clean = time.time() - t0

    t0 = time.time()
    splits = stratified_split(kept, val=0.1, test=0.1, seed=0)
    t_split = time.time() - t0

    cfg = default_config(name="smoke", train={"epochs": 3, "batch_size": 32, "lr": 0.2,
                                              "n_features": 2 ** 16, "checkpoint_every_steps": 0})
    run = pathlib.Path(tempfile.mkdtemp())
    t0 = time.time()
    res = train(cfg, splits, run, data_hash="smoke")
    t_train = time.time() - t0

    print(json.dumps({
        "records": len(recs),
        "clean_s": round(t_clean, 3), "split_s": round(t_split, 3), "train_s": round(t_train, 3),
        "steps": res.steps, "status": res.status, "tokens_per_sec": res.tokens_per_sec,
        "val_accuracy": res.history[-1]["val_accuracy"],
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }, indent=1))


if __name__ == "__main__":
    main()

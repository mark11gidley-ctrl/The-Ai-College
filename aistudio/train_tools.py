"""Phase 2 tools: learning-rate finder to CSV, and learning curves from a finished run.

Both are read-only with respect to existing runs; the finder writes only the CSV you name.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from aistudio.data import read_records, stratified_split
from aistudio.profiles import resolve
from aistudio.train.model import featurize_all
from aistudio.train.optim import lr_finder


def find_lr(profile: str, data_path: str, out_csv: str, *, steps: int = 40, seed: int = 0) -> dict:
    cfg = resolve(profile, {"seed": seed})
    recs = read_records(data_path)
    splits = stratified_split(recs, val=cfg.split.val, test=cfg.split.test, seed=seed)
    labels = sorted({r.label for r in splits.train})
    lid = {lab: i for i, lab in enumerate(labels)}
    t = cfg.train
    ex = featurize_all([r.text for r in splits.train], t.ngram_max, t.n_features)
    y = np.array([lid[r.label] for r in splits.train], dtype=np.int64)
    out = lr_finder(ex, y, t.n_features, len(labels), steps=steps, batch_size=t.batch_size, seed=seed)
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["lr", "loss", "smoothed_loss"])
        for lr, loss, sm in zip(out["lrs"], out["losses"], out["smoothed"]):
            w.writerow([f"{lr:.6g}", f"{loss:.6f}", f"{sm:.6f}"])
    return {"csv": str(path), "suggested_lr": out["suggested_lr"], "method": out["method"],
            "diverged_in_range": out["diverged_in_range"],
            "profile": profile, "note": "suggestion from one sweep; confirm with bench before changing a profile"}


def curves(run_dir: str, out_csv: str | None = None) -> dict:
    """Per-epoch curves from a run, plus where early stopping sat relative to the best epoch."""
    run = Path(run_dir)
    hist = json.loads((run / "history.json").read_text(encoding="utf-8"))
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if not hist:
        raise ValueError(f"{run}: no epochs recorded")
    best_epoch = min(hist, key=lambda h: h["val_loss"])["epoch"]
    last_epoch = hist[-1]["epoch"]
    patience = json.loads((run / "config.json").read_text(encoding="utf-8"))["config"]["train"]["patience"]
    if out_csv:
        with Path(out_csv).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "lr"])
            for h in hist:
                w.writerow([h["epoch"], f"{h['train_loss']:.6f}", f"{h['val_loss']:.6f}",
                            f"{h['val_accuracy']:.4f}", f"{h['lr']:.6g}"])
    return {"run": run.name, "status": result["status"], "epochs": last_epoch, "best_epoch_by_val_loss": best_epoch,
            "epochs_after_best": last_epoch - best_epoch, "patience": patience,
            "stopped_by_patience": result["status"] == "early_stopped",
            "best_val_accuracy": max(h["val_accuracy"] for h in hist),
            "csv": out_csv}

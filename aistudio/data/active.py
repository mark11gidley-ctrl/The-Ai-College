"""Active learning: rank unlabelled records by model uncertainty and write a labelling batch.

The batch goes to a NEW file with an empty label column. The original dataset is never changed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

METHODS = ("entropy", "margin", "least_confidence")


def uncertainty(probs: np.ndarray, method: str) -> np.ndarray:
    """Higher means more uncertain. probs is n x classes."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    p = np.asarray(probs, dtype=float)
    if p.size == 0:
        return np.zeros(0)
    if method == "entropy":
        return -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1)
    if method == "least_confidence":
        return 1.0 - p.max(axis=1)
    top2 = np.sort(p, axis=1)[:, -2:] if p.shape[1] > 1 else np.zeros((p.shape[0], 2))
    return 1.0 - (top2[:, 1] - top2[:, 0])


def rank(run_dir, records, method: str = "entropy", n: int = 50) -> list[dict]:
    from aistudio.eval.run import predict_probs
    probs, _labels = predict_probs(run_dir, records)
    if len(probs) == 0:
        return []
    scores = uncertainty(probs, method)
    order = np.argsort(-scores, kind="stable")[:n]
    return [{"id": str(records[i].id), "text": records[i].text, "score": round(float(scores[i]), 6)}
            for i in order]


def export_batch(batch: list[dict], out: str | Path) -> int:
    """New JSONL file: id, text, empty label, score. The label is filled in by a human."""
    p = Path(out)
    with p.open("w", encoding="utf-8") as fh:
        for row in batch:
            fh.write(json.dumps({"id": row["id"], "text": row["text"], "label": "", "score": row["score"]},
                                ensure_ascii=False) + "\n")
    return len(batch)

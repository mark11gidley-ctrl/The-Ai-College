"""Explainability for a trained run: per-prediction feature contributions, global weight importance,
and error-analysis rows. Everything is read-only and runs locally.

The featuriser hashes n-grams into buckets, so a bucket cannot be turned back into text on its own.
Per-prediction explanations recover the text of each feature from the input itself (the n-grams it
contains), which is exact. Global importance shows bucket ids; pass a corpus to name them.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from aistudio.text import ngrams, stable_hash
from aistudio.train.model import featurize

TOP_DEFAULT = 10


def _load(run_dir: str | Path):
    from aistudio.config import RunConfig
    from aistudio.security.model_io import load_model_arrays
    run = Path(run_dir)
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    return arrs["W"], arrs["b"], labels, cfg.train.ngram_max, cfg.train.n_features


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def explain_text(run_dir: str | Path, text: str, top: int = TOP_DEFAULT) -> dict:
    """Why the model predicts what it predicts for one text.

    For the predicted class, each feature's contribution is weight x value. The contributions plus the
    class bias add up to the class logit, and that sum is checked against the model's own logit.
    """
    W, b, labels, n_max, n_features = _load(run_dir)
    ex = featurize(text, n_max, n_features)
    z = W[:, ex.idx].astype(np.float64) @ ex.val.astype(np.float64) + b if ex.idx.size else b.astype(np.float64)
    probs = _softmax(z)
    c = int(np.argmax(z))
    contrib = (W[c, ex.idx].astype(np.float64) * ex.val.astype(np.float64)) if ex.idx.size else np.zeros(0)

    # Map each bucket present in the text back to the n-gram strings that produced it.
    names: dict[int, list[str]] = defaultdict(list)
    for g in dict.fromkeys(ngrams(text, n_max)):
        names[stable_hash(g, n_features)].append(g)

    rows = []
    for idx, val, con in zip(ex.idx.tolist(), ex.val.tolist(), contrib.tolist()):
        rows.append({"bucket": int(idx), "ngrams": names.get(int(idx), []), "value": round(val, 6),
                     "contribution": round(con, 6)})
    rows.sort(key=lambda r: r["contribution"], reverse=True)
    total = float(contrib.sum() + b[c])
    return {
        "predicted": labels[c],
        "probability": round(float(probs[c]), 4),
        "logit": round(float(z[c]), 6),
        "bias": round(float(b[c]), 6),
        "logit_check": round(total - float(z[c]), 9),
        "supporting": [r for r in rows if r["contribution"] > 0][:top],
        "opposing": [r for r in rows if r["contribution"] < 0][-top:][::-1],
        "features_in_text": len(rows),
    }


def global_importance(run_dir: str | Path, top: int = TOP_DEFAULT, corpus: Iterable[str] | None = None) -> dict:
    """Largest-weight features per class. Without a corpus the buckets stay unnamed (hashing is one-way)."""
    W, _b, labels, n_max, n_features = _load(run_dir)
    names: dict[int, list[str]] = defaultdict(list)
    if corpus is not None:
        for text in corpus:
            for g in dict.fromkeys(ngrams(text, n_max)):
                names[stable_hash(g, n_features)].append(g)
    out = {}
    for c, label in enumerate(labels):
        order = np.argsort(-W[c])[:top]
        out[label] = [{"bucket": int(i), "weight": round(float(W[c, i]), 6),
                       "ngrams": sorted(set(names.get(int(i), [])))[:5]} for i in order]
    return {"per_class": out, "named": corpus is not None,
            "note": "Weights are per hashed bucket. Buckets shared by several n-grams are ambiguous."}


def error_rows(run_dir: str | Path, records) -> list[dict]:
    """One row per record: id, true label, predicted label, probability, and whether it is wrong."""
    from aistudio.eval.run import predict_probs
    probs, labels = predict_probs(run_dir, records)
    rows = []
    for i, r in enumerate(records):
        if len(probs) == 0:
            break
        j = int(np.argmax(probs[i]))
        rows.append({"id": str(r.id), "text": r.text, "label": r.label, "predicted": labels[j],
                     "probability": round(float(probs[i, j]), 4), "correct": labels[j] == r.label})
    return rows


def error_summary(rows: list[dict]) -> dict:
    wrong = [r for r in rows if not r["correct"]]
    pairs: dict[str, int] = defaultdict(int)
    for r in wrong:
        pairs[f"{r['label']} -> {r['predicted']}"] += 1
    return {"total": len(rows), "wrong": len(wrong),
            "accuracy": round(1 - len(wrong) / len(rows), 4) if rows else None,
            "confusions": dict(sorted(pairs.items(), key=lambda kv: -kv[1]))}


def write_error_export(rows: list[dict], out: str | Path, only_wrong: bool = True) -> int:
    """Write error rows as JSONL. Returns the number of rows written."""
    chosen = [r for r in rows if not r["correct"] or not only_wrong]
    p = Path(out)
    with p.open("w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(chosen)

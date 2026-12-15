"""Evaluate a finished run on a set of records, with results cached by model and suite hash."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from aistudio.config import RunConfig
from aistudio.data import Record
from aistudio.eval.metrics import METRICS_VERSION, accuracy, confusion_matrix, macro_f1, perplexity
from aistudio.train.model import LogReg, featurize_all, softmax


def suite_hash(records: list[Record]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: (r.id or "", r.text, r.label)):
        h.update(json.dumps([r.id, r.text, r.label], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_run(run_dir: str | Path, records: list[Record], *, use_cache: bool = True) -> dict:
    run = Path(run_dir)
    from aistudio.security.model_io import load_model_arrays, model_hash as _mh
    model_hash_value = _mh(run)
    suite = suite_hash(records)
    cache_file = run / "eval.json"
    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("model_hash") == model_hash_value and cached.get("suite_hash") == suite \
                and cached.get("metrics_version") == METRICS_VERSION:
            return {**cached, "cached": True}

    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    lid = {lab: i for i, lab in enumerate(labels)}
    known = [r for r in records if r.label in lid]
    skipped = len(records) - len(known)

    arrs = load_model_arrays(run)
    model = LogReg(arrs["W"].shape[1], arrs["W"].shape[0])
    model.load_arrays(arrs, 0)
    ex = featurize_all([r.text for r in known], cfg.train.ngram_max, cfg.train.n_features)
    y = np.array([lid[r.label] for r in known], dtype=np.int64)
    probs = softmax(model.logits(ex).astype(np.float64)) if known else np.zeros((0, len(labels)))
    pred = probs.argmax(axis=1) if known else np.zeros(0, dtype=np.int64)
    nll = float(-np.log(np.maximum(probs[np.arange(len(y)), y], 1e-12)).mean()) if known else float("nan")

    result = {
        "metrics_version": METRICS_VERSION,
        "model_hash": model_hash_value,
        "suite_hash": suite,
        "n": len(known),
        "skipped_unknown_label": skipped,
        "metrics": {
            "accuracy": accuracy(y, pred),
            "macro_f1": macro_f1(y, pred, len(labels)) if known else float("nan"),
            "nll": nll,
            "perplexity": perplexity(nll),
        },
        "labels": labels,
        "confusion": confusion_matrix(y, pred, len(labels)).tolist() if known else [],
        "note": "perplexity here is exp(mean NLL) of the classifier's label distribution, "
                "not a language-model perplexity.",
    }
    cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {**result, "cached": False}


def predict_labels(run_dir: str | Path, records: list[Record]) -> list[str | None]:
    """Predicted label per record, in order. None for records whose text cannot be scored."""
    from aistudio.security.model_io import load_model_arrays
    run = Path(run_dir)
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    model = LogReg(arrs["W"].shape[1], arrs["W"].shape[0])
    model.load_arrays(arrs, 0)
    if not records:
        return []
    ex = featurize_all([r.text for r in records], cfg.train.ngram_max, cfg.train.n_features)
    idx = model.predict(ex)
    return [labels[int(i)] for i in idx]


def predict_probs(run_dir: str | Path, records: list[Record]):
    """Softmax probabilities per record (n x classes) and the label order. Runs from other families
    (embedbag, tinyformer, embedhead) are sent to their own code, so predict and batch work for every run."""
    from aistudio.families import family_of
    from aistudio.security.model_io import load_model_arrays
    run = Path(run_dir)
    if family_of(run) != "logreg":
        from aistudio.families import predict_probs as family_probs
        return family_probs(run, [r.text for r in records])
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    model = LogReg(arrs["W"].shape[1], arrs["W"].shape[0])
    model.load_arrays(arrs, 0)
    ex = featurize_all([r.text for r in records], cfg.train.ngram_max, cfg.train.n_features)
    if not ex:
        return np.zeros((0, len(labels))), labels
    return softmax(model.logits(ex).astype(np.float64)), labels

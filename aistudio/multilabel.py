"""Multi-label classification: each example can carry several labels. One logistic output per label,
trained with per-example SGD on binary cross-entropy. Each label gets its own decision threshold,
tuned for F1 on validation data. Labels named "parent/child" form a hierarchy: a child is kept only
when its parent is also predicted."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from aistudio.train.model import featurize_all

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 3)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


class MultiLabelLogReg:
    def __init__(self, n_features: int, n_labels: int):
        self.W = np.zeros((n_labels, n_features), dtype=np.float32)
        self.b = np.zeros(n_labels, dtype=np.float32)

    def scores(self, batch) -> np.ndarray:
        out = np.zeros((len(batch), self.W.shape[0]))
        for i, ex in enumerate(batch):
            if ex.idx.size:
                out[i] = self.W[:, ex.idx] @ ex.val + self.b
            else:
                out[i] = self.b
        return _sig(out)

    def fit(self, batch, Y: np.ndarray, *, epochs: int = 20, lr: float = 0.5, seed: int = 0) -> None:
        rng = np.random.RandomState(seed)
        for _ in range(epochs):
            for i in rng.permutation(len(batch)):
                ex = batch[i]
                if not ex.idx.size:
                    continue
                p = _sig(self.W[:, ex.idx] @ ex.val + self.b)
                g = (p - Y[i]).astype(np.float32)
                self.W[:, ex.idx] -= lr * np.outer(g, ex.val)
                self.b -= lr * g


def tune_thresholds(probs: np.ndarray, Y: np.ndarray) -> list[float]:
    """Per label, the grid threshold with the best F1 on validation. Ties go to the threshold nearest 0.5."""
    out = []
    for j in range(Y.shape[1]):
        best, best_t = -1.0, 0.5
        for t in THRESHOLD_GRID:
            pred = probs[:, j] >= t
            tp = float(np.sum(pred & (Y[:, j] == 1)))
            fp = float(np.sum(pred & (Y[:, j] == 0)))
            fn = float(np.sum(~pred & (Y[:, j] == 1)))
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > best + 1e-12 or (abs(f1 - best) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
                best, best_t = f1, float(t)
        out.append(best_t)
    return out


def enforce_hierarchy(predicted: set[str]) -> set[str]:
    """Drop any child label whose parent is not predicted. Parent is the part before the last '/'."""
    kept = set()
    for lab in predicted:
        if "/" in lab:
            parent = lab.rsplit("/", 1)[0]
            if parent not in predicted:
                continue
        kept.add(lab)
    return kept


def encode_labels(label_sets: list[list[str]], labels: list[str]) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    Y = np.zeros((len(label_sets), len(labels)), dtype=np.int64)
    for i, ls in enumerate(label_sets):
        for l in ls:
            Y[i, idx[l]] = 1
    return Y


def train_multilabel(run_dir, texts: list[str], label_sets: list[list[str]], val_texts: list[str],
                     val_label_sets: list[list[str]], *, n_max: int = 2, n_features: int = 2 ** 12,
                     epochs: int = 20, lr: float = 0.5, seed: int = 0) -> Path:
    labels = sorted({l for ls in label_sets + val_label_sets for l in ls})
    model = MultiLabelLogReg(n_features, len(labels))
    model.fit(featurize_all(texts, n_max, n_features), encode_labels(label_sets, labels),
              epochs=epochs, lr=lr, seed=seed)
    val_probs = model.scores(featurize_all(val_texts, n_max, n_features))
    thresholds = tune_thresholds(val_probs, encode_labels(val_label_sets, labels))
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    from aistudio.security.model_io import save_model_arrays
    save_model_arrays(run, {"W": model.W, "b": model.b})
    (run / "result.json").write_text(json.dumps({"labels": labels}, indent=2), encoding="utf-8")
    (run / "family.json").write_text(json.dumps({"family": "multilabel", "n_max": n_max, "n_features": n_features,
                                                 "thresholds": dict(zip(labels, thresholds))}, indent=2),
                                     encoding="utf-8")
    return run


def predict_multilabel(run_dir, texts: list[str]) -> list[dict]:
    from aistudio.security.model_io import load_model_arrays
    run = Path(run_dir)
    meta = json.loads((run / "family.json").read_text(encoding="utf-8"))
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    model = MultiLabelLogReg(arrs["W"].shape[1], arrs["W"].shape[0])
    model.W[...], model.b[...] = arrs["W"], arrs["b"]
    probs = model.scores(featurize_all(texts, meta["n_max"], meta["n_features"]))
    out = []
    for i in range(len(texts)):
        scores = {l: round(float(probs[i, j]), 4) for j, l in enumerate(labels)}
        chosen = {l for j, l in enumerate(labels) if probs[i, j] >= meta["thresholds"][l]}
        out.append({"labels": sorted(enforce_hierarchy(chosen)), "scores": scores})
    return out

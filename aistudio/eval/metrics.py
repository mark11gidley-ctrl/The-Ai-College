"""Classification metrics. Pure numpy so they run without extra dependencies.

Version METRICS_VERSION is stored with every result; change it when a definition changes,
so cached results from the old definition are not reused.
"""
from __future__ import annotations

import math

import numpy as np

METRICS_VERSION = "1"


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean F1 over classes that appear in either the truth or the predictions."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    present = (cm.sum(axis=0) + cm.sum(axis=1)) > 0
    if not present.any():
        return float("nan")
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[present].mean())


def perplexity(mean_nll: float) -> float:
    """exp of the mean negative log-likelihood per example (nats)."""
    if mean_nll is None or math.isnan(mean_nll):
        return float("nan")
    return float(math.exp(min(mean_nll, 700.0)))

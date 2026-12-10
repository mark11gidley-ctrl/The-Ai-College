"""Calibration beyond temperature scaling: Platt scaling and isotonic regression, with expected
calibration error and a reliability table. Calibration is fitted on a validation split only; the
test split must stay untouched. Inputs are confidence scores and 0/1 correctness."""
from __future__ import annotations

import numpy as np


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_table(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(m.sum()),
                     "confidence": round(float(conf[m].mean()), 4) if m.any() else None,
                     "accuracy": round(float(correct[m].mean()), 4) if m.any() else None})
    return rows


def reliability_markdown(rows: list[dict]) -> str:
    lines = ["| Bin | Count | Mean confidence | Accuracy |", "|---|---:|---:|---:|"]
    for r in rows:
        if r["count"]:
            lines.append(f"| {r['bin']} | {r['count']} | {r['confidence']} | {r['accuracy']} |")
    return "\n".join(lines) + "\n"


class PlattScaler:
    """sigmoid(a * logit(conf) + b), fitted by gradient descent on log loss."""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    @staticmethod
    def _logit(conf):
        c = np.clip(np.asarray(conf, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(c / (1 - c))

    def fit(self, conf, correct, steps: int = 2000, lr: float = 0.05) -> "PlattScaler":
        x = self._logit(conf)
        y = np.asarray(correct, dtype=float)
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(self.a * x + self.b)))
            g = p - y
            self.a -= lr * float(np.mean(g * x))
            self.b -= lr * float(np.mean(g))
        return self

    def predict(self, conf) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * self._logit(conf) + self.b)))


class IsotonicScaler:
    """Non-decreasing step function fitted with the pool-adjacent-violators algorithm."""

    def __init__(self):
        self.xs = np.array([0.0, 1.0])
        self.ys = np.array([0.0, 1.0])

    def fit(self, conf, correct) -> "IsotonicScaler":
        x_all = np.asarray(conf, dtype=float)
        y_all = np.asarray(correct, dtype=float)
        # Group identical scores first so each distinct score starts as one block.
        uniq, inv = np.unique(x_all, return_inverse=True)
        sums = np.bincount(inv, weights=y_all, minlength=uniq.size)
        counts = np.bincount(inv, minlength=uniq.size).astype(float)
        blocks = [[sums[i] / counts[i], counts[i], uniq[i]] for i in range(uniq.size)]  # [mean, weight, x]
        stack: list[list[float]] = []
        for b in blocks:
            stack.append(b)
            while len(stack) > 1 and stack[-2][0] > stack[-1][0]:
                m2, w2, x2 = stack.pop()
                m1, w1, _ = stack.pop()
                w = w1 + w2
                stack.append([(m1 * w1 + m2 * w2) / w, w, x2])
        self.xs = np.array([s[2] for s in stack])
        self.ys = np.array([s[0] for s in stack])
        return self

    def predict(self, conf) -> np.ndarray:
        return np.interp(np.asarray(conf, dtype=float), self.xs, self.ys)

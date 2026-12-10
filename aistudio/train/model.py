"""Hashing featurizer and a numpy logistic regression with AdamW.

Features are hashed n-grams (blake2b, so stable across processes), L2-normalised
term frequencies. Weights are dense (classes x n_features) float32 arrays.

Precision: ``fp16_emulated`` runs the forward and backward pass on weights
rounded to float16, while the optimiser keeps float32 master weights. This is
the same division of labour as mixed-precision training on GPUs. It is emulated
on CPU, so it shows the numerical effect, not the speed-up.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..text import ngrams, stable_hash


@dataclass
class Example:
    idx: np.ndarray   # int64 feature indices
    val: np.ndarray   # float32 values, L2-normalised


def featurize(text: str, n_max: int, n_features: int) -> Example:
    counts = Counter(stable_hash(g, n_features) for g in ngrams(text, n_max))
    if not counts:
        return Example(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))
    idx = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    val = np.fromiter((1.0 + np.log(c) for c in counts.values()), dtype=np.float32, count=len(counts))
    val /= np.linalg.norm(val) or 1.0
    return Example(idx, val)


def featurize_all(texts: list[str], n_max: int, n_features: int) -> list[Example]:
    return [featurize(t, n_max, n_features) for t in texts]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class LogReg:
    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes = n_classes
        self.W = np.zeros((n_classes, n_features), dtype=np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        # AdamW state
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0

    # ---- forward / backward -------------------------------------------
    def _weights_for_forward(self, precision: str) -> tuple[np.ndarray, np.ndarray]:
        if precision == "fp16_emulated":
            return self.W.astype(np.float16).astype(np.float32), self.b.astype(np.float16).astype(np.float32)
        return self.W, self.b

    @staticmethod
    def _flatten(batch: list[Example]):
        """Concatenate a batch into flat arrays: feature ids, values, row id per entry, and row starts."""
        lengths = np.fromiter((len(e.idx) for e in batch), dtype=np.int64, count=len(batch))
        if lengths.sum() == 0:
            return (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int64),
                    np.zeros(0, np.int64), lengths)
        flat_idx = np.concatenate([e.idx for e in batch])
        flat_val = np.concatenate([e.val for e in batch]).astype(np.float32, copy=False)
        rows = np.repeat(np.arange(len(batch), dtype=np.int64), lengths)
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        return flat_idx, flat_val, rows, starts, lengths

    def _row_sums(self, contrib: np.ndarray, starts: np.ndarray, lengths: np.ndarray, n_rows: int) -> np.ndarray:
        """Sum contiguous segments of each row of contrib (C x nnz) into C x n_rows."""
        out = np.zeros((self.n_classes, n_rows), dtype=np.float32)
        nz = lengths > 0
        if nz.any():
            out[:, nz] = np.add.reduceat(contrib, starts[nz], axis=1)
        return out

    def logits(self, batch: list[Example], precision: str = "fp32") -> np.ndarray:
        W, b = self._weights_for_forward(precision)
        flat_idx, flat_val, _rows, starts, lengths = self._flatten(batch)
        if flat_idx.size == 0:
            return np.tile(b, (len(batch), 1)).astype(np.float32)
        contrib = W[:, flat_idx] * flat_val              # C x nnz
        return self._row_sums(contrib, starts, lengths, len(batch)).T + b

    def _forward_probs(self, batch, y, precision, smoothing):
        W, b = self._weights_for_forward(precision)
        flat_idx, flat_val, rows, starts, lengths = self._flatten(batch)
        n = len(batch)
        if flat_idx.size == 0:
            z = np.tile(b, (n, 1)).astype(np.float32)
        else:
            z = self._row_sums(W[:, flat_idx] * flat_val, starts, lengths, n).T + b
        p = softmax(z.astype(np.float64))
        C = self.n_classes
        q = np.zeros_like(p)
        q[np.arange(n), y] = 1.0
        if smoothing:
            q = (1.0 - smoothing) * q + smoothing / C   # smoothed targets; gradient is p - q
        return p, q, flat_idx, flat_val, rows

    def loss_and_grads(self, batch: list[Example], y: np.ndarray, precision: str = "fp32",
                       sample_w: np.ndarray | None = None, smoothing: float = 0.0):
        """Sum of per-example cross-entropy and summed gradients (not averaged). Dense over features.

        sample_w scales each example's loss and gradient (class weighting). smoothing mixes the one-hot
        target with the uniform distribution. Vectorised: one gather for the forward pass and one
        weighted bincount per class for the gradient.
        """
        p, q, flat_idx, flat_val, rows = self._forward_probs(batch, y, precision, smoothing)
        n = len(batch)
        w = np.ones(n) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
        loss = float(-(w[:, None] * q * np.log(np.maximum(p, 1e-12))).sum())
        g = ((p - q) * w[:, None]).astype(np.float32)     # n x C
        gb = g.sum(axis=0)
        gW = np.zeros_like(self.W)
        if flat_idx.size:
            w_nnz = g[rows] * flat_val[:, None]           # nnz x C
            for c in range(self.n_classes):
                gW[c] = np.bincount(flat_idx, weights=w_nnz[:, c], minlength=self.n_features)
        return loss, gW, gb

    def sparse_loss_and_grads(self, batch: list[Example], y: np.ndarray, precision: str = "fp32",
                              sample_w: np.ndarray | None = None, smoothing: float = 0.0):
        """Same maths as loss_and_grads, but the weight gradient is returned only for the features
        that occur in the batch: (loss, uidx, gWu, gb) with gWu of shape (C, len(uidx))."""
        p, q, flat_idx, flat_val, rows = self._forward_probs(batch, y, precision, smoothing)
        n = len(batch)
        w = np.ones(n) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
        loss = float(-(w[:, None] * q * np.log(np.maximum(p, 1e-12))).sum())
        g = ((p - q) * w[:, None]).astype(np.float32)
        gb = g.sum(axis=0)
        if flat_idx.size == 0:
            return loss, np.zeros(0, np.int64), np.zeros((self.n_classes, 0), np.float32), gb
        uidx, inv = np.unique(flat_idx, return_inverse=True)
        gWu = np.zeros((self.n_classes, uidx.size), dtype=np.float32)
        w_nnz = g[rows] * flat_val[:, None]
        for c in range(self.n_classes):
            gWu[c] = np.bincount(inv, weights=w_nnz[:, c], minlength=uidx.size)
        return loss, uidx, gWu, gb

    def predict(self, batch: list[Example]) -> np.ndarray:
        return self.logits(batch).argmax(axis=1)

    # ---- optimiser ----------------------------------------------------
    def adamw_step(self, gW: np.ndarray, gb: np.ndarray, lr: float, weight_decay: float,
                   beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.t += 1
        bc1 = 1 - beta1 ** self.t
        bc2 = 1 - beta2 ** self.t
        for p, g, m, v, decay in ((self.W, gW, self.mW, self.vW, True), (self.b, gb, self.mb, self.vb, False)):
            # In-place moment updates and one temporary for the denominator (same maths as the
            # textbook form, fewer allocations per step).
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * np.square(g)
            denom = np.sqrt(v)
            denom *= 1.0 / np.sqrt(bc2)
            denom += eps
            update = m / denom
            update *= 1.0 / bc1
            if decay and weight_decay:
                update += weight_decay * p
            update *= lr
            p -= update.astype(np.float32)

    def adamw_step_lazy(self, uidx: np.ndarray, gWu: np.ndarray, gb: np.ndarray, lr: float,
                        weight_decay: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        """Lazy AdamW: only the features in uidx are updated (moments and weights), so the cost per step
        scales with the features in the batch, not with n_features. Features that do not occur in a step
        keep their moments unchanged for that step. This is not identical to dense AdamW when some
        features are absent from a batch; it is identical when every feature is present in every step."""
        self.t += 1
        bc1 = 1 - beta1 ** self.t
        bc2 = 1 - beta2 ** self.t
        if uidx.size:
            m = self.mW[:, uidx] * beta1 + (1 - beta1) * gWu
            v = self.vW[:, uidx] * beta2 + (1 - beta2) * np.square(gWu)
            self.mW[:, uidx] = m
            self.vW[:, uidx] = v
            update = (m / bc1) / (np.sqrt(v / bc2) + eps)
            if weight_decay:
                update += weight_decay * self.W[:, uidx]
            self.W[:, uidx] -= (lr * update).astype(np.float32)
        self.mb *= beta1
        self.mb += (1 - beta1) * gb
        self.vb *= beta2
        self.vb += (1 - beta2) * np.square(gb)
        self.b -= (lr * (self.mb / bc1) / (np.sqrt(self.vb / bc2) + eps)).astype(np.float32)

    # ---- state (de)serialisation --------------------------------------
    def state_arrays(self) -> dict[str, np.ndarray]:
        return {"W": self.W, "b": self.b, "mW": self.mW, "vW": self.vW, "mb": self.mb, "vb": self.vb}

    def load_arrays(self, arrs: dict[str, np.ndarray], t: int) -> None:
        self.W[...] = arrs["W"]
        self.b[...] = arrs["b"]
        self.mW[...] = arrs["mW"]
        self.vW[...] = arrs["vW"]
        self.mb[...] = arrs["mb"]
        self.vb[...] = arrs["vb"]
        self.t = int(t)

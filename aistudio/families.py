"""Model-family registry. Every family exposes the same three calls, so `predict` and the CLI work
the same way whatever a run was trained with. A run records its family in family.json; a run without
that file is a logreg run from before the registry existed.

Families shipped here are pure numpy:
- logreg: the existing hashed-n-gram logistic regression (train through `aistudio train`).
- embedbag: hashed n-gram embedding bag (mean of learned bucket vectors) and a softmax head.
The PyTorch families (tinyformer, embedhead) live in aistudio/torchfam.py and need the torch extra;
predict_probs below sends their runs there.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from aistudio.train.model import featurize_all, softmax

FAMILY_FILE = "family.json"
DEFAULT_FAMILY = "logreg"


def family_of(run_dir: str | Path) -> str:
    f = Path(run_dir) / FAMILY_FILE
    return json.loads(f.read_text(encoding="utf-8"))["family"] if f.exists() else DEFAULT_FAMILY


# ---- embedding bag ----------------------------------------------------------
class EmbedBag:
    """Each text becomes the value-weighted sum of its bucket embeddings, then a softmax over classes."""

    def __init__(self, n_features: int, n_classes: int, dim: int = 32, seed: int = 0):
        rng = np.random.RandomState(seed)
        self.E = (rng.randn(n_features, dim) * 0.1).astype(np.float32)
        self.V = (rng.randn(n_classes, dim) * 0.1).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        self.n_features, self.n_classes, self.dim = n_features, n_classes, dim

    def hidden(self, batch) -> np.ndarray:
        H = np.zeros((len(batch), self.dim), dtype=np.float32)
        for i, ex in enumerate(batch):
            if ex.idx.size:
                H[i] = ex.val @ self.E[ex.idx]
        return H

    def probs(self, batch) -> np.ndarray:
        if not batch:
            return np.zeros((0, self.n_classes))
        z = self.hidden(batch) @ self.V.T + self.b
        return softmax(z.astype(np.float64))

    def train_epoch(self, batch, y: np.ndarray, lr: float) -> float:
        n = len(batch)
        H = self.hidden(batch)
        z = H @ self.V.T + self.b
        p = softmax(z.astype(np.float64))
        q = np.zeros_like(p)
        q[np.arange(n), y] = 1.0
        loss = float(-np.log(np.maximum(p[np.arange(n), y], 1e-12)).mean())
        g = ((p - q) / n).astype(np.float32)
        dV = g.T @ H
        db = g.sum(axis=0)
        dH = g @ self.V
        dE = np.zeros_like(self.E)
        for i, ex in enumerate(batch):
            if ex.idx.size:
                np.add.at(dE, ex.idx, np.outer(ex.val, dH[i]))
        self.E -= lr * dE
        self.V -= lr * dV
        self.b -= lr * db
        return loss

    def arrays(self) -> dict[str, np.ndarray]:
        return {"E": self.E, "V": self.V, "b": self.b}


def _train_embedbag(cfg: dict, texts: list[str], labels: list[str], *, n_max: int, n_features: int,
                    epochs: int = 30, lr: float = 0.5, dim: int = 32, seed: int = 0) -> tuple[EmbedBag, list[str]]:
    label_list = sorted(set(labels))
    lid = {l: i for i, l in enumerate(label_list)}
    y = np.array([lid[l] for l in labels], dtype=np.int64)
    ex = featurize_all(texts, n_max, n_features)
    model = EmbedBag(n_features, len(label_list), dim=dim, seed=seed)
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        order = rng.permutation(len(ex))
        model.train_epoch([ex[i] for i in order], y[order], lr)
    return model, label_list


FAMILIES: dict[str, dict[str, Callable]] = {
    "embedbag": {"train": _train_embedbag},
}


def train_embedbag(run_dir: str | Path, texts: list[str], labels: list[str], *, n_max: int = 2,
                   n_features: int = 2 ** 12, epochs: int = 30, lr: float = 0.5, dim: int = 32,
                   seed: int = 0) -> Path:
    from aistudio.security.model_io import save_model_arrays
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    model, label_list = _train_embedbag({}, texts, labels, n_max=n_max, n_features=n_features,
                                        epochs=epochs, lr=lr, dim=dim, seed=seed)
    save_model_arrays(run, model.arrays())
    (run / "result.json").write_text(json.dumps({"labels": label_list}, indent=2), encoding="utf-8")
    (run / "family.json").write_text(json.dumps({"family": "embedbag", "n_max": n_max, "n_features": n_features,
                                                 "dim": dim, "epochs": epochs, "lr": lr, "seed": seed}, indent=2),
                                     encoding="utf-8")
    return run


def load_embedbag(run_dir: str | Path) -> tuple[EmbedBag, list[str], dict]:
    from aistudio.security.model_io import load_model_arrays
    run = Path(run_dir)
    meta = json.loads((run / FAMILY_FILE).read_text(encoding="utf-8"))
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    arrs = load_model_arrays(run)
    m = EmbedBag(arrs["E"].shape[0], arrs["V"].shape[0], dim=arrs["E"].shape[1])
    m.E[...], m.V[...], m.b[...] = arrs["E"], arrs["V"], arrs["b"]
    return m, labels, meta


def predict_probs(run_dir: str | Path, texts: list[str]) -> tuple[np.ndarray, list[str]]:
    """Family-independent: returns probabilities (n x classes) and the label order for any run."""
    fam = family_of(run_dir)
    if fam == "embedbag":
        model, labels, meta = load_embedbag(run_dir)
        ex = featurize_all(texts, meta["n_max"], meta["n_features"])
        return model.probs(ex), labels
    if fam in ("tinyformer", "embedhead"):
        from aistudio import torchfam
        return torchfam.predict_probs(run_dir, texts)
    if fam == "logreg":
        from aistudio.eval.run import predict_probs as lr_probs
        from aistudio.data.schema import Record
        recs = [Record(text=t, label="_", id=str(i)) for i, t in enumerate(texts)]
        return lr_probs(run_dir, recs)
    raise ValueError(f"unknown family {fam!r}")


def family_names() -> list[str]:
    from aistudio.torchfam import TORCH_FAMILIES
    return ["logreg", *sorted(FAMILIES), *TORCH_FAMILIES]

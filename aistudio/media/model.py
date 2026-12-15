"""A dense softmax classifier for image and sound features, trained, saved and loaded as a run.

A run folder holds media.json (what it is, its labels and scores) and weights.npz (the numbers).
Training standardises each feature with the training set's mean and spread, then runs full-batch
gradient descent with weight decay. A fifth of each label is held back to score the model, and the
score is compared with always guessing the commonest label, so a useless model shows as useless.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .features import FEATURE_VERSION, KINDS, MediaError

FORMAT = "aicollege-media/1"
MIN_PER_LABEL = 4
MAX_FILES = 20_000


def find_examples(folder: str | Path, kind: str) -> list[tuple[Path, str]]:
    """A folder with one subfolder per label: photos/scratched/*.jpg, photos/clean/*.jpg."""
    exts, _ = KINDS[kind]
    folder = Path(folder)
    if not folder.is_dir():
        raise MediaError(f"{folder} is not a folder")
    out = []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(sub.iterdir()):
            if f.is_file() and f.suffix.lower() in exts and not f.is_symlink():
                out.append((f, sub.name))
                if len(out) > MAX_FILES:
                    raise MediaError(f"more than {MAX_FILES} files; train on a smaller set first")
    counts = Counter(lbl for _, lbl in out)
    if len(counts) < 2:
        raise MediaError(f"{folder} needs at least two subfolders of {kind} files, one per label "
                         f"(found {len(counts)})")
    few = sorted(lbl for lbl, n in counts.items() if n < MIN_PER_LABEL)
    if few:
        raise MediaError(f"each label needs at least {MIN_PER_LABEL} files; too few in: {', '.join(few)}")
    return out


def _split(labels: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified: a fifth of each label (at least one) is held back."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for lbl in sorted(set(labels)):
        idx = np.array([i for i, x in enumerate(labels) if x == lbl])
        rng.shuffle(idx)
        k = max(1, len(idx) // 5)
        test.extend(idx[:k]); train.extend(idx[k:])
    return np.array(sorted(train)), np.array(sorted(test))


class MediaModel:
    def __init__(self, kind: str, labels: list[str], W, b, mean, std, metrics=None):
        self.kind, self.labels = kind, list(labels)
        self.W, self.b, self.mean, self.std = W, b, mean, std
        self.metrics = metrics or {}

    def probs(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.W.T + self.b
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict_files(self, files: list[str | Path]) -> list[dict]:
        _, extract = KINDS[self.kind]
        X = np.stack([extract(f) for f in files])
        P = self.probs(X)
        out = []
        for f, p in zip(files, P):
            order = np.argsort(-p)
            out.append({"file": str(f), "predicted": self.labels[order[0]],
                        "confidence": round(float(p[order[0]]), 4),
                        "next": {self.labels[i]: round(float(p[i]), 4) for i in order[1:3]}})
        return out

    def save(self, run: str | Path) -> None:
        run = Path(run)
        run.mkdir(parents=True, exist_ok=True)
        np.savez(run / "weights.npz", W=self.W, b=self.b, mean=self.mean, std=self.std)
        (run / "media.json").write_text(json.dumps({
            "format": FORMAT, "kind": self.kind, "labels": self.labels,
            "feature_version": FEATURE_VERSION, "metrics": self.metrics}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, run: str | Path) -> "MediaModel":
        run = Path(run)
        mp = run / "media.json"
        if not mp.exists():
            raise MediaError(f"{run} is not an image or sound specialist (no media.json)")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("format") != FORMAT or meta.get("kind") not in KINDS:
            raise MediaError(f"{run} was made by a different version of this tool")
        if meta.get("feature_version") != FEATURE_VERSION:
            raise MediaError(f"{run} uses older features; train it again")
        with np.load(run / "weights.npz", allow_pickle=False) as z:
            W, b, mean, std = z["W"], z["b"], z["mean"], z["std"]
        if W.shape != (len(meta["labels"]), mean.shape[0]):
            raise MediaError(f"{run} has weights that do not match its labels")
        return cls(meta["kind"], meta["labels"], W, b, mean, std, meta.get("metrics"))


def fit(X: np.ndarray, y: np.ndarray, n_classes: int, *, epochs: int = 300, lr: float = 0.5,
        weight_decay: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    W = np.zeros((n_classes, d), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    Y = np.eye(n_classes)[y]
    for _ in range(epochs):
        z = X @ W.T + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) / n
        W -= lr * (g.T @ X + weight_decay * W)
        b -= lr * g.sum(axis=0)
    return W.astype(np.float32), b.astype(np.float32)


def train(folder: str | Path, kind: str, run: str | Path, *, epochs: int = 300, seed: int = 0,
          progress=None) -> MediaModel:
    if kind not in KINDS:
        raise MediaError(f"kind must be one of {sorted(KINDS)}")
    examples = find_examples(folder, kind)
    _, extract = KINDS[kind]
    feats = []
    for i, (f, _) in enumerate(examples, 1):
        feats.append(extract(f))
        if progress:
            progress(i, len(examples))
    X = np.stack(feats).astype(np.float64)
    names = [lbl for _, lbl in examples]
    labels = sorted(set(names))
    y = np.array([labels.index(x) for x in names])
    tr, te = _split(names, seed)
    mean = X[tr].mean(axis=0)
    std = X[tr].std(axis=0)
    std[std < 1e-6] = 1.0
    Z = (X - mean) / std
    W, b = fit(Z[tr], y[tr], len(labels), epochs=epochs)
    model = MediaModel(kind, labels, W, b, mean.astype(np.float32), std.astype(np.float32))
    pred = model.probs(X[te].astype(np.float32)).argmax(axis=1)
    acc = float((pred == y[te]).mean())
    common = Counter(y[tr].tolist()).most_common(1)[0][0]
    baseline = float((y[te] == common).mean())
    wrong = Counter((labels[a], labels[p]) for a, p in zip(y[te], pred) if a != p)
    # Refit on everything for the saved model; the score above came from the held-back fifth.
    Wa, ba = fit(Z, y, len(labels), epochs=epochs)
    model.W, model.b = Wa, ba
    model.metrics = {
        "accuracy": round(acc, 4), "baseline": round(baseline, 4), "test_files": int(len(te)),
        "train_files": int(len(tr)), "per_label": dict(Counter(names)),
        "mixed_up": [{"actual": a, "predicted": p, "count": n} for (a, p), n in wrong.most_common(5)],
        "useful": bool(acc >= baseline + 0.1),
    }
    model.save(run)
    return model

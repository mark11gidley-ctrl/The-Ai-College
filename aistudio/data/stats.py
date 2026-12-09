"""Dataset statistics: token counts, length histograms, class balance, label distribution, samples."""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..text import tokens
from .schema import Record


def dataset_stats(recs: list[Record], bins: int = 10) -> dict:
    n = len(recs)
    if n == 0:
        return {"count": 0}
    labels = Counter(r.label for r in recs)
    total = sum(labels.values())
    probs = np.array([c / total for c in labels.values()])
    entropy = float(-(probs * np.log2(probs)).sum())
    token_counts = np.array([len(tokens(r.text, drop_stopwords=False)) for r in recs])
    char_lens = np.array([len(r.text) for r in recs])
    counts_hist, edges = np.histogram(char_lens, bins=bins)
    return {
        "count": n,
        "labels": dict(labels.most_common()),
        "class_balance": {
            "max_over_min": round(max(labels.values()) / min(labels.values()), 3),
            "entropy_bits": round(entropy, 3),
            "max_entropy_bits": round(float(np.log2(len(labels))) if len(labels) > 1 else 0.0, 3),
        },
        "tokens": {
            "mean": round(float(token_counts.mean()), 2),
            "p50": float(np.percentile(token_counts, 50)),
            "p95": float(np.percentile(token_counts, 95)),
            "max": int(token_counts.max()),
            "total": int(token_counts.sum()),
        },
        "char_length_histogram": {
            "counts": counts_hist.tolist(),
            "edges": [round(float(e), 1) for e in edges],
        },
    }


def sample(recs: list[Record], per_label: int = 3, seed: int = 0) -> dict[str, list[str]]:
    rng = np.random.RandomState(seed)
    by_label: dict[str, list[str]] = {}
    for r in recs:
        by_label.setdefault(r.label, []).append(r.text)
    out = {}
    for label in sorted(by_label):
        texts = by_label[label]
        k = min(per_label, len(texts))
        idx = rng.choice(len(texts), size=k, replace=False)
        out[label] = [texts[i] for i in sorted(idx)]
    return out

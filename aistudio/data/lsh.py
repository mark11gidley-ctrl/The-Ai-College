"""Near-duplicate detection with MinHash and banded LSH, streaming over an iterable of records.

Memory is bounded by what is kept: for each kept record we store only its signature and band keys,
never the whole corpus. Candidate pairs come from shared bands, so the work grows with the number of
similar pairs, not with n squared.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Iterator

import numpy as np

from ..text import stable_hash
from .schema import Record

PRIME = (1 << 61) - 1


def _shingles(text: str, k: int = 3) -> set[int]:
    words = text.lower().split()
    if len(words) < k:
        return {stable_hash(" ".join(words), None)} if words else set()
    return {stable_hash(" ".join(words[i:i + k]), None) for i in range(len(words) - k + 1)}


class MinHasher:
    def __init__(self, num_perm: int = 64, seed: int = 0):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, PRIME - 1, size=num_perm, dtype=np.int64).astype(object)
        self.b = rng.randint(0, PRIME - 1, size=num_perm, dtype=np.int64).astype(object)
        self.num_perm = num_perm

    def signature(self, text: str) -> tuple[int, ...]:
        sh = _shingles(text)
        if not sh:
            return tuple([PRIME] * self.num_perm)
        sig = []
        for a, b in zip(self.a, self.b):
            sig.append(min((int(a) * x + int(b)) % PRIME for x in sh))
        return tuple(sig)


def estimate_jaccard(s1: tuple[int, ...], s2: tuple[int, ...]) -> float:
    return sum(x == y for x, y in zip(s1, s2)) / len(s1)


def stream_dedupe(records: Iterable[Record], *, threshold: float = 0.85, num_perm: int = 64,
                  bands: int = 16, seed: int = 0) -> Iterator[tuple[Record, Record | None]]:
    """Yields (record, duplicate_of) for each input in order. duplicate_of is None for kept records."""
    if num_perm % bands:
        raise ValueError("num_perm must divide evenly into bands")
    rows = num_perm // bands
    hasher = MinHasher(num_perm, seed)
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    kept: list[tuple[Record, tuple[int, ...]]] = []
    for rec in records:
        sig = hasher.signature(rec.text)
        keys = [(b, sig[b * rows:(b + 1) * rows]) for b in range(bands)]
        match = None
        for key in keys:
            for idx in buckets.get(key, ()):
                krec, ksig = kept[idx]
                if estimate_jaccard(sig, ksig) >= threshold:
                    match = krec
                    break
            if match is not None:
                break
        if match is None:
            idx = len(kept)
            kept.append((rec, sig))
            for key in keys:
                buckets[key].append(idx)
        yield rec, match


def dedupe(records: Iterable[Record], **kw) -> tuple[list[Record], list[dict]]:
    kept, dropped = [], []
    for rec, dup in stream_dedupe(records, **kw):
        if dup is None:
            kept.append(rec)
        else:
            dropped.append({"id": rec.id, "duplicate_of": dup.id})
    return kept, dropped

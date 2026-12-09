"""Seeded, stratified train/validation/test splitting with leakage checks.

Splits are index-based and deterministic for a given seed. Leakage is checked
on normalised text and on record ids, so a test example can never appear in
training, even with different casing, accents or whitespace.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..text import normalize
from .schema import Record


class LeakageError(ValueError):
    pass


@dataclass
class Splits:
    train: list[Record]
    val: list[Record]
    test: list[Record]

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def stratified_split(
    recs: list[Record], val: float, test: float, seed: int, stratify: bool = True
) -> Splits:
    rng = np.random.RandomState(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    keys = [r.label if stratify else "_all" for r in recs]
    for i, k in enumerate(keys):
        groups[k].append(i)

    train_idx, val_idx, test_idx = [], [], []
    for label in sorted(groups):
        idx = np.array(groups[label])
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(round(n * test))
        n_val = int(round(n * val))
        # keep at least one training example per label
        if n - n_test - n_val < 1 and n >= 1:
            n_test = max(0, n - n_val - 1)
            if n - n_test - n_val < 1:
                n_val = max(0, n - n_test - 1)
        test_idx.extend(idx[:n_test].tolist())
        val_idx.extend(idx[n_test:n_test + n_val].tolist())
        train_idx.extend(idx[n_test + n_val:].tolist())

    splits = Splits(
        train=[recs[i] for i in sorted(train_idx)],
        val=[recs[i] for i in sorted(val_idx)],
        test=[recs[i] for i in sorted(test_idx)],
    )
    check_leakage(splits)
    return splits


def check_leakage(s: Splits) -> dict[str, int]:
    """Raise LeakageError if any test or validation text (or id) appears in training.

    Returns the number of overlaps checked, for the run report.
    """
    train_norm = {normalize(r.text) for r in s.train}
    train_ids = {r.id for r in s.train if r.id is not None}
    problems = []
    checked = 0
    for name, part in (("val", s.val), ("test", s.test)):
        for r in part:
            checked += 1
            if normalize(r.text) in train_norm:
                problems.append(f"{name} text also in train: {r.text[:60]!r}")
            if r.id is not None and r.id in train_ids:
                problems.append(f"{name} id also in train: {r.id!r}")
    val_norm = {normalize(r.text) for r in s.val}
    for r in s.test:
        if normalize(r.text) in val_norm:
            problems.append(f"test text also in val: {r.text[:60]!r}")
    if problems:
        raise LeakageError(f"{len(problems)} leakage problem(s):\n" + "\n".join(problems[:20]))
    return {"checked": checked}

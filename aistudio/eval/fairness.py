"""Fairness slices: per-group accuracy for a column you mark as sensitive, with a disparity ratio
(lowest group accuracy over highest). Groups below MIN_N are reported but not judged. The 0.8
threshold is the common four-fifths convention, used here as a flag for review, not a verdict."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

MIN_N = 30
FOUR_FIFTHS = 0.8


def group_report(records, y_true: list[str], y_pred: list[str], column: str, min_n: int = MIN_N) -> dict:
    if not (len(records) == len(y_true) == len(y_pred)):
        raise ValueError("records, truth and predictions must be the same length")
    buckets = defaultdict(lambda: [0, 0])  # group -> [correct, total]
    for r, t, p in zip(records, y_true, y_pred):
        g = str(r.meta.get(column, "unknown"))
        buckets[g][1] += 1
        buckets[g][0] += int(t == p)
    groups = {}
    judged = []
    for g, (c, n) in sorted(buckets.items()):
        acc = c / n
        small = n < min_n
        groups[g] = {"n": n, "accuracy": round(acc, 4), "too_small_to_judge": small}
        if not small:
            judged.append(acc)
    warnings = []
    if any(v["too_small_to_judge"] for v in groups.values()):
        small_names = [g for g, v in groups.items() if v["too_small_to_judge"]]
        warnings.append(f"groups too small to judge (n < {min_n}): {', '.join(small_names)}")
    disparity = None
    if len(judged) >= 2 and max(judged) > 0:
        disparity = round(min(judged) / max(judged), 4)
        if disparity < FOUR_FIFTHS:
            warnings.append(f"disparity ratio {disparity} is below {FOUR_FIFTHS}; review before use")
    elif len(judged) < 2:
        warnings.append("fewer than two groups are large enough to compare")
    return {"column": column, "groups": groups, "disparity_ratio": disparity, "warnings": warnings,
            "min_n": min_n}

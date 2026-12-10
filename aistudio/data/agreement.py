"""Inter-annotator agreement, adjudication and a Label Studio export.

Cohen's kappa compares two annotators on the same items. Krippendorff's alpha (nominal) handles any
number of annotators and missing labels. Adjudication takes the majority label and flags ties.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b):
        raise ValueError("both annotators must label the same items")
    if not a:
        raise ValueError("no items")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def krippendorff_alpha(units: dict[str, list[str | None]]) -> float:
    """Nominal Krippendorff's alpha. `units` maps item id -> one label per annotator (None if missing)."""
    coincidence: dict[tuple[str, str], float] = defaultdict(float)
    for values in units.values():
        present = [v for v in values if v is not None]
        m = len(present)
        if m < 2:
            continue
        for i, c in enumerate(present):
            for j, k in enumerate(present):
                if i != j:
                    coincidence[(c, k)] += 1.0 / (m - 1)
    totals: Counter = Counter()
    for (c, _k), w in coincidence.items():
        totals[c] += w
    n = sum(totals.values())
    if n <= 1:
        raise ValueError("need at least two labels on some item")
    observed = sum(w for (c, k), w in coincidence.items() if c != k)
    expected = sum(totals[c] * totals[k] for c in totals for k in totals if c != k)
    if expected == 0:
        return 1.0
    return 1.0 - (n - 1) * observed / expected


def read_annotations(path: str | Path) -> dict[str, dict[str, str]]:
    """CSV with item_id, annotator, label. Returns {item_id: {annotator: label}}. Duplicates are refused."""
    import csv
    out: dict[str, dict[str, str]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for need in ("item_id", "annotator", "label"):
            if need not in (reader.fieldnames or []):
                raise ValueError(f"{path}: header has no '{need}' column")
        for n, row in enumerate(reader, start=2):
            item, who, label = row["item_id"], row["annotator"], row["label"]
            if who in out[item]:
                raise ValueError(f"{path}:{n}: annotator '{who}' labelled item '{item}' twice")
            out[item][who] = label
    return dict(out)


def adjudicate(annotations: dict[str, dict[str, str]]) -> dict[str, dict]:
    """Majority label per item. A tie is flagged `needs_adjudication` and gets no label."""
    result = {}
    for item, votes in annotations.items():
        counts = Counter(votes.values()).most_common()
        top = counts[0][1]
        winners = sorted(k for k, v in counts if v == top)
        if len(winners) == 1:
            result[item] = {"label": winners[0], "status": "majority", "votes": dict(votes)}
        else:
            result[item] = {"label": None, "status": "needs_adjudication", "votes": dict(votes)}
    return result


def to_label_studio(records, out: str | Path) -> int:
    """Write records as Label Studio tasks with one pre-filled choice annotation each."""
    tasks = []
    for r in records:
        tasks.append({"data": {"text": r.text, "id": r.id},
                      "annotations": [{"result": [{"from_name": "label", "to_name": "text", "type": "choices",
                                                   "value": {"choices": [r.label]}}]}]})
    Path(out).write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(tasks)

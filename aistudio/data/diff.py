"""Record-level diff between two dataset versions, matched by content hash rather than by row order.

A record is `unchanged` when its exact (text, label) content appears in both versions, `added` or
`removed` when its content appears in only one, and `relabelled` when the same text appears in both
with a different label. Pairing is by text, so a changed label is reported once, not twice.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from .schema import Record


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def diff_records(a: list[Record], b: list[Record]) -> dict:
    ca = Counter((_key(r.text), r.label) for r in a)
    cb = Counter((_key(r.text), r.label) for r in b)
    unchanged = sum((ca & cb).values())
    only_a = ca - cb
    only_b = cb - ca
    a_by_text = defaultdict(list)
    for (t, lab), n in only_a.items():
        a_by_text[t].extend([lab] * n)
    relabelled = 0
    for (t, lab), n in list(only_b.items()):
        for old in list(a_by_text.get(t, [])):
            if n <= 0:
                break
            a_by_text[t].remove(old)
            relabelled += 1
            n -= 1
        only_b[(t, lab)] = n
    removed = sum(len(v) for v in a_by_text.values())
    added = sum(max(v, 0) for v in only_b.values())
    return {"unchanged": unchanged, "added": added, "removed": removed, "relabelled": relabelled}

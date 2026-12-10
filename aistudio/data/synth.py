"""Synthetic data hooks. A generator turns a template and slot values into records. Every generated
record carries provenance metadata and is marked excluded from holdout. Holdout checks refuse
synthetic records, so a test score can never be inflated by generated text."""
from __future__ import annotations

import itertools
import random
import re
from typing import Callable

from .schema import Record

SLOT = re.compile(r"\{\{(\w+)\}\}")
GENERATORS: dict[str, Callable[..., list[Record]]] = {}


def register(name: str, fn: Callable[..., list[Record]]) -> None:
    GENERATORS[name] = fn


def fill_template(template: str, slots: dict[str, list[str]]) -> list[str]:
    names = sorted(set(SLOT.findall(template)))
    missing = [n for n in names if not slots.get(n)]
    if missing:
        raise ValueError(f"no values for slots: {', '.join(missing)}")
    combos = itertools.product(*(slots[n] for n in names))
    return [SLOT.sub(lambda m, d=dict(zip(names, c)): d[m.group(1)], template) for c in combos]


def template_generator(*, label: str, templates: list[str], slots: dict[str, list[str]], n: int,
                       seed: int = 0, generator: str = "template") -> list[Record]:
    pool = []
    for t in templates:
        pool.extend(fill_template(t, slots))
    rng = random.Random(seed)
    rng.shuffle(pool)
    out = []
    for i, text in enumerate(pool[:n]):
        out.append(Record(text=text, label=label, id=f"syn-{generator}-{seed}-{i}",
                          meta={"provenance": "synthetic", "generator": generator, "seed": seed,
                                "excluded_from_holdout": True}))
    return out


register("template", template_generator)


def is_synthetic(rec: Record) -> bool:
    return rec.meta.get("provenance") == "synthetic"


def check_holdout(holdout: list[Record]) -> None:
    bad = [r.id for r in holdout if is_synthetic(r) or r.meta.get("excluded_from_holdout")]
    if bad:
        raise ValueError(f"{len(bad)} synthetic record(s) found in holdout (first: {bad[0]}); remove them")

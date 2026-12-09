"""Augmentation with a plugin interface and provenance on every generated record.

A generator is ``fn(text: str, rng: np.random.RandomState) -> list[str]``. Built-in
generators implement EDA operations (Wei & Zou, 2019). Third-party generators
(paraphrasers, back-translation, LLM synthesis) register through a
``module:function`` path. Every generated record carries provenance in its meta:
generator name, generator version, and the hash of the source text.
"""
from __future__ import annotations

import hashlib
import importlib
from typing import Callable

import numpy as np

from ..text import tokens
from .schema import Record

Generator = Callable[[str, np.random.RandomState], list[str]]
GENERATOR_VERSION = "1"

SYNONYMS = {
    "good": ["great", "fine", "nice"], "great": ["good", "excellent"], "help": ["assist", "aid"],
    "price": ["cost", "rate"], "cost": ["price", "fee"], "ship": ["send", "deliver"],
    "shipping": ["delivery", "postage"], "refund": ["money back", "reimbursement"],
    "buy": ["purchase", "order"], "problem": ["issue", "trouble"], "issue": ["problem"],
    "fast": ["quick", "rapid"], "quick": ["fast"], "thanks": ["thank you", "cheers"],
    "wrong": ["incorrect", "faulty"], "damaged": ["broken", "faulty"],
}


def _words(text: str) -> list[str]:
    return text.lower().replace("?", " ").replace("!", " ").replace(".", " ").split()


def eda_swap(text: str, rng: np.random.RandomState) -> list[str]:
    w = _words(text)
    if len(w) < 2:
        return []
    n = max(1, int(0.1 * len(w)))
    for _ in range(n):
        a, b = rng.randint(len(w)), rng.randint(len(w))
        w[a], w[b] = w[b], w[a]
    out = " ".join(w)
    return [out] if out != text.lower().strip() else []


def eda_delete(text: str, rng: np.random.RandomState) -> list[str]:
    w = _words(text)
    if len(w) < 4:
        return []
    keep = [x for x in w if rng.random_sample() > 0.1]
    out = " ".join(keep) if keep else " ".join(w)
    return [out] if out != text.lower().strip() else []


def eda_synonym(text: str, rng: np.random.RandomState) -> list[str]:
    w = _words(text)
    idx = [i for i, x in enumerate(w) if x in SYNONYMS]
    if not idx:
        return []
    i = idx[rng.randint(len(idx))]
    w[i] = SYNONYMS[w[i]][rng.randint(len(SYNONYMS[w[i]]))]
    return [" ".join(w)]


BUILTIN: dict[str, Generator] = {"eda_swap": eda_swap, "eda_delete": eda_delete, "eda_synonym": eda_synonym}
_registry: dict[str, Generator] = dict(BUILTIN)


def register(name: str, fn: Generator) -> None:
    if name in _registry and _registry[name] is not fn:
        raise ValueError(f"generator {name!r} is already registered")
    _registry[name] = fn


def resolve(name: str) -> Generator:
    if name in _registry:
        return _registry[name]
    if ":" in name:
        mod, attr = name.split(":", 1)
        fn = getattr(importlib.import_module(mod), attr)
        register(name, fn)
        return fn
    raise KeyError(f"unknown generator {name!r}; builtins are {sorted(BUILTIN)}")


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def augment(
    recs: list[Record], generators: list[str], per_record: int = 2, seed: int = 0, max_new: int | None = None
) -> list[Record]:
    """Return only the generated records; callers decide whether to merge them with the originals."""
    rng = np.random.RandomState(seed)
    seen = {(r.label, r.text.strip().lower()) for r in recs}
    out: list[Record] = []
    for name in generators:
        gen = resolve(name)
        for r in recs:
            produced = 0
            for text in gen(r.text, rng):
                key = (r.label, text.strip().lower())
                if not text.strip() or key in seen:
                    continue
                seen.add(key)
                meta = {
                    "generated_by": name,
                    "generator_version": GENERATOR_VERSION,
                    "source_hash": source_hash(r.text),
                }
                out.append(Record(text=text, label=r.label, meta=meta))
                produced += 1
                if produced >= per_record:
                    break
                if max_new is not None and len(out) >= max_new:
                    return out
    return out

"""Shared text utilities: tokenisation, n-grams, stable hashing.

Python's built-in hash() is salted per process, so anything persisted or
compared across runs uses blake2b instead.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9']+")
STOPWORDS = frozenset(
    "a an and the is are was were be to of in on for with at by from it this that as or but if so do does "
    "i you he she we they me my your our their not no can will just about what how when where who which "
    "there here".split()
)


def normalize(text: str) -> str:
    """Lower-case, strip accents and collapse whitespace. Used for leakage and duplicate checks."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(t.lower().split())


def tokens(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return toks


def ngrams(text: str, n_max: int = 2) -> list[str]:
    toks = tokens(text)
    out = list(toks)
    if n_max >= 2:
        out.extend(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
    if n_max >= 3:
        out.extend(f"{a}_{b}_{c}" for a, b, c in zip(toks, toks[1:], toks[2:]))
    return out


def stable_hash(s: str, buckets: int | None = None) -> int:
    digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % buckets if buckets else value


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

"""Cleaning pipeline: every step reports what it removed or changed.

Steps (each can be switched off in CleanConfig):
  empty            drop records whose text is blank after trimming
  length           drop records outside a token-count range
  language         drop records whose detected language is not allowed
  exact_dedupe    drop records with the same normalised text and label
  near_dedupe      MinHash + LSH near-duplicate clustering; keep one per cluster
  pii              redact emails, phone numbers, API keys and street addresses
  toxicity         drop (or flag) records containing words from a user-supplied list
  conflicts        report, do not drop, the same text appearing under two labels

Language and PII detection are heuristics. They are documented as such in
docs/data-prep-guide.md and should be reviewed on a sample before trusting them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..text import normalize, tokens
from .schema import Record

# ----- configuration ----------------------------------------------------
@dataclass
class CleanConfig:
    min_tokens: int = 1
    max_chars: int = 5000
    allowed_languages: tuple[str, ...] = ("en",)
    keep_unknown_language: bool = True  # texts with no stopword evidence are not dropped by default
    near_dedupe_threshold: float = 0.8
    minhash_perms: int = 128
    minhash_seed: int = 0
    redact_pii: bool = True
    toxicity_wordlist: str | None = None
    toxicity_action: str = "drop"  # drop | flag
    steps: tuple[str, ...] = (
        "empty", "length", "language", "exact_dedupe", "near_dedupe", "pii", "toxicity", "conflicts",
    )


@dataclass
class StepResult:
    name: str
    before: int
    after: int
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def removed(self) -> int:
        return self.before - self.after


@dataclass
class CleanReport:
    steps: list[StepResult] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_removed(self) -> int:
        return sum(s.removed for s in self.steps)

    def summary(self) -> str:
        rows = [f"{s.name:<14} {s.before:>6} -> {s.after:<6} (-{s.removed})" for s in self.steps]
        if self.conflicts:
            rows.append(f"conflicts: {len(self.conflicts)} text(s) appear under more than one label")
        rows.extend(f"WARNING: {w}" for w in self.warnings)
        return "\n".join(rows)


# ----- steps ------------------------------------------------------------
def drop_empty(recs: list[Record]) -> list[Record]:
    return [r for r in recs if r.text.strip()]


def length_filter(recs: list[Record], min_tokens: int, max_chars: int) -> list[Record]:
    return [r for r in recs if len(r.text) <= max_chars and len(tokens(r.text, drop_stopwords=False)) >= min_tokens]


_STOPSETS = {
    "en": set("the and is are of to in that it for with on this be as you have not".split()),
    "es": set("el la de que y en los las por con para una es del se no un su al lo".split()),
    "fr": set("le la de et les des est que un une pour dans pas ce qui sur au".split()),
    "de": set("der die und das ist nicht ein eine zu mit den von sich auf für dem".split()),
}


def detect_language(text: str) -> str:
    """Heuristic: script share first, then stopword overlap.

    Returns 'other' for non-Latin scripts and 'unknown' when there is no stopword evidence
    either way (common for short, stopword-free text). 'unknown' is not a language verdict.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "other"
    non_latin = sum(1 for c in letters if ord(c) > 0x024F)
    if non_latin / len(letters) > 0.3:
        return "other"
    words = set(re.findall(r"[a-zà-ÿ]+", text.lower()))
    scores = {lang: len(words & sw) for lang, sw in _STOPSETS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unknown"


def language_filter(recs: list[Record], allowed: tuple[str, ...],
                    keep_unknown: bool = True) -> list[Record]:
    """Keep records in `allowed`. Undetectable texts are kept unless keep_unknown is False."""
    out = []
    for r in recs:
        lang = detect_language(r.text)
        if lang in allowed or (keep_unknown and lang == "unknown"):
            out.append(r)
    return out


def exact_dedupe(recs: list[Record]) -> list[Record]:
    seen: set[tuple[str, str]] = set()
    out = []
    for r in recs:
        key = (normalize(r.text), r.label)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _shingles(text: str) -> set[int]:
    toks = tokens(text, drop_stopwords=False)
    grams = [" ".join(toks[i:i + 2]) for i in range(max(1, len(toks) - 1))] or [""]
    import hashlib

    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little") for g in grams}


def _minhash(shingles: set[int], a: np.ndarray, b: np.ndarray, prime: int) -> np.ndarray:
    arr = np.fromiter(shingles, dtype=np.uint64)
    # (a*x + b) mod prime for every permutation, then min over shingles
    vals = (np.outer(a, arr) + b[:, None]) % np.uint64(prime)
    return vals.min(axis=1)


def near_dedupe(recs: list[Record], threshold: float, num_perm: int, seed: int) -> tuple[list[Record], int]:
    """Keep one representative per near-duplicate cluster. Returns (kept, clusters_merged)."""
    if len(recs) < 2:
        return list(recs), 0
    prime = (1 << 31) - 1
    rng = np.random.RandomState(seed)
    a = rng.randint(1, prime, size=num_perm).astype(np.uint64)
    b = rng.randint(0, prime, size=num_perm).astype(np.uint64)
    shingle_sets = [_shingles(r.text) for r in recs]
    sigs = [_minhash(s, a, b, prime) for s in shingle_sets]

    bands = 32 if num_perm % 32 == 0 else 1
    rows = num_perm // bands
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i, sig in enumerate(sigs):
        for band in range(bands):
            chunk = sig[band * rows:(band + 1) * rows].tobytes()
            buckets.setdefault((band, chunk), []).append(i)

    parent = list(range(len(recs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    candidates = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                candidates.add((members[i], members[j]))
    for i, j in sorted(candidates):
        inter = len(shingle_sets[i] & shingle_sets[j])
        union = len(shingle_sets[i] | shingle_sets[j]) or 1
        if inter / union >= threshold:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    kept, seen_roots = [], set()
    for idx, r in enumerate(recs):
        root = find(idx)
        if root not in seen_roots:
            seen_roots.add(root)
            kept.append(r)
    merged = len(recs) - len(kept)
    return kept, merged


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_repl(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group(0)


# Order matters: SSN and card patterns run before phone, which would otherwise match parts of them.
_PII = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|xox[baprs]-[A-Za-z0-9-]{10,})\b"), "[API_KEY]"),
    ("ssn", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), "[SSN]"),
    ("card", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _card_repl),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)"), "[PHONE]"),
    ("address", re.compile(
        r"\b\d{1,6}\s+(?:[A-Z][a-zA-Z]+\s){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive|Way|Court|Ct)\b\.?"
    ), "[ADDRESS]"),
]


def redact(recs: list[Record]) -> tuple[list[Record], dict[str, int]]:
    """Replace PII with placeholders. Counts only changed matches, so a rejected card number is not counted."""
    counts = {name: 0 for name, _, _ in _PII}

    def make_sub(name, repl):
        def sub(m: re.Match) -> str:
            out = repl(m) if callable(repl) else repl
            if out != m.group(0):
                counts[name] += 1
            return out
        return sub

    subs = [(pat, make_sub(name, repl)) for name, pat, repl in _PII]
    out = []
    for r in recs:
        text = r.text
        for pat, fn in subs:
            text = pat.sub(fn, text)
        out.append(replace(r, text=text) if text != r.text else r)
    return out, counts


def toxicity_filter(recs: list[Record], wordlist: set[str], action: str) -> list[Record]:
    if not wordlist:
        return recs
    out = []
    for r in recs:
        hit = any(t in wordlist for t in re.findall(r"[a-z']+", r.text.lower()))
        if hit and action == "drop":
            continue
        if hit:
            meta = dict(r.meta)
            meta["toxicity_flag"] = True
            r = replace(r, meta=meta)
        out.append(r)
    return out


def find_conflicts(recs: list[Record]) -> list[dict[str, Any]]:
    by_text: dict[str, set[str]] = {}
    for r in recs:
        by_text.setdefault(normalize(r.text), set()).add(r.label)
    return [
        {"text": t, "labels": sorted(labels)} for t, labels in sorted(by_text.items()) if len(labels) > 1
    ]


# ----- pipeline ---------------------------------------------------------
def load_wordlist(path: str | None) -> set[str]:
    if not path:
        return set()
    words = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip().lower()
        if w and not w.startswith("#"):
            words.add(w)
    return words


def clean(recs: list[Record], cfg: CleanConfig | None = None) -> tuple[list[Record], CleanReport]:
    cfg = cfg or CleanConfig()
    report = CleanReport()
    cur = list(recs)

    def run(name: str, fn, details_fn=None):
        nonlocal cur
        before = len(cur)
        cur_new = fn(cur)
        details = details_fn() if details_fn else {}
        report.steps.append(StepResult(name, before, len(cur_new), details))
        cur = cur_new

    labels_before = {r.label for r in cur}
    for step in cfg.steps:
        if step == "empty":
            run("empty", drop_empty)
        elif step == "length":
            run("length", lambda rs: length_filter(rs, cfg.min_tokens, cfg.max_chars))
        elif step == "language":
            run("language", lambda rs: language_filter(rs, cfg.allowed_languages,
                                                       cfg.keep_unknown_language))
        elif step == "exact_dedupe":
            run("exact_dedupe", exact_dedupe)
        elif step == "near_dedupe":
            merged = {"clusters_merged": 0}

            def nd(rs):
                kept, m = near_dedupe(rs, cfg.near_dedupe_threshold, cfg.minhash_perms, cfg.minhash_seed)
                merged["clusters_merged"] = m
                return kept

            run("near_dedupe", nd, lambda: dict(merged))
        elif step == "pii":
            if cfg.redact_pii:
                counts: dict[str, int] = {}

                def pii(rs):
                    out, c = redact(rs)
                    counts.update(c)
                    return out

                run("pii", pii, lambda: dict(counts))
        elif step == "toxicity":
            words = load_wordlist(cfg.toxicity_wordlist)
            run("toxicity", lambda rs: toxicity_filter(rs, words, cfg.toxicity_action))
        elif step == "conflicts":
            report.conflicts = find_conflicts(cur)
        else:
            raise ValueError(f"unknown cleaning step {step!r}")
    lost = sorted(labels_before - {r.label for r in cur})
    for label in lost:
        report.warnings.append(f"label {label!r} has no records left after cleaning; check the steps")
    return cur, report

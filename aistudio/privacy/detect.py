"""Pluggable name and face detection. The interface is here, with a test double. A real detector
(for names: a named-entity model; for faces: an image model) needs an optional extra and is not
installed in this environment, so asking for it raises a clear error instead of returning nothing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class DetectorUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str  # "name" or "face"


class Detector(Protocol):
    name: str

    def detect_text(self, text: str) -> list[Span]: ...


class TestDouble:
    """Returns the spans it was given, for tests and for dry-runs of redaction."""
    name = "test-double"

    def __init__(self, spans: list[Span] | None = None):
        self.spans = list(spans or [])

    def detect_text(self, text: str) -> list[Span]:
        return [s for s in self.spans if 0 <= s.start < s.end <= len(text)]


REGISTRY: dict[str, type] = {"test-double": TestDouble}


def get(name: str):
    if name in REGISTRY:
        return REGISTRY[name]()
    if name in ("ner-model", "face-model"):
        raise DetectorUnavailable(f"detector '{name}' needs its optional extra; it is not installed here")
    raise ValueError(f"unknown detector {name!r}")


def redact(text: str, spans: list[Span], token: str = "[redacted]") -> str:
    out = text
    for s in sorted(spans, key=lambda s: s.start, reverse=True):
        out = out[:s.start] + token + out[s.end:]
    return out

"""Record schema and validation.

A record is a mapping with a non-empty string ``text`` and a string ``label``.
Optional fields: ``id`` (string), ``meta`` (mapping, provenance lives here).
Validation collects every problem with its line number instead of stopping at
the first one, so a user can fix a whole file in one pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MAX_TEXT_CHARS = 20_000
MAX_ERRORS_SHOWN = 50


class DataValidationError(ValueError):
    def __init__(self, errors: list["RecordError"]):
        self.errors = errors
        shown = "\n".join(str(e) for e in errors[:MAX_ERRORS_SHOWN])
        more = "" if len(errors) <= MAX_ERRORS_SHOWN else f"\n... and {len(errors) - MAX_ERRORS_SHOWN} more"
        super().__init__(f"{len(errors)} invalid record(s):\n{shown}{more}")


@dataclass(frozen=True)
class RecordError:
    line: int
    field: str
    problem: str

    def __str__(self) -> str:
        return f"line {self.line}: field '{self.field}' {self.problem}"


@dataclass
class Record:
    text: str
    label: str
    id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"text": self.text, "label": self.label}
        if self.id is not None:
            d["id"] = self.id
        if self.meta:
            d["meta"] = self.meta
        return d


def validate_one(raw: Any, line: int) -> tuple[Record | None, list[RecordError]]:
    errs: list[RecordError] = []
    if hasattr(raw, "problem") and not isinstance(raw, (dict, list, str)):
        return None, [RecordError(line, "<json>", raw.problem)]
    if not isinstance(raw, dict):
        return None, [RecordError(line, "<record>", f"must be an object, got {type(raw).__name__}")]
    text, label = raw.get("text"), raw.get("label")
    if not isinstance(text, str):
        errs.append(RecordError(line, "text", "is missing or not a string"))
    elif not text.strip():
        errs.append(RecordError(line, "text", "is empty"))
    elif len(text) > MAX_TEXT_CHARS:
        errs.append(RecordError(line, "text", f"exceeds {MAX_TEXT_CHARS} characters ({len(text)})"))
    if not isinstance(label, str) or not label.strip():
        errs.append(RecordError(line, "label", "is missing or empty"))
    rid = raw.get("id")
    if rid is not None and not isinstance(rid, str):
        errs.append(RecordError(line, "id", "must be a string when present"))
    meta = raw.get("meta", {})
    if meta is not None and not isinstance(meta, dict):
        errs.append(RecordError(line, "meta", "must be an object when present"))
    if errs:
        return None, errs
    return Record(text=text, label=label.strip(), id=rid, meta=dict(meta or {})), []


def validate_records(raws: list[tuple[int, Any]]) -> tuple[list[Record], list[RecordError]]:
    """raws is a list of (line_number, parsed_object). Returns (valid_records, errors)."""
    good: list[Record] = []
    bad: list[RecordError] = []
    for line, raw in raws:
        rec, errs = validate_one(raw, line)
        if rec is not None:
            good.append(rec)
        bad.extend(errs)
    return good, bad


def ensure_valid(raws: list[tuple[int, Any]]) -> list[Record]:
    good, bad = validate_records(raws)
    if bad:
        raise DataValidationError(bad)
    return good

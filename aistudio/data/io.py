"""Import and export for JSONL, CSV, HF-style JSON and (optionally) Parquet.

Every reader returns a list of (line_number, raw_object) pairs for the schema
validator. Errors always name the file and the line, never a bare exception.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterable

from .schema import Record, RecordError, DataValidationError, ensure_valid


class FormatError(ValueError):
    pass


class BadLine:
    """Marker for a line that failed to parse; the validator turns it into a RecordError."""

    def __init__(self, problem: str):
        self.problem = problem


def _open(path: Path) -> io.TextIOWrapper:
    return path.open("r", encoding="utf-8", newline="")


def read_jsonl(path: str | Path) -> list[tuple[int, Any]]:
    """Malformed lines are passed on as BadLine markers so the validator reports them with everything else."""
    path = Path(path)
    out: list[tuple[int, Any]] = []
    with _open(path) as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                out.append((n, json.loads(line)))
            except json.JSONDecodeError as exc:
                out.append((n, BadLine(f"is not valid JSON ({exc.msg} at column {exc.colno})")))
    return out


def read_csv(path: str | Path) -> list[tuple[int, Any]]:
    path = Path(path)
    with _open(path) as fh:
        reader = csv.reader(fh)
        try:
            header = [h.strip().lower() for h in next(reader)]
        except StopIteration:
            raise FormatError(f"{path}: file is empty; a CSV needs a header row with 'text,label'")
        if "text" not in header or "label" not in header:
            raise FormatError(f"{path}: header must contain 'text' and 'label', found {header}")
        ti, li = header.index("text"), header.index("label")
        out: list[tuple[int, Any]] = []
        bad: list[RecordError] = []
        for row in reader:
            n = reader.line_num
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) <= max(ti, li):
                bad.append(RecordError(n, "<row>", f"has {len(row)} column(s); expected at least {max(ti, li) + 1}"))
                continue
            out.append((n, {"text": row[ti], "label": row[li]}))
    if bad:
        raise DataValidationError(bad)
    return out


def read_hf_json(path: str | Path) -> list[tuple[int, Any]]:
    """Accepts a JSON array of rows, or a Hugging Face datasets export: {"rows": [{"row": {...}}]}."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FormatError(f"{path}: not valid JSON ({exc.msg} at line {exc.lineno})") from exc
    if isinstance(doc, dict) and "rows" in doc:
        rows = [r.get("row", r) if isinstance(r, dict) else r for r in doc["rows"]]
    elif isinstance(doc, list):
        rows = doc
    else:
        raise FormatError(f"{path}: expected a JSON array or an object with a 'rows' list")
    return [(i, r) for i, r in enumerate(rows, start=1)]


def read_parquet(path: str | Path) -> list[tuple[int, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise FormatError("Parquet support needs pyarrow: pip install 'aistudio[parquet]'") from exc
    table = pq.read_table(str(path))
    rows = table.to_pylist()
    return [(i, r) for i, r in enumerate(rows, start=1)]


READERS = {".jsonl": read_jsonl, ".ndjson": read_jsonl, ".csv": read_csv, ".json": read_hf_json, ".parquet": read_parquet}


def read_records(path: str | Path) -> list[Record]:
    """Read, validate and return records. Raises DataValidationError with every bad line."""
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise FormatError(f"{path}: unsupported extension; use one of {sorted(READERS)}")
    return ensure_valid(reader(path))


def write_jsonl(records: Iterable[Record], path: str | Path) -> int:
    n = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def write_csv(records: Iterable[Record], path: str | Path) -> int:
    n = 0
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        for r in records:
            w.writerow([r.text, r.label])
            n += 1
    return n


def write_parquet(records: Iterable[Record], path: str | Path) -> int:
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise FormatError("Parquet support needs pyarrow: pip install 'aistudio[parquet]'") from exc
    rows = [r.to_dict() for r in records]
    pq.write_table(pa.Table.from_pylist(rows), str(path))
    return len(rows)


WRITERS = {".jsonl": write_jsonl, ".csv": write_csv, ".parquet": write_parquet}


def write_records(records: Iterable[Record], path: str | Path) -> int:
    path = Path(path)
    writer = WRITERS.get(path.suffix.lower())
    if writer is None:
        raise FormatError(f"{path}: cannot write this extension; use one of {sorted(WRITERS)}")
    return writer(list(records), path)

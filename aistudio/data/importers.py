"""Importers with precise errors: every problem names the file, line and field.

Supported: CSV (existing), TSV, Excel (.xlsx, needs the `excel` extra for openpyxl), and an image
manifest (a CSV with `file` and `label` columns, optional `caption`). Image pixels are not read here;
records carry the file path in meta so a model or the existing image tools can use them later.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .schema import Record


class ImportIssue(ValueError):
    def __init__(self, file: str, line: int, field: str, message: str):
        self.file, self.line, self.field, self.message = file, line, field, message
        super().__init__(f"{file}:{line}: field '{field}': {message}")


class MissingExtra(RuntimeError):
    pass


def _rows_to_records(rows, file: str, text_col: str, label_col: str, id_col: str | None) -> list[Record]:
    out, issues = [], []
    for n, row in enumerate(rows, start=2):   # line 1 is the header
        text = (row.get(text_col) or "").strip()
        label = (row.get(label_col) or "").strip()
        if not text:
            issues.append(ImportIssue(file, n, text_col, "text is empty"))
        if not label:
            issues.append(ImportIssue(file, n, label_col, "label is empty"))
        if text and label:
            rid = str(row[id_col]).strip() if id_col and row.get(id_col) not in (None, "") else str(n - 1)
            out.append(Record(text=text, label=label, id=rid))
    if issues:
        raise issues[0] if len(issues) == 1 else ImportIssue(
            file, issues[0].line, issues[0].field, f"{len(issues)} problems; first: {issues[0].message}")
    return out


def read_delimited(path: str | Path, *, delimiter: str, text_col: str = "text", label_col: str = "label",
                   id_col: str | None = None) -> list[Record]:
    p = Path(path)
    with p.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        missing = [c for c in (text_col, label_col) if c not in (reader.fieldnames or [])]
        if missing:
            raise ImportIssue(str(p), 1, missing[0], f"header has no '{missing[0]}' column")
        return _rows_to_records(reader, str(p), text_col, label_col, id_col)


def read_tsv(path: str | Path, **kw) -> list[Record]:
    return read_delimited(path, delimiter="\t", **kw)


def read_excel(path: str | Path, *, sheet: str | None = None, text_col: str = "text",
               label_col: str = "label", id_col: str | None = None) -> list[Record]:
    try:
        import openpyxl
    except ImportError as exc:
        raise MissingExtra("Excel import needs the 'excel' extra: pip install 'aistudio[excel]'") from exc
    p = Path(path)
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    it = ws.iter_rows(values_only=True)
    header = next(it, None)
    if not header:
        raise ImportIssue(str(p), 1, text_col, "sheet is empty")
    names = [str(h).strip() if h is not None else "" for h in header]
    for need in (text_col, label_col):
        if need not in names:
            raise ImportIssue(str(p), 1, need, f"header has no '{need}' column")
    rows = [{names[i]: ("" if v is None else str(v)) for i, v in enumerate(vals)} for vals in it]
    return _rows_to_records(rows, str(p), text_col, label_col, id_col)


def read_image_manifest(path: str | Path, *, root: str | Path | None = None) -> list[Record]:
    """A CSV with `file` and `label` columns. Optional `caption` becomes the text (else the file name)."""
    p = Path(path)
    base = Path(root) if root else p.parent
    with p.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for need in ("file", "label"):
            if need not in (reader.fieldnames or []):
                raise ImportIssue(str(p), 1, need, f"manifest has no '{need}' column")
        out, issues = [], []
        for n, row in enumerate(reader, start=2):
            f = (row.get("file") or "").strip()
            label = (row.get("label") or "").strip()
            if not f:
                issues.append(ImportIssue(str(p), n, "file", "file is empty"))
                continue
            if not (base / f).exists():
                issues.append(ImportIssue(str(p), n, "file", f"'{f}' does not exist under {base}"))
            if not label:
                issues.append(ImportIssue(str(p), n, "label", "label is empty"))
            caption = (row.get("caption") or "").strip() or Path(f).stem.replace("_", " ")
            out.append(Record(text=caption, label=label, id=f, meta={"file": f, "modality": "image"}))
    if issues:
        raise issues[0]
    return out

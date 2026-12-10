"""Data-subject export: every record whose subject id matches, from the given JSONL files, written
to one JSON file. Matching is on meta.subject_id or on the record's own id. Nothing is deleted here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aistudio.data.io import read_records


def export_subject(files: list[str | Path], subject_id: str, out: str | Path) -> dict:
    matches = []
    for f in files:
        for r in read_records(f):
            if str(r.meta.get("subject_id", "")) == subject_id or (r.id is not None and str(r.id) == subject_id):
                matches.append({"source": str(f), **r.to_dict()})
    payload = {"subject_digest": hashlib.sha256(subject_id.encode()).hexdigest(), "records": matches}
    Path(out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"records": len(matches), "out": str(out)}

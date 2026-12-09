"""Content-addressed dataset snapshots with lineage.

A snapshot is identified by the SHA-256 of its canonical content: the sorted
JSON lines of every record. Two snapshots with the same content share a hash
regardless of row order, and any training run pins the hash it used.

Layout:
    <root>/<name>/<hash>/records.jsonl
    <root>/<name>/<hash>/meta.json      (source, transforms, author, parent, counts)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable

from .io import write_jsonl
from .schema import Record


class DatasetNotFound(KeyError):
    pass


class IntegrityError(RuntimeError):
    pass


def canonical_lines(records: Iterable[Record]) -> list[str]:
    return sorted(json.dumps(r.to_dict(), ensure_ascii=False, sort_keys=True) for r in records)


def content_hash(records: Iterable[Record]) -> str:
    h = hashlib.sha256()
    for line in canonical_lines(records):
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class DatasetStore:
    def __init__(self, root: str | Path, audit: Callable[[str, dict], None] | None = None):
        self.root = Path(root)
        self._audit = audit

    def _dir(self, name: str, digest: str) -> Path:
        return self.root / name / digest

    def save(
        self,
        name: str,
        records: list[Record],
        *,
        source: str,
        transforms: list[str] | None = None,
        author: str = "unknown",
        parent: str | None = None,
    ) -> str:
        """Store a snapshot. Saving identical content again is a no-op that returns the same hash."""
        digest = content_hash(records)
        d = self._dir(name, digest)
        if (d / "meta.json").exists():
            return digest
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "records.jsonl.tmp"
        write_jsonl(records, tmp)
        tmp.replace(d / "records.jsonl")
        labels: dict[str, int] = {}
        for r in records:
            labels[r.label] = labels.get(r.label, 0) + 1
        meta = {
            "name": name,
            "hash": digest,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "author": author,
            "source": source,
            "transforms": list(transforms or []),
            "parent": parent,
            "count": len(records),
            "labels": labels,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        if self._audit:
            self._audit("dataset.save", {"name": name, "hash": digest, "author": author, "parent": parent})
        return digest

    def load(self, name: str, digest: str, verify: bool = True) -> tuple[list[Record], dict]:
        from .io import read_jsonl  # local import avoids a cycle at package import time
        from .schema import ensure_valid

        d = self._dir(name, digest)
        if not (d / "meta.json").exists():
            raise DatasetNotFound(f"no snapshot {digest[:12]} for dataset '{name}'")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        records = ensure_valid(read_jsonl(d / "records.jsonl"))
        if verify and content_hash(records) != digest:
            raise IntegrityError(f"snapshot {digest[:12]} of '{name}' has been modified on disk")
        return records, meta

    def list(self, name: str) -> list[dict]:
        base = self.root / name
        if not base.exists():
            return []
        out = []
        for d in sorted(base.iterdir()):
            mp = d / "meta.json"
            if mp.exists():
                out.append(json.loads(mp.read_text(encoding="utf-8")))
        return sorted(out, key=lambda m: m["created"])

    def verify(self, name: str, digest: str) -> bool:
        try:
            self.load(name, digest, verify=True)
            return True
        except IntegrityError:
            return False

    def lineage(self, name: str, digest: str) -> list[dict]:
        """Walk parent links from the given snapshot back to its root."""
        chain = []
        cur: str | None = digest
        seen = set()
        while cur and cur not in seen:
            seen.add(cur)
            mp = self._dir(name, cur) / "meta.json"
            if not mp.exists():
                break
            meta = json.loads(mp.read_text(encoding="utf-8"))
            chain.append(meta)
            cur = meta.get("parent")
        return chain

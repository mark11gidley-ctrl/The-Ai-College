"""Data tools: inspect, split, dedupe (report only), redact (copy only), sample, CSV import with a
column mapping, leakage check, dataset versions and diffs, and a label queue for review.

Destructive actions never happen here: dedupe writes a report, redact writes a copy, and nothing
deletes rows without an explicit confirmation flag handled by the caller.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aistudio.data.clean import exact_dedupe, near_dedupe, redact
from aistudio.data.io import read_records, write_jsonl
from aistudio.data.schema import Record
from aistudio.data.split import Splits, check_leakage, stratified_split
from aistudio.data.versioning import content_hash


class LeakageFound(ValueError):
    pass


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def inspect(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        p.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"path": str(p), "records": None, "encoding_ok": False, "encoding_error": str(exc),
                "fix": "re-save the file as UTF-8 and inspect again"}
    recs = read_records(p)
    lengths = [len(r.text.split()) for r in recs]
    bins = Counter(min(l // 10 * 10, 100) for l in lengths)
    norm_counts = Counter(_norm(r.text) for r in recs)
    return {
        "path": str(p), "records": len(recs), "labels": dict(Counter(r.label for r in recs).most_common()),
        "empty_text": sum(1 for r in recs if not r.text.strip()),
        "duplicate_texts": sum(c - 1 for c in norm_counts.values() if c > 1),
        "length_words": {"min": min(lengths) if lengths else 0, "median": statistics.median(lengths) if lengths else 0,
                         "max": max(lengths) if lengths else 0},
        "length_histogram": {f"{k}-{k + 9}": v for k, v in sorted(bins.items())},
        "encoding_ok": True,
        "encoding_error": None,
        "content_hash": content_hash(recs),
    }


def split_to_folder(path: str | Path, out_dir: str | Path, *, seed: int, val: float = 0.15,
                    test: float = 0.15) -> dict[str, Any]:
    """Same seed and same data always give byte-identical split files. Writes split.json with hashes."""
    recs = read_records(path)
    s = stratified_split(recs, val=val, test=test, seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, part in (("train", s.train), ("val", s.val), ("test", s.test)):
        target = out / f"{name}.jsonl"
        write_jsonl(part, target)
        digests[name] = {"records": len(part), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    meta = {"source": str(path), "source_hash": content_hash(recs), "seed": seed, "val": val, "test": test,
            "splits": digests}
    (out / "split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def dedupe_report(path: str | Path, report_path: str | Path, *, threshold: float = 0.85, seed: int = 0) -> dict:
    """Report exact and near-duplicate groups. Never removes rows."""
    recs = read_records(path)
    exact_groups: dict[str, list[str]] = {}
    for r in recs:
        exact_groups.setdefault(_norm(r.text), []).append(r.id or "")
    exact = [ids for ids in exact_groups.values() if len(ids) > 1]
    kept, merged = near_dedupe(recs, threshold, 128, seed)
    report = {"source": str(path), "records": len(recs), "exact_groups": len(exact),
              "exact_rows_extra": sum(len(g) - 1 for g in exact), "near_clusters_merged": merged,
              "near_threshold": threshold, "exact_groups_sample": exact[:20],
              "note": "report only: no rows were removed"}
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def redact_copy(path: str | Path, out_path: str | Path) -> dict:
    src, dst = Path(path), Path(out_path)
    if src.resolve() == dst.resolve():
        raise ValueError("refusing to redact in place: choose a new output path; the original is never modified")
    recs = read_records(src)
    red, counts = redact(recs)
    write_jsonl(red, dst)
    return {"out": str(dst), "records": len(red), "redactions": counts, "original_modified": False}


def stratified_sample(path: str | Path, n: int, seed: int = 0) -> list[Record]:
    recs = read_records(path)
    if n >= len(recs):
        return recs
    by_label: dict[str, list[Record]] = {}
    for r in recs:
        by_label.setdefault(r.label, []).append(r)
    rnd = random.Random(seed)
    total = len(recs)
    out: list[Record] = []
    for label in sorted(by_label):
        group = by_label[label]
        k = max(1, round(n * len(group) / total))
        out.extend(rnd.sample(group, min(k, len(group))))
    return out[:n] if len(out) > n else out


def import_csv(path: str | Path, out_path: str | Path, *, text: str, label: str, id_col: str | None = None) -> dict:
    """Map CSV columns to text, label and id, then write JSONL. Rows with a missing field are reported."""
    recs, bad = [], []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for needed in (text, label):
            if needed not in (reader.fieldnames or []):
                raise ValueError(f"column {needed!r} not found; columns are {reader.fieldnames}")
        for i, row in enumerate(reader, start=2):
            t, l = (row.get(text) or "").strip(), (row.get(label) or "").strip()
            if not t or not l:
                bad.append(i)
                continue
            recs.append(Record(text=t, label=l, id=(row.get(id_col) if id_col else f"row-{i}")))
    write_jsonl(recs, out_path)
    return {"out": str(out_path), "records": len(recs), "skipped_rows": bad}


def leakage(train_path: str | Path, val_path: str | Path, test_path: str | Path) -> dict:
    s = Splits(train=read_records(train_path), val=read_records(val_path), test=read_records(test_path))
    try:
        checked = check_leakage(s)
    except Exception as exc:  # LeakageError from the split module
        raise LeakageFound(str(exc)) from exc
    return {"checked": checked, "leak": False}


def diff(a_path: str | Path, b_path: str | Path) -> dict:
    a = {r.id: r for r in read_records(a_path)}
    b = {r.id: r for r in read_records(b_path)}
    added = sorted(set(b) - set(a), key=str)
    removed = sorted(set(a) - set(b), key=str)
    changed = sorted((k for k in set(a) & set(b) if (a[k].text, a[k].label) != (b[k].text, b[k].label)), key=str)
    return {"added": len(added), "removed": len(removed), "changed": len(changed),
            "unchanged": len(set(a) & set(b)) - len(changed),
            "hash_a": content_hash(a.values()), "hash_b": content_hash(b.values())}


def record_version(path: str | Path, versions_file: str | Path, note: str = "") -> dict:
    recs = read_records(path)
    entry = {"hash": content_hash(recs), "records": len(recs), "note": note,
             "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": str(path)}
    vf = Path(versions_file)
    history = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else []
    history.append(entry)
    vf.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return entry


def label_queue(run_dir: str | Path, data_path: str | Path, out_csv: str | Path, n: int = 50) -> dict:
    """Rank examples by how unsure the model is (smallest top-1 minus top-2 probability) for review."""
    from aistudio.config import RunConfig
    from aistudio.eval.run import predict_probs
    recs = read_records(data_path)
    probs, labels = predict_probs(run_dir, recs)
    srt = np.sort(probs, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    order = np.argsort(margin)[:n]
    with Path(out_csv).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "predicted", "margin"])
        for i in order:
            w.writerow([recs[i].id, recs[i].text, labels[int(np.argmax(probs[i]))], round(float(margin[i]), 4)])
    return {"out": str(out_csv), "rows": int(len(order))}

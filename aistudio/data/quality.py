"""Phase 3 data quality: per-example flags, label-noise review, a locked holdout, a column-mapping
preview, and a label round-trip for the active-learning queue.

Nothing here edits labels or overwrites an input. Every writer names a new output file, and
suspect rows go to a review file for a person to decide.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from aistudio.data.clean import detect_language
from aistudio.data.io import read_records, write_jsonl
from aistudio.data.schema import Record
from aistudio.data.split import Splits, stratified_split


class SafetyRefusal(ValueError):
    """A refusal that protects a lock or a split from silent change. Maps to exit code 3."""


# ---- per-example flags ---------------------------------------------------
def quality_flags(recs: list[Record], *, min_tokens: int = 2, max_chars: int = 2000) -> list[dict[str, Any]]:
    """One row per record with a list of flags. Flags: empty, too_short, too_long, duplicate
    (same text and label as another row), label_conflict (same text, different label),
    language_mismatch (language differs from the dataset's majority language)."""
    langs = [detect_language(r.text) for r in recs]
    known = [l for l in langs if l not in ("unknown", "other")]
    majority = Counter(known).most_common(1)[0][0] if known else None
    by_text: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_text[" ".join(r.text.lower().split())].append(i)
    rows = []
    for i, r in enumerate(recs):
        flags = []
        text = r.text.strip()
        if not text:
            flags.append("empty")
        else:
            if len(text.split()) < min_tokens:
                flags.append("too_short")
            if len(text) > max_chars:
                flags.append("too_long")
        key = " ".join(r.text.lower().split())
        others = [j for j in by_text[key] if j != i]
        if others:
            if any(recs[j].label == r.label for j in others):
                flags.append("duplicate")
            if any(recs[j].label != r.label for j in others):
                flags.append("label_conflict")
        if majority and langs[i] not in (majority, "unknown", "other"):
            flags.append("language_mismatch")
        rows.append({"index": i, "id": r.id or f"row-{i}", "label": r.label, "flags": flags})
    return rows


def write_quality_report(recs: list[Record], out_csv: str | Path) -> dict[str, Any]:
    rows = quality_flags(recs)
    counts: Counter = Counter(f for row in rows for f in row["flags"])
    with Path(out_csv).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "id", "label", "flags"])
        for row in rows:
            if row["flags"]:
                w.writerow([row["index"], row["id"], row["label"], ";".join(row["flags"])])
    return {"out": str(out_csv), "records": len(recs), "flagged": sum(1 for r in rows if r["flags"]),
            "flag_counts": dict(counts), "edits_made": 0}


# ---- label-noise review --------------------------------------------------
def out_of_fold_probs(recs: list[Record], *, n_folds: int = 5, n_features: int = 2 ** 14,
                      ngram_max: int = 1, epochs: int = 5, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Cross-validated predicted probabilities: every row is scored by a model that never saw it."""
    from aistudio.train.model import LogReg, featurize_all
    labels = sorted({r.label for r in recs})
    lid = {l: i for i, l in enumerate(labels)}
    y = np.array([lid[r.label] for r in recs], dtype=np.int64)
    ex = featurize_all([r.text for r in recs], ngram_max, n_features)
    rng = np.random.RandomState(seed)
    fold = np.zeros(len(recs), dtype=np.int64)
    for c in range(len(labels)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(idx.size) % n_folds
    probs = np.zeros((len(recs), len(labels)))
    for k in range(n_folds):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        if te.size == 0:
            continue
        model = LogReg(n_features, len(labels))
        for _ in range(epochs):
            order = rng.permutation(tr)
            for lo in range(0, order.size, 16):
                ids = order[lo:lo + 16]
                _, gW, gb = model.loss_and_grads([ex[i] for i in ids], y[ids])
                model.adamw_step(gW / ids.size, gb / ids.size, 0.05, 1e-4)
        z = model.logits([ex[i] for i in te]).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        probs[te] = p / p.sum(axis=1, keepdims=True)
    return probs, labels


def label_noise_review(recs: list[Record], out_csv: str | Path, *, n_folds: int = 5, seed: int = 0,
                       **kw) -> dict[str, Any]:
    """Confident-learning style review. A row is suspect when its given label has a low out-of-fold
    probability (below that class's average self-confidence) and another class is clearly preferred.
    Writes a review file ranked by severity. Never edits labels."""
    probs, labels = out_of_fold_probs(recs, n_folds=n_folds, seed=seed, **kw)
    lid = {l: i for i, l in enumerate(labels)}
    y = np.array([lid[r.label] for r in recs])
    thresholds = np.array([probs[y == c, c].mean() if (y == c).any() else 0.0 for c in range(len(labels))])
    given = probs[np.arange(len(recs)), y]
    best_other = np.argmax(np.where(np.eye(len(labels))[y] == 1, -1, probs), axis=1)
    suspect = (given < thresholds[y]) & (probs[np.arange(len(recs)), best_other] > given)
    severity = thresholds[y] - given
    order = [i for i in np.argsort(-severity) if suspect[i]]
    with Path(out_csv).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text", "given_label", "suggested_label", "given_prob", "severity", "decision"])
        for i in order:
            w.writerow([recs[i].id or f"row-{i}", recs[i].text, recs[i].label, labels[int(best_other[i])],
                        f"{given[i]:.4f}", f"{severity[i]:.4f}", ""])
    return {"out": str(out_csv), "suspect": int(suspect.sum()), "records": len(recs),
            "suspect_rate": round(float(suspect.mean()), 4), "edits_made": 0,
            "note": "a person decides each row in the decision column; no label was changed"}


# ---- locked holdout ------------------------------------------------------
def _holdout_digest(splits: Splits) -> str:
    h = hashlib.sha256()
    for r in sorted(splits.test, key=lambda r: (r.label, r.text)):
        h.update(f"{r.label}\x1f{r.text}\x1e".encode("utf-8"))
    return h.hexdigest()


def lock_holdout(recs: list[Record], lock_path: str | Path, *, val: float, test: float, seed: int) -> Splits:
    """Split and write a lock file with the test set's digest. Refuses to replace an existing lock."""
    lock = Path(lock_path)
    splits = stratified_split(recs, val=val, test=test, seed=seed)
    digest = _holdout_digest(splits)
    if lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old["test_digest"] != digest:
            raise SafetyRefusal("holdout already locked with a different test set; refusing to change it")
        return splits
    lock.write_text(json.dumps({"test_digest": digest, "test_size": len(splits.test),
                                "val": val, "test": test, "seed": seed}, indent=2), encoding="utf-8")
    return splits


def verify_holdout(recs: list[Record], lock_path: str | Path, *, val: float, test: float, seed: int) -> dict[str, Any]:
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    splits = stratified_split(recs, val=val, test=test, seed=seed)
    ok = _holdout_digest(splits) == lock["test_digest"]
    return {"ok": ok, "test_size": len(splits.test)}


# ---- column mapping preview ----------------------------------------------
def map_preview(path: str | Path, mapping: dict[str, str], *, n: int = 5) -> dict[str, Any]:
    """Apply a column mapping {text: col, label: col, id: col?} to a CSV or JSONL file. Returns counts and
    the first rows. Nothing is written."""
    p = Path(path)
    rows = []
    if p.suffix.lower() == ".csv":
        with p.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames or []
            for needed in ("text", "label"):
                if needed not in mapping or mapping[needed] not in cols:
                    raise ValueError(f"mapping {needed!r} must name a column; columns are {cols}")
            rows = list(reader)
        get = lambda row, key: row.get(mapping[key]) if key in mapping else None
    else:
        raw = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = raw
        get = lambda row, key: row.get(mapping[key]) if key in mapping else None
    good, bad = [], []
    for i, row in enumerate(rows, start=2):
        t = (get(row, "text") or "").strip()
        l = (get(row, "label") or "").strip()
        if t and l:
            good.append({"text": t, "label": l, "id": get(row, "id")})
        else:
            bad.append(i)
    return {"rows_total": len(rows), "rows_mappable": len(good), "rows_skipped": len(bad),
            "skipped_lines": bad[:20], "labels": sorted({g["label"] for g in good}),
            "sample": good[:n], "written": False}


def map_write(path: str | Path, mapping: dict[str, str], out_jsonl: str | Path) -> dict[str, Any]:
    """Write the mapped records to a NEW JSONL file. Refuses to overwrite an existing file."""
    out = Path(out_jsonl)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new file")
    prev = map_preview(path, mapping, n=0)
    recs = [Record(text=g["text"], label=g["label"], id=g["id"]) for g in _mapped(path, mapping)]
    write_jsonl(recs, out)
    return {"out": str(out), "records": len(recs), "skipped_rows": prev["rows_skipped"]}


def _mapped(path, mapping):
    preview = map_preview(path, mapping, n=10**9)
    return preview["sample"]


# ---- active-learning round trip -------------------------------------------
def labelled_from_queue(queue_csv: str | Path, data_jsonl: str | Path, out_jsonl: str | Path) -> dict[str, Any]:
    """Read a labelling CSV (id, text, predicted, label) and write NEW records for rows with a label filled in.
    Rows without a label are left out. The original data file is not changed."""
    out = Path(out_jsonl)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new file")
    labelled = {}
    with Path(queue_csv).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("label") or "").strip():
                labelled[row["id"]] = (row["text"], row["label"].strip())
    recs = [Record(text=t, label=l, id=i, meta={"source": "active_learning"}) for i, (t, l) in labelled.items()]
    write_jsonl(recs, out)
    return {"out": str(out), "labelled": len(recs)}


# ---- training-only augmentation ------------------------------------------
def augment_train_only(splits: Splits, generators: list[str], *, per_record: int = 2, seed: int = 0) -> Splits:
    """Add generated records to the training split only. Validation and test are returned unchanged,
    and a check confirms that no generated text appears in them."""
    from aistudio.data.augment import augment
    generated = augment(splits.train, generators, per_record=per_record, seed=seed)
    new_train = list(splits.train) + generated
    held = {r.text.strip().lower() for r in splits.val + splits.test}
    leaked = [g for g in generated if g.text.strip().lower() in held]
    if leaked:
        raise SafetyRefusal(f"{len(leaked)} generated texts match validation or test; refusing")
    return Splits(train=new_train, val=splits.val, test=splits.test)

import csv
import json

import numpy as np
import pytest

from aistudio.data import Record
from aistudio.data import quality as Q


def _recs():
    out = []
    rng = np.random.RandomState(0)
    for i in range(40):
        out.append(Record(text=f"where is my parcel {i} tracking", label="tracking", id=f"t{i}"))
        out.append(Record(text=f"i want a refund for jacket {i}", label="returns", id=f"r{i}"))
    return out


def test_quality_flags_detect_empty_short_duplicate_and_conflict():
    recs = [Record("", "a", id="e"), Record("hi", "a", id="s"),
            Record("track my order now", "x", id="d1"), Record("track my order now", "x", id="d2"),
            Record("track my order now", "y", id="c1")]
    rows = {r["id"]: r["flags"] for r in Q.quality_flags(recs)}
    assert "empty" in rows["e"]
    assert "too_short" in rows["s"]
    assert "duplicate" in rows["d1"]
    assert "label_conflict" in rows["c1"]


def test_quality_report_writes_new_file_and_edits_nothing(tmp_path):
    recs = _recs()
    before = [r.label for r in recs]
    out = tmp_path / "quality.csv"
    summary = Q.write_quality_report(recs, out)
    assert summary["edits_made"] == 0
    assert [r.label for r in recs] == before
    assert out.exists()


def test_label_noise_review_finds_planted_flips_and_never_edits(tmp_path):
    recs = _recs()
    flipped = {0, 2, 4, 6}   # tracking rows relabelled as returns
    for i in flipped:
        recs[i] = Record(recs[i].text, "returns", id=recs[i].id)
    before = [r.label for r in recs]
    out = tmp_path / "noise.csv"
    res = Q.label_noise_review(recs, out, n_folds=3, seed=0, n_features=2**12, epochs=6)
    assert res["edits_made"] == 0
    assert [r.label for r in recs] == before
    with out.open() as fh:
        ids = {row["id"] for row in csv.DictReader(fh)}
    planted = {recs[i].id for i in flipped}
    assert len(planted & ids) >= 3, "review should surface most planted label errors"


def test_holdout_lock_refuses_a_changed_test_set(tmp_path):
    recs = _recs()
    lock = tmp_path / "holdout.lock.json"
    s1 = Q.lock_holdout(recs, lock, val=0.2, test=0.2, seed=1)
    s2 = Q.lock_holdout(recs, lock, val=0.2, test=0.2, seed=1)
    assert [r.text for r in s1.test] == [r.text for r in s2.test]
    with pytest.raises(ValueError, match="refusing"):
        Q.lock_holdout(recs, lock, val=0.2, test=0.2, seed=2)
    assert Q.verify_holdout(recs, lock, val=0.2, test=0.2, seed=1)["ok"]


def test_column_mapping_preview_then_write_to_new_file(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text("body,tag,ticket\nwhere is my order,shipping,1\n,shipping,2\nrefund please,billing,3\n", encoding="utf-8")
    mapping = {"text": "body", "label": "tag", "id": "ticket"}
    prev = Q.map_preview(src, mapping)
    assert prev["rows_mappable"] == 2 and prev["rows_skipped"] == 1 and prev["written"] is False
    out = tmp_path / "mapped.jsonl"
    res = Q.map_write(src, mapping, out)
    assert res["records"] == 2 and out.exists()
    with pytest.raises(FileExistsError):
        Q.map_write(src, mapping, out)


def test_mapping_rejects_unknown_column(tmp_path):
    src = tmp_path / "raw.csv"
    src.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must name a column"):
        Q.map_preview(src, {"text": "nope", "label": "b"})


def test_label_round_trip_writes_only_labelled_rows(tmp_path):
    q = tmp_path / "queue.csv"
    q.write_text("id,text,predicted,label\n1,hello there,a,a\n2,refund now,b,\n", encoding="utf-8")
    out = tmp_path / "labelled.jsonl"
    res = Q.labelled_from_queue(q, tmp_path / "unused.jsonl", out)
    assert res["labelled"] == 1
    assert json.loads(out.read_text().splitlines()[0])["label"] == "a"


def test_augmentation_touches_training_only():
    from aistudio.data.split import stratified_split
    recs = _recs()
    s = stratified_split(recs, val=0.2, test=0.2, seed=0)
    aug = Q.augment_train_only(s, ["eda_swap"], per_record=1, seed=0)
    assert len(aug.train) >= len(s.train)
    assert [r.text for r in aug.val] == [r.text for r in s.val]
    assert [r.text for r in aug.test] == [r.text for r in s.test]
    assert all(r.meta.get("generated_by") for r in aug.train[len(s.train):])

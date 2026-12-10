import json
import subprocess
import sys
from pathlib import Path

import pytest

from aistudio.data import tools as T
from aistudio.data.io import read_records, write_jsonl
from aistudio.data.schema import Record
from aistudio.presets import demo_records, get_preset

ROOT = Path(__file__).resolve().parents[1]


def _file(tmp_path, name="d.jsonl", per=40):
    recs = demo_records(get_preset("sentiment"), per_label=per)
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return p


def test_inspect_reports_counts_and_hash(tmp_path):
    out = T.inspect(_file(tmp_path))
    assert out["records"] == 120 and set(out["labels"]) == {"positive", "negative", "neutral"}
    assert out["encoding_ok"] and len(out["content_hash"]) == 64


def test_inspect_flags_bad_encoding(tmp_path):
    p = tmp_path / "latin.jsonl"
    p.write_bytes(b'{"id":"1","text":"caf\xe9","label":"x"}\n')
    out = T.inspect(p)
    assert out["encoding_ok"] is False and out["records"] is None and "re-save" in out["fix"]


def test_split_is_reproducible_byte_for_byte(tmp_path):
    src = _file(tmp_path)
    a = T.split_to_folder(src, tmp_path / "a", seed=7)
    b = T.split_to_folder(src, tmp_path / "b", seed=7)
    assert a["splits"] == b["splits"]
    assert (tmp_path / "a" / "train.jsonl").read_bytes() == (tmp_path / "b" / "train.jsonl").read_bytes()
    c = T.split_to_folder(src, tmp_path / "c", seed=8)
    assert c["splits"] != a["splits"]


def test_dedupe_reports_and_never_removes(tmp_path):
    src = tmp_path / "dup.jsonl"
    recs = [Record(text="same words here", label="a", id="1"), Record(text="same words here", label="a", id="2"),
            Record(text="something else entirely", label="b", id="3")]
    write_jsonl(recs, src)
    rep = T.dedupe_report(src, tmp_path / "r.json")
    assert rep["exact_groups"] == 1 and rep["exact_rows_extra"] == 1
    assert len(read_records(src)) == 3  # original untouched


def test_redact_writes_a_copy_and_refuses_in_place(tmp_path):
    src = tmp_path / "pii.jsonl"
    write_jsonl([Record(text="mail me at jane@example.com", label="a", id="1")], src)
    out = T.redact_copy(src, tmp_path / "red.jsonl")
    assert "jane@example.com" not in (tmp_path / "red.jsonl").read_text(encoding="utf-8")
    assert "jane@example.com" in src.read_text(encoding="utf-8") and out["original_modified"] is False
    with pytest.raises(ValueError, match="in place"):
        T.redact_copy(src, src)


def test_sample_is_stratified_and_seeded(tmp_path):
    src = _file(tmp_path)
    a = T.stratified_sample(src, 30, seed=1)
    b = T.stratified_sample(src, 30, seed=1)
    assert [r.id for r in a] == [r.id for r in b] and len(a) == 30
    assert {r.label for r in a} == {"positive", "negative", "neutral"}


def test_import_csv_maps_columns_and_reports_skipped_rows(tmp_path):
    csvp = tmp_path / "in.csv"
    csvp.write_text("comment,tag,ref\nhello there,pos,a1\n,neg,a2\nbad thing,neg,a3\n", encoding="utf-8")
    out = T.import_csv(csvp, tmp_path / "out.jsonl", text="comment", label="tag", id_col="ref")
    assert out["records"] == 2 and out["skipped_rows"] == [3]
    with pytest.raises(ValueError, match="not found"):
        T.import_csv(csvp, tmp_path / "x.jsonl", text="nope", label="tag")


def test_leakage_blocks_overlap(tmp_path):
    train = tmp_path / "t.jsonl"; val = tmp_path / "v.jsonl"; test = tmp_path / "te.jsonl"
    write_jsonl([Record(text="shared sentence", label="a", id="1")], train)
    write_jsonl([Record(text="shared sentence", label="a", id="2")], val)
    write_jsonl([Record(text="fresh words", label="b", id="3")], test)
    with pytest.raises(T.LeakageFound):
        T.leakage(train, val, test)


def test_diff_counts_added_removed_changed(tmp_path):
    a = tmp_path / "a.jsonl"; b = tmp_path / "b.jsonl"
    write_jsonl([Record(text="x", label="l", id="1"), Record(text="y", label="l", id="2")], a)
    write_jsonl([Record(text="x", label="l", id="1"), Record(text="y2", label="l", id="2"),
                 Record(text="z", label="l", id="3")], b)
    d = T.diff(a, b)
    assert d["added"] == 1 and d["removed"] == 0 and d["changed"] == 1 and d["unchanged"] == 1


def test_version_history_appends(tmp_path):
    src = _file(tmp_path)
    T.record_version(src, tmp_path / "v.json", note="first")
    T.record_version(src, tmp_path / "v.json", note="again")
    hist = json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))
    assert len(hist) == 2 and hist[0]["hash"] == hist[1]["hash"]


def test_cli_inspect_runs(tmp_path):
    src = _file(tmp_path)
    out = subprocess.run([sys.executable, "-m", "aistudio", "data", "inspect", str(src)], capture_output=True,
                         text=True, cwd=str(ROOT), env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0 and '"records": 120' in out.stdout

import json

import numpy as np
import pytest

from aistudio.data import (
    CleanConfig, DataValidationError, DatasetStore, LeakageError, Record,
    augment, check_leakage, clean, content_hash, dataset_stats, read_records,
    stratified_split, write_records,
)
from aistudio.data.clean import detect_language, near_dedupe, redact
from aistudio.data.io import FormatError, read_csv
from aistudio.data.versioning import IntegrityError


def recs(n_per_label=10):
    out = []
    for i in range(n_per_label):
        out.append(Record(text=f"where is my order number {i}", label="tracking"))
        out.append(Record(text=f"how do I return item {i} please", label="returns"))
        out.append(Record(text=f"what are your opening hours on day {i}", label="hours"))
    return out


# ---- validation & I/O -------------------------------------------------
def test_jsonl_errors_name_every_bad_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"text":"ok","label":"a"}\n{"text":"","label":"a"}\n{"label":"b"}\nnot json\n', encoding="utf-8")
    with pytest.raises(DataValidationError) as exc:
        read_records(p)
    msg = str(exc.value)
    assert "line 2" in msg and "field 'text' is empty" in msg
    assert "line 3" in msg and "field 'text' is missing" in msg
    assert "line 4" in msg and "not valid JSON" in msg


def test_csv_requires_header_and_reads_rows(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('text,label\n"hi, there",greet\nwhere,"shipping"\n', encoding="utf-8")
    rows = read_records(p)
    assert [(r.text, r.label) for r in rows] == [("hi, there", "greet"), ("where", "shipping")]
    bad = tmp_path / "nohdr.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(FormatError, match="header must contain"):
        read_csv(bad)


def test_hf_export_and_roundtrip(tmp_path):
    p = tmp_path / "hf.json"
    p.write_text(json.dumps({"rows": [{"row": {"text": "a b", "label": "x"}}]}), encoding="utf-8")
    assert read_records(p)[0].label == "x"
    out = tmp_path / "out.jsonl"
    assert write_records(read_records(p), out) == 1


def test_parquet_missing_dependency_message(tmp_path):
    try:
        import pyarrow  # noqa: F401
        pytest.skip("pyarrow installed")
    except ImportError:
        pass
    with pytest.raises(FormatError, match="aistudio\\[parquet\\]"):
        read_records(tmp_path / "x.parquet")


# ---- versioning -------------------------------------------------------
def test_hash_is_order_independent_and_content_sensitive():
    a = recs(3)
    assert content_hash(a) == content_hash(list(reversed(a)))
    b = a[:-1] + [Record(text="changed", label="hours")]
    assert content_hash(a) != content_hash(b)


def test_store_save_load_verify_and_tamper_detection(tmp_path):
    events = []
    store = DatasetStore(tmp_path, audit=lambda k, d: events.append((k, d)))
    h = store.save("support", recs(3), source="unit", author="alice")
    assert store.save("support", list(reversed(recs(3))), source="unit", author="alice") == h  # idempotent
    loaded, meta = store.load("support", h)
    assert len(loaded) == 9 and meta["author"] == "alice"
    assert events and events[0][0] == "dataset.save"
    # tamper with the stored file
    f = tmp_path / "support" / h / "records.jsonl"
    f.write_text(f.read_text(encoding="utf-8").replace("order", "ORDER", 1), encoding="utf-8")
    assert store.verify("support", h) is False
    with pytest.raises(IntegrityError):
        store.load("support", h)


def test_lineage_walks_parents(tmp_path):
    store = DatasetStore(tmp_path)
    h1 = store.save("d", recs(2), source="raw", author="a")
    h2 = store.save("d", recs(3), source="clean", author="a", parent=h1, transforms=["clean"])
    chain = store.lineage("d", h2)
    assert [m["hash"] for m in chain] == [h2, h1]
    assert chain[0]["transforms"] == ["clean"]


# ---- cleaning ---------------------------------------------------------
def test_redaction_covers_pii_types():
    rs = [Record(text="mail bob@example.com or call 415-555-0199 key sk-abcdefghijklmnop1234 at 12 Maple Street", label="x")]  # secret-scan: ignore (fake key for the redaction test)
    out, counts = redact(rs)
    t = out[0].text
    assert "[EMAIL]" in t and "[PHONE]" in t and "[API_KEY]" in t and "[ADDRESS]" in t
    assert "bob@example.com" not in t and "415-555-0199" not in t
    assert counts["email"] == 1 and counts["phone"] == 1 and counts["api_key"] == 1 and counts["address"] == 1


def test_near_duplicates_are_clustered():
    base = "please tell me how long shipping takes to the north region of the country"
    near = base + " today"
    other = "completely unrelated sentence about refunds for damaged jackets bought last year"
    rs = [Record(text=base, label="a"), Record(text=near, label="a"), Record(text=other, label="a")]
    kept, merged = near_dedupe(rs, threshold=0.7, num_perm=128, seed=0)
    assert merged == 1 and len(kept) == 2
    assert other in [r.text for r in kept]


def test_language_detection_and_filter():
    assert detect_language("this is the best way to do it and it is not hard") == "en"
    assert detect_language("el perro y la casa de los vecinos por la tarde") == "es"
    assert detect_language("这是一个测试句子") == "other"


def test_clean_pipeline_reports_each_step(tmp_path):
    wl = tmp_path / "bad.txt"
    wl.write_text("slurword\n", encoding="utf-8")
    rs = [
        Record(text="   ", label="a"),
        Record(text="where is my parcel today please", label="a"),
        Record(text="where is my parcel today please", label="a"),  # exact dupe
        Record(text="hola mi amigo como estas hoy por la tarde", label="a"),  # not english
        Record(text="this slurword is in my message about the order", label="b"),
        Record(text="email me at jo@x.org about the refund quickly", label="a"),
    ]
    cfg = CleanConfig(toxicity_wordlist=str(wl), toxicity_action="drop")
    out, rep = clean(rs, cfg)
    names = [s.name for s in rep.steps]
    assert names[:3] == ["empty", "length", "language"]
    assert any(s.name == "exact_dedupe" and s.removed == 1 for s in rep.steps)
    assert all("slurword" not in r.text for r in out)
    assert any("[EMAIL]" in r.text for r in out)
    assert rep.summary().count("\n") >= 4


def test_conflicts_are_reported_not_dropped():
    rs = [Record(text="same text here for both", label="a"), Record(text="same text here for both", label="b")]
    out, rep = clean(rs, CleanConfig(steps=("exact_dedupe", "conflicts")))
    assert len(out) == 2  # different labels are not exact duplicates
    assert rep.conflicts == [{"text": "same text here for both", "labels": ["a", "b"]}]


# ---- splitting & leakage ----------------------------------------------
def test_stratified_split_is_deterministic_and_keeps_every_label_in_train():
    data = recs(10)
    s1 = stratified_split(data, val=0.2, test=0.2, seed=7)
    s2 = stratified_split(data, val=0.2, test=0.2, seed=7)
    assert [r.text for r in s1.test] == [r.text for r in s2.test]
    assert sum(s1.sizes().values()) == len(data)
    assert {r.label for r in s1.train} == {"tracking", "returns", "hours"}
    assert {r.label for r in s1.test} == {"tracking", "returns", "hours"}


def test_leakage_detected_across_casing_and_accents():
    from aistudio.data.split import Splits

    tr = [Record(text="Café opening hours", label="h")]
    te = [Record(text="cafe OPENING hours", label="h")]
    with pytest.raises(LeakageError):
        check_leakage(Splits(train=tr, val=[], test=te))


# ---- stats & augmentation ---------------------------------------------
def test_stats_fields_present():
    st = dataset_stats(recs(4))
    assert st["count"] == 12
    assert set(st["labels"]) == {"tracking", "returns", "hours"}
    assert st["class_balance"]["max_over_min"] == 1.0
    assert len(st["char_length_histogram"]["counts"]) == 10
    assert st["tokens"]["total"] > 0


def test_augmentation_adds_provenance_and_is_seeded():
    data = recs(3)
    a1 = augment(data, ["eda_swap", "eda_delete", "eda_synonym"], per_record=1, seed=3)
    a2 = augment(data, ["eda_swap", "eda_delete", "eda_synonym"], per_record=1, seed=3)
    assert [r.text for r in a1] == [r.text for r in a2]
    assert a1 and all(r.meta["generated_by"] and r.meta["source_hash"] and r.meta["generator_version"] for r in a1)


def test_custom_generator_plugin_via_registry():
    from aistudio.data.augment import register

    register("test_upper", lambda text, rng: [text.upper() + "!"])
    out = augment([Record(text="hello there friend", label="g")], ["test_upper"], per_record=1)
    assert out[0].text == "HELLO THERE FRIEND!" and out[0].meta["generated_by"] == "test_upper"

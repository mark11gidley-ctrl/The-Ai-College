"""Workstream 3: importers, labelling agreement, active learning, dataset cards, streaming dedupe,
synthetic provenance, and content-hash diffs."""
import json

import numpy as np
import pytest

from aistudio.cli import main
from aistudio.data import active, agreement, card, diff, importers, lsh, synth
from aistudio.data.schema import Record


# ---- importers --------------------------------------------------------------
def test_tsv_import_reads_rows(tmp_path):
    f = tmp_path / "d.tsv"
    f.write_text("id\ttext\tlabel\n1\tgreat stuff\tpos\n2\tawful\tneg\n", encoding="utf-8")
    recs = importers.read_tsv(f, id_col="id")
    assert [(r.id, r.label) for r in recs] == [("1", "pos"), ("2", "neg")]


def test_tsv_error_names_file_line_and_field(tmp_path):
    f = tmp_path / "bad.tsv"
    f.write_text("text\tlabel\nhello\tpos\n\tneg\n", encoding="utf-8")
    with pytest.raises(importers.ImportIssue) as exc:
        importers.read_tsv(f)
    assert exc.value.file.endswith("bad.tsv") and exc.value.line == 3 and exc.value.field == "text"


def test_missing_header_column_is_reported(tmp_path):
    f = tmp_path / "h.tsv"
    f.write_text("body\tlabel\nx\ty\n", encoding="utf-8")
    with pytest.raises(importers.ImportIssue) as exc:
        importers.read_tsv(f)
    assert exc.value.line == 1 and exc.value.field == "text"


def test_excel_without_extra_explains_itself(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "openpyxl":
            raise ImportError("no openpyxl")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(importers.MissingExtra):
        importers.read_excel(tmp_path / "x.xlsx")


def test_excel_round_trip_when_extra_present(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["text", "label"])
    ws.append(["nice day", "pos"])
    f = tmp_path / "d.xlsx"
    wb.save(f)
    recs = importers.read_excel(f)
    assert recs[0].text == "nice day" and recs[0].label == "pos"


def test_image_manifest_checks_files_exist(tmp_path):
    (tmp_path / "cat_01.png").write_bytes(b"x")
    m = tmp_path / "m.csv"
    m.write_text("file,label\ncat_01.png,cat\nghost.png,dog\n", encoding="utf-8")
    with pytest.raises(importers.ImportIssue) as exc:
        importers.read_image_manifest(m)
    assert exc.value.field == "file" and "ghost.png" in exc.value.message


def test_image_manifest_ok(tmp_path):
    (tmp_path / "cat_01.png").write_bytes(b"x")
    m = tmp_path / "m.csv"
    m.write_text("file,label\ncat_01.png,cat\n", encoding="utf-8")
    recs = importers.read_image_manifest(m)
    assert recs[0].meta == {"file": "cat_01.png", "modality": "image"} and recs[0].text == "cat 01"


# ---- agreement and adjudication ----------------------------------------------
def test_cohen_kappa_known_value():
    assert agreement.cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"]) == pytest.approx(0.5)  # po=.75, pe=.5


def test_cohen_kappa_perfect_and_length_check():
    assert agreement.cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    with pytest.raises(ValueError):
        agreement.cohen_kappa(["a"], ["a", "b"])


def test_krippendorff_perfect_and_disagreeing():
    assert agreement.krippendorff_alpha({"1": ["a", "a"], "2": ["b", "b"], "3": ["a", "a"]}) == pytest.approx(1.0)
    assert agreement.krippendorff_alpha({"1": ["a", "b"], "2": ["b", "a"], "3": ["a", "b"]}) < 0


def test_krippendorff_handles_missing_values():
    val = agreement.krippendorff_alpha({"1": ["a", None, "a"], "2": ["b", "b", None], "3": ["a", "a", "a"]})
    assert -1 <= val <= 1


def test_adjudication_flags_ties():
    res = agreement.adjudicate({"i1": {"a": "pos", "b": "pos", "c": "neg"},
                                "i2": {"a": "pos", "b": "neg"}})
    assert res["i1"]["label"] == "pos" and res["i1"]["status"] == "majority"
    assert res["i2"]["label"] is None and res["i2"]["status"] == "needs_adjudication"


def test_duplicate_annotator_is_refused(tmp_path):
    f = tmp_path / "ann.csv"
    f.write_text("item_id,annotator,label\n1,a,pos\n1,a,neg\n", encoding="utf-8")
    with pytest.raises(ValueError):
        agreement.read_annotations(f)


def test_label_studio_export_shape(tmp_path):
    out = tmp_path / "ls.json"
    assert agreement.to_label_studio([Record(text="hi", label="pos", id="1")], out) == 1
    task = json.loads(out.read_text())[0]
    assert task["data"]["text"] == "hi"
    assert task["annotations"][0]["result"][0]["value"]["choices"] == ["pos"]


# ---- active learning ----------------------------------------------------------
def test_uncertainty_orders_as_expected():
    uniform = np.array([[0.5, 0.5]])
    sure = np.array([[0.99, 0.01]])
    for method in active.METHODS:
        assert active.uncertainty(uniform, method)[0] > active.uncertainty(sure, method)[0]
    with pytest.raises(ValueError):
        active.uncertainty(uniform, "random")


def test_active_export_is_a_new_file_and_leaves_input_alone(tmp_path):
    src = tmp_path / "pool.jsonl"
    src.write_text('{"id": "1", "text": "a", "label": ""}\n', encoding="utf-8")
    before = src.read_text()
    out = tmp_path / "batch.jsonl"
    n = active.export_batch([{"id": "1", "text": "a", "score": 0.7}], out)
    assert n == 1 and src.read_text() == before
    row = json.loads(out.read_text())
    assert row["label"] == "" and row["score"] == 0.7


# ---- dataset cards ------------------------------------------------------------
def _recs():
    return [Record(text="hello there friend", label="pos", id="1"),
            Record(text="mail me at jo@example.com", label="neg", id="2"),
            Record(text="call 555 123 4567 today", label="neg", id="3")]


def test_card_has_balance_lengths_and_pii_counts():
    c = card.build_card(_recs(), name="d", source="survey", license_name="CC-BY-4.0")
    assert c["class_balance"]["neg"]["count"] == 2
    assert c["pii_scan"]["records_with_email"] == 1
    assert c["pii_scan"]["records_with_phone_like"] == 1
    assert c["content_hash"] and c["license_warnings"] == []


def test_card_warns_on_unknown_and_restrictive_licences():
    assert card.build_card(_recs(), name="d", source="x")["license_warnings"]
    warns = card.build_card(_recs(), name="d", source="x", license_name="CC-BY-NC-4.0")["license_warnings"]
    assert any("restrictive" in w for w in warns)


def test_card_files_written(tmp_path):
    c = card.build_card(_recs(), name="d", source="x", license_name="MIT")
    jp, mp = card.write_card(c, tmp_path / "card")
    assert json.loads(jp.read_text())["name"] == "d"
    assert "# Dataset card: d" in mp.read_text()


# ---- streaming dedupe --------------------------------------------------------
LONG = " ".join(f"word{i}" for i in range(40))


def test_exact_and_near_duplicates_are_dropped_and_distinct_kept():
    near = LONG.replace("word5 ", "changed ")
    recs = [Record(text=LONG, label="a", id="1"), Record(text=LONG, label="a", id="2"),
            Record(text=near, label="a", id="3"), Record(text="completely different sentence about cats and dogs", label="b", id="4")]
    kept, dropped = lsh.dedupe(recs, threshold=0.6)
    assert [r.id for r in kept] == ["1", "4"]
    assert {d["id"] for d in dropped} == {"2", "3"}


def test_dedupe_is_streaming_over_a_generator():
    gen = (Record(text=f"unique text number {i} with some extra words", label="a", id=str(i)) for i in range(50))
    kept, dropped = lsh.dedupe(gen)
    assert len(kept) == 50 and dropped == []


def test_bands_must_divide_permutations():
    with pytest.raises(ValueError):
        list(lsh.stream_dedupe([Record(text="x", label="a", id="1")], num_perm=64, bands=10))


# ---- synthetic data -----------------------------------------------------------
def test_template_generator_fills_slots_and_tags_provenance():
    recs = synth.template_generator(label="order", templates=["where is my {{item}}"],
                                    slots={"item": ["parcel", "order"]}, n=10)
    assert len(recs) == 2 and all(synth.is_synthetic(r) for r in recs)
    assert all(r.meta["excluded_from_holdout"] for r in recs)


def test_missing_slot_values_fail_clearly():
    with pytest.raises(ValueError, match="item"):
        synth.fill_template("{{item}}", {"item": []})


def test_synthetic_records_are_refused_in_holdout():
    recs = synth.template_generator(label="x", templates=["hi {{w}}"], slots={"w": ["a"]}, n=1)
    with pytest.raises(ValueError):
        synth.check_holdout(recs)
    synth.check_holdout([Record(text="real", label="x", id="r")])


def test_synth_cli_refuses_unknown_generator(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"generator": "nope", "label": "a", "templates": ["x"], "slots": {}}))
    assert main(["data", "synth", str(spec), "-n", "3", "-o", str(tmp_path / "o.jsonl")]) == 1


# ---- content-hash diff ---------------------------------------------------------
def test_diff_counts_added_removed_and_relabelled():
    a = [Record(text="one", label="x", id="1"), Record(text="two", label="x", id="2"),
         Record(text="three", label="y", id="3")]
    b = [Record(text="one", label="x", id="9"), Record(text="two", label="z", id="2"),
         Record(text="four", label="y", id="4")]
    out = diff.diff_records(a, b)
    assert out == {"unchanged": 1, "added": 1, "removed": 1, "relabelled": 1}


def test_diff_ignores_row_order():
    a = [Record(text="one", label="x"), Record(text="two", label="y")]
    assert diff.diff_records(a, list(reversed(a)))["unchanged"] == 2


# ---- CLI --------------------------------------------------------------------
def test_cli_card_and_agreement_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"id": str(i), "text": f"sample {i} text", "label": "a" if i % 2 else "b"})
                              for i in range(4)), encoding="utf-8")
    assert main(["data", "card", str(data), "--name", "d", "--source", "x", "--license", "MIT",
                 "-o", str(tmp_path / "card")]) == 0
    assert (tmp_path / "card" / "card.md").exists()
    ann = tmp_path / "ann.csv"
    ann.write_text("item_id,annotator,label\n1,a,pos\n1,b,pos\n2,a,neg\n2,b,pos\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["label", "agreement", str(ann)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["items"] == 2 and res["cohen_kappa"] == pytest.approx(0.0)


def test_cli_dedupe_stream_writes_new_file_and_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"id": str(i), "text": LONG, "label": "a"}) for i in range(3)), encoding="utf-8")
    out = tmp_path / "clean.jsonl"
    assert main(["data", "dedupe-stream", str(data), "-o", str(out), "--report", str(tmp_path / "r.json")]) == 0
    assert len(out.read_text().splitlines()) == 1
    assert len(data.read_text().splitlines()) == 3


def test_dataset_store_save_checkout_and_verify(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "v1.jsonl"
    src.write_text('{"id": "1", "text": "hello", "label": "a"}\n', encoding="utf-8")
    assert main(["dataset", "save", "reviews", str(src), "--source", "export-1"]) == 0
    digest = json.loads(capsys.readouterr().out)["hash"]
    assert main(["dataset", "verify", "reviews", digest]) == 0
    out = tmp_path / "back.jsonl"
    assert main(["dataset", "checkout", "reviews", digest, "-o", str(out)]) == 0
    assert json.loads(out.read_text().splitlines()[0])["text"] == "hello"
    assert main(["dataset", "checkout", "reviews", "0" * 64, "-o", str(tmp_path / "x.jsonl")]) != 0

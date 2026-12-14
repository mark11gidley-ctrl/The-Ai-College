import json
import mailbox
import random
from email.message import EmailMessage

import pytest

from aistudio.cli import main
from aistudio.realproject import (
    MajorityBaseline, NaiveBayesBaseline, ProjectError, add_label_to_project, experiment, import_examples,
    in_test, init_project, label_loop, labeled, open_project, records, set_label, split_holdout, status, to_label,
)
from aistudio.data.schema import Record

WORDS = {
    "billing": ["invoice", "charge", "refund", "payment", "card", "billed", "price", "receipt"],
    "shipping": ["parcel", "delivery", "courier", "tracking", "arrived", "shipped", "late", "address"],
    "account": ["password", "login", "username", "locked", "email", "reset", "profile", "signin"],
}
FILLER = ["please", "help", "today", "order", "thanks", "question", "about", "my", "the", "soon"]


def fake_texts(label, n, seed):
    rng = random.Random(f"{label}-{seed}")
    out = []
    for i in range(n):
        words = rng.sample(WORDS[label], 3) + rng.sample(FILLER, 4) + [f"ref{seed}x{i}"]
        rng.shuffle(words)
        out.append(" ".join(words))
    return out


def make_project(tmp_path, n_per_label=40):
    p = init_project(tmp_path / "proj", "support", list(WORDS), task="route support mail")
    src = tmp_path / "labelled.csv"
    rows = ["text,label"] + [f"{t},{l}" for l in WORDS for t in fake_texts(l, n_per_label, 1)]
    src.write_text("\n".join(rows) + "\n")
    res = import_examples(p, src, label_col="label")
    assert res["labelled"] == n_per_label * 3
    return p


def test_init_refuses_one_label_and_a_second_init(tmp_path):
    with pytest.raises(ProjectError, match="two labels"):
        init_project(tmp_path / "a", "a", ["only"])
    init_project(tmp_path / "b", "b", ["x", "y"])
    with pytest.raises(ProjectError, match="already has a project"):
        init_project(tmp_path / "b", "b", ["x", "y"])


def test_import_lines_redacts_pii_and_skips_duplicates(tmp_path):
    p = init_project(tmp_path / "p", "p", ["a", "b"])
    src = tmp_path / "notes.txt"
    src.write_text("mail me at bob@example.com please\nsame line\nsame line\n\n")
    res = import_examples(p, src)
    assert res["to_pool"] == 2 and res["duplicates_skipped"] == 1
    assert res["pii_redacted"].get("email") == 1
    texts = [r["text"] for r in to_label(p, 10)]
    assert all("bob@example.com" not in t for t in texts)
    again = import_examples(p, src)
    assert again["to_pool"] == 0 and again["duplicates_skipped"] == 3


def test_import_keep_pii_leaves_text_alone(tmp_path):
    p = init_project(tmp_path / "p", "p", ["a", "b"])
    src = tmp_path / "n.txt"
    src.write_text("write to bob@example.com\n")
    import_examples(p, src, redact_pii=False)
    assert "bob@example.com" in to_label(p, 1)[0]["text"]


def test_import_mbox_takes_subject_and_body_and_drops_quotes(tmp_path):
    box_path = tmp_path / "mail.mbox"
    box = mailbox.mbox(str(box_path))
    msg = EmailMessage()
    msg["Subject"] = "Refund for order"
    msg["From"] = "a@example.org"
    msg.set_content("I was charged twice.\n> older quoted reply\nThanks")
    box.add(msg)
    box.close()
    p = init_project(tmp_path / "p", "p", ["billing", "other"])
    res = import_examples(p, box_path)
    assert res["kind"] == "mbox" and res["to_pool"] == 1
    text = to_label(p, 1)[0]["text"]
    assert text.startswith("Refund for order") and "charged twice" in text and "older quoted" not in text


def test_import_folder_labels_by_subfolder(tmp_path):
    src = tmp_path / "docs"
    (src / "billing").mkdir(parents=True)
    (src / "billing" / "1.txt").write_text("refund my card please")
    (src / "loose.md").write_text("no label here")
    p = init_project(tmp_path / "p", "p", ["billing", "shipping"])
    res = import_examples(p, src)
    assert res == {**res, "kind": "folder", "to_pool": 1, "labelled": 1}


def test_import_refuses_unknown_labels(tmp_path):
    p = init_project(tmp_path / "p", "p", ["a", "b"])
    src = tmp_path / "t.csv"
    src.write_text("text,label\nhello there,zzz\n")
    with pytest.raises(ProjectError, match="not in the project: zzz"):
        import_examples(p, src, label_col="label")


def test_label_loop_saves_skips_and_quits(tmp_path):
    p = init_project(tmp_path / "p", "p", ["yes", "no"])
    src = tmp_path / "x.txt"
    src.write_text("one\ntwo\nthree\nfour\n")
    import_examples(p, src)
    answers = iter(["1", "maybe", "no", "s", "q"])
    said = []
    n = label_loop(p, ask=lambda _: next(answers), say=said.append)
    assert n == 2
    assert sorted(r["label"] for r in labeled(p).values()) == ["no", "yes"]
    assert any("not a label" in s for s in said)
    assert [r["text"] for r in to_label(p, 10)] == ["four"]  # three was skipped


def test_relabel_appends_and_newest_wins(tmp_path):
    p = init_project(tmp_path / "p", "p", ["a", "b"])
    (tmp_path / "x.txt").write_text("hello world\n")
    import_examples(p, tmp_path / "x.txt")
    rid = to_label(p, 1)[0]["id"]
    set_label(p, rid, "a")
    set_label(p, rid, "b")
    assert labeled(p)[rid]["label"] == "b"
    assert len(p.labeled_path.read_text().splitlines()) == 2  # nothing edited in place
    with pytest.raises(ProjectError, match="not one of"):
        set_label(p, rid, "c")


def test_status_warns_until_each_label_has_enough(tmp_path):
    p = init_project(tmp_path / "p", "p", ["a", "b"], goal=10)
    st = status(p)
    assert not st["ready_for_experiment"] and st["labelled"] == 0
    add_label_to_project(p, "c")
    assert open_project(p.root).labels == ["a", "b", "c"]


def test_holdout_is_stable_when_data_grows(tmp_path):
    p = make_project(tmp_path, 30)
    _, test1, info1 = split_holdout(p, records(p))
    assert info1["test_size"] == len(test1) > 0
    src = tmp_path / "more.csv"
    src.write_text("text,label\n" + "\n".join(f"{t},billing" for t in fake_texts("billing", 20, 9)) + "\n")
    import_examples(p, src, label_col="label")
    _, test2, _ = split_holdout(p, records(p))
    assert {r.id for r in test1} <= {r.id for r in test2}
    # the rule is a pure function of the id
    assert all(in_test(str(r.id), p.test_share) for r in test2)


def test_holdout_refuses_a_changed_test_share(tmp_path):
    p = make_project(tmp_path, 20)
    split_holdout(p, records(p))
    p.test_share = 0.3
    with pytest.raises(ProjectError, match="test share changed"):
        split_holdout(p, records(p))


def test_baselines():
    recs = [Record(text="refund my card", label="billing"), Record(text="refund invoice", label="billing"),
            Record(text="parcel late", label="shipping")]
    assert MajorityBaseline().fit(recs).predict(recs[:1]) == ["billing"]
    nb = NaiveBayesBaseline().fit(recs)
    assert nb.predict([Record(text="where is my parcel", label="?")]) == ["shipping"]


def test_experiment_end_to_end_writes_report_and_counts_looks(tmp_path):
    p = make_project(tmp_path, 40)
    s = experiment(p, profiles=["baseline-fast", "low-memory"], seeds=[0, 1, 2], out_dir=tmp_path / "exp1")
    assert s["data_kind"] == "real"
    assert set(s["test"]) == {"model", "naive_bayes", "majority"}
    assert s["test"]["model"]["accuracy"] > s["test"]["majority"]["accuracy"]
    assert s["holdout"]["looks_including_this_one"] == 1
    assert len(s["validation"]["runs"]) == 6
    report = (tmp_path / "exp1" / "report.md").read_text()
    assert "real" in report and "Naive Bayes baseline" in report and "looked at 1 time" in report
    assert (tmp_path / "exp1" / "best_run" / "result.json").exists()
    s2 = experiment(p, profiles=["baseline-fast"], seeds=[0, 1, 2], out_dir=tmp_path / "exp2", keep_best=False)
    assert s2["holdout"]["looks_including_this_one"] == 2


def test_experiment_refuses_too_few_seeds_and_too_little_data(tmp_path):
    p = make_project(tmp_path, 40)
    with pytest.raises(ProjectError, match="3 seeds"):
        experiment(p, seeds=[0])
    q = init_project(tmp_path / "small", "s", ["a", "b"])
    with pytest.raises(ProjectError, match="not enough labels"):
        experiment(q)


def test_experiment_refuses_conflicting_labels(tmp_path):
    p = make_project(tmp_path, 20)
    first = records(p)[0]
    other = next(l for l in WORDS if l != first.label)
    # a hand-edited labels file can hold the same text twice under different ids
    with p.labeled_path.open("a") as fh:
        fh.write(json.dumps({"id": "hand-edit", "text": first.text, "label": other}) + "\n")
    with pytest.raises(ProjectError, match="same text with different labels"):
        experiment(p, profiles=["baseline-fast"])


def test_cli_project_flow(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the permission gate keeps its audit log under the working folder
    d = tmp_path / "cli"
    assert main(["project", "init", str(d), "--labels", "billing,shipping,account"]) == 0
    src = tmp_path / "l.csv"
    src.write_text("text,label\n" + "\n".join(f"{t},{l}" for l in WORDS for t in fake_texts(l, 25, 3)) + "\n")
    assert main(["project", "import", str(d), str(src), "--label-col", "label"]) == 0
    capsys.readouterr()
    assert main(["project", "status", str(d), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)["output"]  # --json wraps output in the shared envelope
    assert st["labelled"] == 75 and st["ready_for_experiment"]
    out = tmp_path / "export.jsonl"
    assert main(["project", "export", str(d), "-o", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 75
    assert main(["project", "experiment", str(d), "--profiles", "baseline-fast"]) == 0
    assert "locked test set" in capsys.readouterr().out

"""Workstream 1 (core): model-family registry, embedding-bag family, multi-label classification with
per-label thresholds and hierarchy, and Platt and isotonic calibration. Torch, sentence-embedding and
ONNX paths are not in this set; they need extras that are not installed here."""
import json

import numpy as np
import pytest

from aistudio import calibration, families, multilabel
from aistudio.cli import main
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.presets import demo_records, get_preset
from aistudio.train import train


@pytest.fixture(scope="module")
def sentiment(tmp_path_factory):
    d = tmp_path_factory.mktemp("ws1")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 90)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="ws1", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 12})
    lr_run = d / "logreg"
    train(cfg, splits, lr_run, data_hash="ws1")
    eb_run = d / "embedbag"
    families.train_embedbag(eb_run, [r.text for r in recs], [r.label for r in recs], epochs=30)
    return {"recs": recs, "logreg": lr_run, "embedbag": eb_run}


# ---- registry -------------------------------------------------------------------
def test_registry_lists_families():
    assert families.family_names() == ["logreg", "embedbag", "tinyformer", "embedhead"]


def test_run_without_family_file_is_logreg(sentiment):
    assert families.family_of(sentiment["logreg"]) == "logreg"
    assert families.family_of(sentiment["embedbag"]) == "embedbag"


def test_unknown_family_is_refused(tmp_path):
    (tmp_path / "family.json").write_text(json.dumps({"family": "mystery"}))
    with pytest.raises(ValueError):
        families.predict_probs(tmp_path, ["x"])


def test_both_families_return_probabilities_over_their_labels(sentiment):
    texts = ["great excellent love", "broken terrible awful"]
    for name in ("logreg", "embedbag"):
        probs, labels = families.predict_probs(sentiment[name], texts)
        assert probs.shape == (2, len(labels))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


# ---- embedding bag ----------------------------------------------------------------
def test_embedbag_learns_the_demo_data(sentiment):
    recs = sentiment["recs"]
    probs, labels = families.predict_probs(sentiment["embedbag"], [r.text for r in recs])
    acc = np.mean([labels[int(i)] == r.label for i, r in zip(probs.argmax(axis=1), recs)])
    assert acc > 0.8


def test_embedbag_round_trip_is_exact(sentiment):
    model, labels, meta = families.load_embedbag(sentiment["embedbag"])
    ex = families.featurize_all(["great love"], meta["n_max"], meta["n_features"])
    p1 = model.probs(ex)
    p2, _ = families.predict_probs(sentiment["embedbag"], ["great love"])
    assert np.allclose(p1, p2)


def test_embedbag_gradient_step_reduces_loss():
    recs = [Record(text="good good", label="a"), Record(text="bad bad", label="b")]
    ex = families.featurize_all([r.text for r in recs], 2, 2 ** 10)
    y = np.array([0, 1])
    m = families.EmbedBag(2 ** 10, 2, dim=8, seed=1)
    first = m.train_epoch(ex, y, 0.5)
    for _ in range(20):
        last = m.train_epoch(ex, y, 0.5)
    assert last < first


def test_empty_text_gives_a_valid_distribution(sentiment):
    probs, labels = families.predict_probs(sentiment["embedbag"], [""])
    assert probs.shape == (1, len(labels))


# ---- multi-label --------------------------------------------------------------------
def _ml_data(n=120, seed=0):
    rng = np.random.RandomState(seed)
    food = ["pizza", "pasta", "cheese", "dinner"]
    sport = ["football", "goal", "match", "referee"]
    texts, labels = [], []
    for _ in range(n):
        f, s = rng.rand() < 0.5, rng.rand() < 0.5
        words = []
        if f:
            words += list(rng.choice(food, 2))
        if s:
            words += list(rng.choice(sport, 2))
        if not words:
            words = ["hello", "there"]
        texts.append(" ".join(words))
        labels.append(([ "food"] if f else []) + (["sport"] if s else []))
    return texts, labels


def test_multilabel_learns_co_occurring_labels(tmp_path):
    tx, ly = _ml_data(160, seed=1)
    vx, vy = _ml_data(60, seed=2)
    run = multilabel.train_multilabel(tmp_path / "ml", tx, ly, vx, vy, epochs=15)
    out = multilabel.predict_multilabel(run, ["pizza cheese", "football goal", "pizza football"])
    assert "food" in out[0]["labels"] and "sport" not in out[0]["labels"]
    assert "sport" in out[1]["labels"] and "food" not in out[1]["labels"]
    assert set(out[2]["labels"]) == {"food", "sport"}


def test_per_label_thresholds_are_stored_for_every_label(tmp_path):
    tx, ly = _ml_data(80, seed=3)
    run = multilabel.train_multilabel(tmp_path / "ml", tx, ly, tx, ly, epochs=5)
    meta = json.loads((run / "family.json").read_text())
    assert set(meta["thresholds"]) == {"food", "sport"}
    assert all(0 < t < 1 for t in meta["thresholds"].values())


def test_tuned_threshold_separates_perfectly_separable_scores():
    probs = np.array([[0.9], [0.8], [0.2], [0.1]])
    Y = np.array([[1], [1], [0], [0]])
    (t,) = multilabel.tune_thresholds(probs, Y)
    assert 0.2 < t <= 0.8


def test_hierarchy_drops_orphan_children():
    assert multilabel.enforce_hierarchy({"animal/dog"}) == set()
    assert multilabel.enforce_hierarchy({"animal", "animal/dog"}) == {"animal", "animal/dog"}
    assert multilabel.enforce_hierarchy({"animal", "plant"}) == {"animal", "plant"}


def test_encode_labels_matches_order():
    Y = multilabel.encode_labels([["b"], ["a", "b"], []], ["a", "b"])
    assert Y.tolist() == [[0, 1], [1, 1], [0, 0]]


# ---- calibration --------------------------------------------------------------------
def _overconfident(n=400, seed=0):
    rng = np.random.RandomState(seed)
    conf = np.full(n, 0.95)
    correct = (rng.rand(n) < 0.6).astype(float)
    return conf, correct


def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.array([0.8] * 10)
    correct = np.array([1.0] * 8 + [0.0] * 2)
    assert calibration.ece(conf, correct) == pytest.approx(0.0, abs=1e-9)


def test_isotonic_fixes_overconfidence():
    conf, correct = _overconfident()
    before = calibration.ece(conf, correct)
    sc = calibration.IsotonicScaler().fit(conf, correct)
    after = calibration.ece(sc.predict(conf), correct)
    assert before > 0.3 and after < 0.05


def test_platt_fixes_overconfidence():
    conf, correct = _overconfident(seed=3)
    sc = calibration.PlattScaler().fit(conf, correct)
    assert calibration.ece(sc.predict(conf), correct) < calibration.ece(conf, correct) / 2


def test_isotonic_output_is_monotone():
    rng = np.random.RandomState(4)
    conf = rng.rand(200)
    correct = (rng.rand(200) < conf).astype(float)
    sc = calibration.IsotonicScaler().fit(conf, correct)
    grid = np.linspace(0, 1, 50)
    out = sc.predict(grid)
    assert np.all(np.diff(out) >= -1e-12)


def test_reliability_counts_add_up_and_markdown_renders():
    conf = np.array([0.05, 0.55, 0.95, 0.97])
    correct = np.array([0, 1, 1, 0])
    rows = calibration.reliability_table(conf, correct)
    assert sum(r["count"] for r in rows) == 4
    assert "| Bin |" in calibration.reliability_markdown(rows)


# ---- CLI --------------------------------------------------------------------------------
def test_cli_family_train_predict_and_list(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    recs = demo_records(get_preset("sentiment"), 60)
    data.write_text("\n".join(json.dumps({"id": r["id"], "text": r["text"], "label": r["label"]}) for r in recs),
                    encoding="utf-8")
    assert main(["family", "list"]) == 0
    assert "embedbag" in capsys.readouterr().out
    assert main(["family", "train-embedbag", str(tmp_path / "r"), str(data), "--epochs", "10"]) == 0
    capsys.readouterr()
    assert main(["family", "predict", str(tmp_path / "r"), "great", "broken"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 2 and "probability" in out[0]


def test_cli_calibration_fit_then_apply(sentiment, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps({"id": r.id, "text": r.text, "label": r.label})
                              for r in sentiment["recs"]), encoding="utf-8")
    assert main(["calibration", "fit", str(sentiment["embedbag"]), str(data), "--method", "isotonic",
                 "-o", str(tmp_path / "s.json")]) == 0
    capsys.readouterr()
    assert main(["calibration", "apply", str(sentiment["embedbag"]), str(data), "--scaler", str(tmp_path / "s.json")]) == 0
    res = json.loads(capsys.readouterr().out)
    assert "ece_before" in res and "ece_after" in res


def test_cli_bench_reports_both_families(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.jsonl"
    recs = demo_records(get_preset("sentiment"), 90)
    data.write_text("\n".join(json.dumps({"id": r["id"], "text": r["text"], "label": r["label"]}) for r in recs),
                    encoding="utf-8")
    assert main(["family", "bench", str(data), "--epochs", "5"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert set(res["test_accuracy"]) == {"logreg", "embedbag"}

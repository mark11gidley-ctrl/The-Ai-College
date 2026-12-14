"""Workstream 4: explanations, drift monitoring, error export, prediction logging."""
import json

import numpy as np
import pytest

from aistudio import explain, monitor
from aistudio.cli import main
from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.inference import predict_texts
from aistudio.presets import demo_records, get_preset
from aistudio.train import train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("ws4")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 90)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="ws4", train={"epochs": 3, "batch_size": 8, "n_features": 2 ** 12})
    train(cfg, splits, d / "run", data_hash="ws4")
    return d / "run", recs


# ---- explanations -----------------------------------------------------------
def test_explanation_agrees_with_the_model(run):
    run_dir, _ = run
    text = "great excellent love this product"
    out = explain.explain_text(run_dir, text)
    assert out["predicted"] == predict_texts(run_dir, [text], threshold=0.0)[0]["predicted"]
    assert abs(out["logit_check"]) < 1e-5


def test_contributions_name_the_ngrams_in_the_text(run):
    run_dir, _ = run
    out = explain.explain_text(run_dir, "great excellent love this product", top=50)
    names = {g for r in out["supporting"] + out["opposing"] for g in r["ngrams"]}
    assert "great" in names or "excellent" in names or "love" in names
    assert all(r["ngrams"] for r in out["supporting"]), "every feature in the text maps back to its n-grams"


def test_empty_text_gives_bias_only(run):
    run_dir, _ = run
    out = explain.explain_text(run_dir, "")
    assert out["features_in_text"] == 0 and out["supporting"] == [] and out["opposing"] == []


def test_global_importance_is_per_class_and_names_with_corpus(run):
    run_dir, recs = run
    unnamed = explain.global_importance(run_dir, top=5)
    assert unnamed["named"] is False
    assert all(len(v) == 5 for v in unnamed["per_class"].values())
    named = explain.global_importance(run_dir, top=5, corpus=[r.text for r in recs])
    assert named["named"] is True
    assert any(item["ngrams"] for v in named["per_class"].values() for item in v)


def test_error_rows_summary_and_export(run, tmp_path):
    run_dir, recs = run
    rows = explain.error_rows(run_dir, recs[:30])
    assert len(rows) == 30 and all({"predicted", "correct", "probability"} <= set(r) for r in rows)
    summ = explain.error_summary(rows)
    assert summ["total"] == 30 and summ["wrong"] == sum(not r["correct"] for r in rows)
    out = tmp_path / "errors.jsonl"
    written = explain.write_error_export(rows, out, only_wrong=True)
    assert written == summ["wrong"]
    assert len(out.read_text().splitlines()) == written


# ---- statistics -------------------------------------------------------------
def test_psi_is_zero_for_same_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert monitor.psi(a, a) == pytest.approx(0, abs=1e-3)
    assert monitor.psi(a, rng.normal(3, 1, 2000)) > monitor.PSI_SIGNIFICANT


def test_ks_bounds():
    assert monitor.ks_statistic(np.arange(10), np.arange(10)) == 0
    assert monitor.ks_statistic(np.zeros(10), np.ones(10) * 5) == 1


def test_categorical_psi_detects_label_shift():
    from collections import Counter
    same = Counter({"a": 50, "b": 50})
    assert monitor.psi_categorical(same, same) == pytest.approx(0, abs=1e-9)
    assert monitor.psi_categorical(same, Counter({"a": 99, "b": 1})) > monitor.PSI_SIGNIFICANT


def test_verdict_thresholds():
    assert monitor.verdict(0.05) == "stable"
    assert monitor.verdict(0.15) == "moderate"
    assert monitor.verdict(0.4) == "significant"
    assert monitor.verdict(float("nan")) == "insufficient"


# ---- drift ------------------------------------------------------------------
def test_reference_needs_enough_texts(run):
    run_dir, _ = run
    with pytest.raises(ValueError):
        monitor.build_reference(run_dir, ["short"] * 5)


def test_drift_is_stable_on_the_reference_data_and_flags_shift(run, tmp_path):
    import shutil
    run_dir, recs = run
    work = tmp_path / "run"
    shutil.copytree(run_dir, work)
    texts = [r.text for r in recs]
    monitor.build_reference(work, texts)
    same = monitor.drift_report(work, texts)
    assert same["status"] == "ok" and same["alerts"] == []
    assert same["alerts_sent"] is False
    shifted = [t + " " + "filler word " * 200 for t in texts]
    rep = monitor.drift_report(work, shifted)
    assert rep["checks"]["input_length"]["verdict"] == "significant"
    assert any("input_length" in a for a in rep["alerts"])


def test_drift_refuses_small_samples_and_missing_reference(run, tmp_path):
    import shutil
    run_dir, recs = run
    with pytest.raises(FileNotFoundError):
        monitor.drift_report(tmp_path, ["x"] * 40)
    work = tmp_path / "run"
    shutil.copytree(run_dir, work)
    monitor.build_reference(work, [r.text for r in recs])
    assert monitor.drift_report(work, ["x"] * 5)["status"] == "insufficient"


# ---- prediction log ----------------------------------------------------------
RESULT = {"predicted": "positive", "probability": 0.91, "unknown": False}


def test_logging_is_off_by_default(tmp_path):
    log = tmp_path / "pred.jsonl"
    assert monitor.log_prediction(log, "hello there", RESULT) is False
    assert not log.exists()


def test_default_log_stores_hash_not_text(tmp_path):
    log = tmp_path / "pred.jsonl"
    assert monitor.log_prediction(log, "mail me at a@b.com 12345678", RESULT, rate=1.0, now=1000.0)
    entry = json.loads(log.read_text())
    assert "text" not in entry and len(entry["text_sha256"]) == 64 and entry["chars"] > 0


def test_stored_text_is_redacted(tmp_path):
    log = tmp_path / "pred.jsonl"
    monitor.log_prediction(log, "mail a@b.com ref 12345678", RESULT, rate=1.0, store_text=True, now=1000.0)
    stored = json.loads(log.read_text())["text"]
    assert "a@b.com" not in stored and "12345678" not in stored and "[email]" in stored


def test_sampling_is_deterministic_and_proportional():
    texts = [f"sample text {i}" for i in range(2000)]
    first = [monitor.sampled(t, 0.25) for t in texts]
    assert first == [monitor.sampled(t, 0.25) for t in texts]
    assert 0.18 < sum(first) / len(texts) < 0.32


def test_prune_removes_only_old_lines(tmp_path):
    log = tmp_path / "pred.jsonl"
    monitor.log_prediction(log, "old one", RESULT, rate=1.0, now=0.0)
    monitor.log_prediction(log, "new one", RESULT, rate=1.0, now=10 * 86400.0)
    removed = monitor.prune(log, days=5, now=11 * 86400.0)
    assert removed == 1 and len(log.read_text().splitlines()) == 1


# ---- CLI --------------------------------------------------------------------
def test_cli_explain_and_monitor_round_trip(run, tmp_path, monkeypatch, capsys):
    run_dir, recs = run
    monkeypatch.chdir(tmp_path)
    assert main(["explain", "text", str(run_dir), "great love"]) == 0
    assert "predicted" in json.loads(capsys.readouterr().out)
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps({"id": r.id, "text": r.text, "label": r.label}) for r in recs), encoding="utf-8")
    assert main(["monitor", "reference", str(run_dir), str(data)]) == 0
    capsys.readouterr()
    assert main(["monitor", "drift", str(run_dir), str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    assert main(["explain", "errors", str(run_dir), str(data), "-o", str(tmp_path / "e.jsonl")]) == 0
    assert (tmp_path / "e.jsonl").exists()


def test_identical_data_against_its_own_reference_raises_no_alert(tmp_path, monkeypatch):
    """Regression: the reference is rounded to 6 places, so unrounded live values made identical data
    look shifted (KS 0.5) for near-certain models."""
    from aistudio.config import default_config
    from aistudio.data import stratified_split
    from aistudio.monitor import build_reference, drift_report
    from aistudio.train import train
    from tests.test_train import toy_records
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    splits = stratified_split(toy_records(20), val=0.2, test=0.2, seed=0)
    cfg = default_config(name="d", train=dict(epochs=6, batch_size=4, lr=0.5, n_features=2**11, seed=1))
    run = tmp_path / "run"
    train(cfg, splits, run, data_hash="d", resume=False)
    texts = [r.text for r in toy_records(20)]
    build_reference(run, texts)
    rep = drift_report(run, texts)
    assert rep["alerts"] == []
    assert rep["checks"]["confidence"]["ks"] == 0.0

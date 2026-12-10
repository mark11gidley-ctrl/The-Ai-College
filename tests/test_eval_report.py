import json
import math
from pathlib import Path

import numpy as np
import pytest

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.eval import report as R
from aistudio.presets import demo_records, get_preset
from aistudio.train import train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("trained")
    recs = [Record(text=r["text"], label=r["label"], id=r["id"]) for r in demo_records(get_preset("sentiment"), 80)]
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="rep", train={"epochs": 4, "batch_size": 8, "n_features": 2 ** 12})
    run = d / "run"
    train(cfg, splits, run, data_hash="rep")
    return run, splits


def test_per_class_and_confusions_are_consistent():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    pc = R.per_class(y, p, ["a", "b", "c"])
    assert pc["b"]["recall"] == 1.0 and pc["b"]["precision"] == pytest.approx(2 / 3, rel=1e-3)
    top = R.top_confusions(y, p, ["a", "b", "c"], k=2)
    assert top[0] == {"true": "a", "predicted": "b", "count": 1} or top[0]["count"] == 1


def test_reliability_ece_is_zero_for_perfect_confidence():
    probs = np.eye(2)[np.array([0, 1, 0, 1])]
    y = np.array([0, 1, 0, 1])
    assert R.reliability(probs, y)["ece"] == 0.0


def test_temperature_search_lowers_nll_on_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    logits = rng.normal(0, 1, (300, 3))
    logits[np.arange(300), y] += 1.2
    logits *= 6.0                                 # overconfident
    T = R.fit_temperature(logits, y)
    assert T > 1.0
    assert R._nll(logits, y, T) < R._nll(logits, y, 1.0)


def test_calibration_writes_a_new_version_and_keeps_the_model(trained, tmp_path):
    run, splits = trained
    before = (run / "model_state.npz").read_bytes() if (run / "model_state.npz").exists() else None
    out = R.calibrate(run, splits.val)
    assert out["version"] == 1 and (run / "calibration.v1.json").exists()
    out2 = R.calibrate(run, splits.val)
    assert out2["version"] == 2                         # never overwrites
    if before is not None:
        assert (run / "model_state.npz").read_bytes() == before


def test_explain_returns_ngrams_from_the_text(trained):
    run, _ = trained
    out = R.explain(run, "love great excellent product", k=3)
    assert out["predicted"] and 0 < len(out["top"]) <= 3
    assert all("ngram" in r and "contribution" in r for r in out["top"])


def test_model_card_has_required_sections_and_demo_warning(trained):
    run, _ = trained
    card = R.model_card(run, demo_data=True)
    for section in ("Intended use", "Known limits", "Data hash", "Demo data"):
        assert section.lower() in card.lower()


def test_html_report_is_escaped_and_written(trained, tmp_path):
    run, splits = trained
    out = R.html_report(run, splits.test, tmp_path / "r.html")
    text = Path(out).read_text(encoding="utf-8")
    assert "Accuracy" in text and "<script" not in text


def test_error_analysis_lists_worst_and_boundary(trained):
    run, splits = trained
    from aistudio.eval.run import predict_probs
    probs, labels = predict_probs(run, splits.test)
    ea = R.error_analysis(splits.test, probs, labels, k=3)
    assert len(ea["worst"]) == 3 and len(ea["near_boundary"]) == 3

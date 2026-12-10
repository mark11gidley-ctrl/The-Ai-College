import numpy as np

from aistudio.config import default_config
from aistudio.data import stratified_split
from aistudio.eval import advanced as A
from aistudio.train import train
from tests.test_train import toy_records


def test_paired_bootstrap_identical_predictions_is_not_significant():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    res = A.paired_bootstrap(y, y, y, n_resamples=500)
    assert res["accuracy_diff"] == 0.0
    assert res["significant_at_0.05"] is False


def test_paired_bootstrap_detects_a_clear_difference():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 3, 400)
    good = y.copy()
    bad = (y + 1) % 3
    res = A.paired_bootstrap(y, good, bad, n_resamples=800)
    assert res["accuracy_diff"] == 1.0
    assert res["significant_at_0.05"] is True
    assert res["ci95"][0] > 0


def test_slice_metrics_by_length_bucket():
    from aistudio.data import Record
    recs = [Record("short one", "a"), Record(" ".join(["word"] * 30), "a")]
    y = np.array([0, 0])
    pred = np.array([0, 1])
    out = A.slice_metrics(recs, y, pred, lambda r: A.length_bucket(r.text))
    assert out["short (<5 words)"]["accuracy"] == 1.0
    assert out["long (>20 words)"]["accuracy"] == 0.0


def _trained(tmp_path, monkeypatch, name, seed):
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    recs = toy_records(20)
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name=name, train=dict(epochs=4, batch_size=4, lr=0.3, n_features=2**11,
                                               seed=seed, patience=10))
    run = tmp_path / name
    train(cfg, splits, run, data_hash=name, resume=False)
    return run, splits


def test_compare_calibration_and_markdown_report(tmp_path, monkeypatch):
    run_a, splits = _trained(tmp_path, monkeypatch, "a", 1)
    run_b, _ = _trained(tmp_path, monkeypatch, "b", 2)
    res = A.compare_runs(run_a, run_b, splits.test, n_resamples=200)
    assert res["scored_examples"] == len(splits.test)
    cal = A.calibration_comparison(run_a, splits.val, splits.test)
    assert cal["temperature"] > 0 and "before" in cal and "after" in cal
    out = A.markdown_report(run_a, splits.test, tmp_path / "report.md", val=splits.val)
    text = out.read_text()
    assert "Per-class metrics" in text and "Calibration" in text

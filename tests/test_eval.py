import json

import numpy as np
import pytest

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.eval import accuracy, confusion_matrix, evaluate_run, macro_f1, perplexity, suite_hash
from aistudio.train import train


def test_accuracy_and_confusion():
    y = np.array([0, 1, 2, 2])
    p = np.array([0, 1, 1, 2])
    assert accuracy(y, p) == 0.75
    cm = confusion_matrix(y, p, 3)
    assert cm[2, 1] == 1 and cm.trace() == 3


def test_macro_f1_hand_computed():
    # class 0: tp=1 fp=0 fn=1 -> F1=2/3 ; class 1: tp=1 fp=1 fn=0 -> F1=2/3
    y = np.array([0, 0, 1])
    p = np.array([0, 1, 1])
    assert macro_f1(y, p, 2) == pytest.approx(2 / 3)


def test_macro_f1_penalises_ignoring_a_rare_class():
    y = np.array([0] * 9 + [1])
    always_zero = np.zeros(10, dtype=int)
    assert accuracy(y, always_zero) == 0.9
    assert macro_f1(y, always_zero, 2) < 0.5  # accuracy looks good, macro-F1 exposes it


def test_perplexity_is_exp_of_mean_nll():
    assert perplexity(0.0) == 1.0
    assert perplexity(np.log(4)) == pytest.approx(4.0)


def _toy():
    out = []
    for i in range(12):
        out.append(Record(text=f"where is my parcel tracking {i}", label="tracking", id=f"t{i}"))
        out.append(Record(text=f"return this jacket for refund {i}", label="returns", id=f"r{i}"))
    return out


def test_evaluate_run_metrics_and_cache(tmp_path):
    recs = _toy()
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="e", train={"epochs": 5, "batch_size": 4, "lr": 0.2,
                                          "n_features": 2 ** 12, "seed": 1})
    train(cfg, splits, tmp_path / "run", data_hash="x")
    first = evaluate_run(tmp_path / "run", splits.test)
    assert first["cached"] is False and first["n"] == len(splits.test)
    assert first["metrics"]["accuracy"] >= 0.99
    again = evaluate_run(tmp_path / "run", splits.test)
    assert again["cached"] is True
    # a different suite must not reuse the cached result
    other = evaluate_run(tmp_path / "run", splits.test[:2])
    assert other["cached"] is False and other["n"] == 2


def test_unknown_labels_are_counted_not_guessed(tmp_path):
    recs = _toy()
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    cfg = default_config(name="e", train={"epochs": 2, "batch_size": 4, "lr": 0.2,
                                          "n_features": 2 ** 12, "seed": 1})
    train(cfg, splits, tmp_path / "run", data_hash="x")
    extra = splits.test + [Record(text="something new", label="unseen")]
    res = evaluate_run(tmp_path / "run", extra, use_cache=False)
    assert res["skipped_unknown_label"] == 1 and res["n"] == len(splits.test)


def test_suite_hash_is_order_independent():
    a = [Record(text="x", label="a", id="1"), Record(text="y", label="b", id="2")]
    assert suite_hash(a) == suite_hash(list(reversed(a)))

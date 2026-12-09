import json

import numpy as np
import pytest

from aistudio.config import RunConfig, default_config
from aistudio.data import Record, stratified_split
from aistudio.train import (
    CheckpointError, SimulatedCrash, SpikeDetector, TrainingPaused, lr_at, lr_finder, train,
)
from aistudio.train import loop as loop_mod
from aistudio.train.model import featurize


def toy_records(n=12):
    out = []
    for i in range(n):
        out.append(Record(text=f"where is my parcel tracking number {i} please", label="tracking"))
        out.append(Record(text=f"I want to return this jacket for a refund {i}", label="returns"))
        out.append(Record(text=f"what time are you open on saturday {i}", label="hours"))
    return out


def make_splits(seed=0):
    return stratified_split(toy_records(), val=0.2, test=0.2, seed=seed)


def cfg(**train_over):
    base = dict(epochs=4, batch_size=4, lr=0.2, grad_accum=2, checkpoint_every_steps=2,
                keep_top_k=2, patience=5, n_features=2 ** 12, seed=3, scheduler="cosine",
                warmup_steps=2, grad_clip=1.0, weight_decay=1e-4)
    base.update(train_over)
    return default_config(name="toy", train=base)


def weights(run_dir):
    z = np.load(run_dir / "model_state.npz")
    return z["W"].copy(), z["b"].copy()


# ---- schedules & spikes ---------------------------------------------
def test_schedules_warm_up_then_decay():
    assert lr_at(0, 100, 1.0, 10, "cosine") == pytest.approx(0.1)
    assert lr_at(9, 100, 1.0, 10, "cosine") == pytest.approx(1.0)
    assert lr_at(55, 100, 1.0, 10, "linear") < lr_at(20, 100, 1.0, 10, "linear")
    assert lr_at(100, 100, 1.0, 10, "cosine") == pytest.approx(0.0, abs=1e-9)
    assert lr_at(50, 100, 0.3, 0, "constant") == 0.3


def test_spike_detector_flags_jumps_and_nonfinite():
    d = SpikeDetector(factor=3.0, warmup=2)
    for s in range(6):
        assert d.check(s, 1.0, 1.0) is None
    assert "loss" in d.check(6, 10.0, 1.0)
    assert "non-finite" in d.check(7, float("nan"), 1.0)
    assert len(d.events) == 2


def test_lr_finder_returns_curve_and_suggestion():
    ex = [featurize(r.text, 2, 2 ** 12) for r in toy_records()]
    labels = sorted({r.label for r in toy_records()})
    y = np.array([labels.index(r.label) for r in toy_records()])
    out = lr_finder(ex, y, 2 ** 12, len(labels), steps=20)
    assert len(out["lrs"]) == len(out["losses"]) == 20
    assert 1e-5 <= out["suggested_lr"] <= 1.0


# ---- learning ------------------------------------------------------
def test_training_learns_separable_data(tmp_path):
    splits = make_splits()
    res = train(cfg(epochs=6), splits, tmp_path / "run", data_hash="h1")
    assert res.status == "completed"
    assert res.history[-1]["val_accuracy"] >= 0.99
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"]
    assert res.tokens_per_sec > 0


def test_two_identical_runs_are_bit_identical(tmp_path):
    splits = make_splits()
    train(cfg(), splits, tmp_path / "a", data_hash="h1")
    train(cfg(), splits, tmp_path / "b", data_hash="h1")
    wa, ba = weights(tmp_path / "a")
    wb, bb = weights(tmp_path / "b")
    assert np.array_equal(wa, wb) and np.array_equal(ba, bb)


def test_crash_and_resume_matches_uninterrupted_run_exactly(tmp_path):
    splits = make_splits()
    train(cfg(), splits, tmp_path / "clean", data_hash="h1")

    with pytest.raises(SimulatedCrash):
        train(cfg(), splits, tmp_path / "crash", data_hash="h1", fault_at_step=7)
    events = []
    res = train(cfg(), splits, tmp_path / "crash", data_hash="h1", log=events.append)
    assert any(e["event"] == "resumed" for e in events)
    assert res.status == "completed"

    wa, ba = weights(tmp_path / "clean")
    wb, bb = weights(tmp_path / "crash")
    assert np.array_equal(wa, wb) and np.array_equal(ba, bb)


def test_resume_refuses_changed_config_or_dataset(tmp_path):
    splits = make_splits()
    with pytest.raises(SimulatedCrash):
        train(cfg(), splits, tmp_path / "r", data_hash="h1", fault_at_step=3)
    with pytest.raises(CheckpointError, match="config changed"):
        train(cfg(lr=0.5), splits, tmp_path / "r", data_hash="h1")
    with pytest.raises(CheckpointError, match="dataset changed"):
        train(cfg(), splits, tmp_path / "r", data_hash="OTHER")


def test_tampered_checkpoint_is_refused(tmp_path):
    splits = make_splits()
    with pytest.raises(SimulatedCrash):
        train(cfg(), splits, tmp_path / "t", data_hash="h1", fault_at_step=3)
    last = tmp_path / "t" / "checkpoints" / "last.npz"
    data = bytearray(last.read_bytes())
    data[len(data) // 2] ^= 0xFF
    last.write_bytes(bytes(data))
    with pytest.raises(CheckpointError, match="checksum"):
        train(cfg(), splits, tmp_path / "t", data_hash="h1")


def test_top_k_checkpoints_are_kept(tmp_path):
    res = train(cfg(epochs=6, keep_top_k=2, patience=99), make_splits(), tmp_path / "k", data_hash="h1")
    epoch_files = sorted(p.name for p in (tmp_path / "k" / "checkpoints").glob("epoch_*.npz"))
    assert len(epoch_files) == 2
    assert res.best_checkpoint in epoch_files


def test_early_stopping_with_zero_patience(tmp_path, monkeypatch):
    # force validation loss to rise every epoch so patience is exhausted immediately
    calls = {"n": 0}
    real = loop_mod._evaluate

    def rising(model, ex, y, precision):
        calls["n"] += 1
        loss, acc = real(model, ex, y, precision)
        return loss + calls["n"] * 0.01, acc

    monkeypatch.setattr(loop_mod, "_evaluate", rising)
    res = train(cfg(epochs=10, patience=0), make_splits(), tmp_path / "es", data_hash="h1")
    assert res.status == "early_stopped"
    assert res.epochs_completed < 10


def test_loss_spike_pauses_and_writes_resumable_checkpoint(tmp_path, monkeypatch):
    class Boom(SpikeDetector):
        def check(self, step, loss, grad_norm):
            return "injected spike" if step == 3 else super().check(step, loss, grad_norm)

    monkeypatch.setattr(loop_mod, "SpikeDetector", Boom)
    events = []
    res = train(cfg(), make_splits(), tmp_path / "sp", data_hash="h1", log=events.append)
    assert res.status == "paused"
    assert any(e["event"] == "spike" for e in events)
    assert (tmp_path / "sp" / "checkpoints" / "last.npz").exists()
    monkeypatch.undo()
    res2 = train(cfg(), make_splits(), tmp_path / "sp", data_hash="h1")
    assert res2.status == "completed"


def test_budget_limit_pauses_run(tmp_path):
    c = cfg(epochs=5)
    c.hardware.gpu_hourly_rate = 1e9  # absurd rate so any elapsed time exceeds the limit
    c.hardware.budget_limit = 0.001
    res = train(c, make_splits(), tmp_path / "b", data_hash="h1")
    assert res.status == "budget_exceeded"


def test_fp16_emulation_changes_numbers_only_slightly(tmp_path):
    splits = make_splits()
    a = train(cfg(), splits, tmp_path / "f32", data_hash="h1")
    b = train(cfg(precision="fp16_emulated"), splits, tmp_path / "f16", data_hash="h1")
    assert abs(a.history[-1]["val_loss"] - b.history[-1]["val_loss"]) < 0.25
    assert b.status == "completed"


def test_history_and_result_written(tmp_path):
    train(cfg(), make_splits(), tmp_path / "h", data_hash="h1")
    hist = json.loads((tmp_path / "h" / "history.json").read_text())
    res = json.loads((tmp_path / "h" / "result.json").read_text())
    assert len(hist) == res["epochs_completed"] and res["status"] == "completed"

import json

import numpy as np

from aistudio.config import default_config
from aistudio.data import stratified_split
from aistudio.profiles import resolve
from aistudio.train import train
from tests.test_train import toy_records


def test_restore_best_saves_the_best_epoch_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    splits = stratified_split(toy_records(20), val=0.2, test=0.2, seed=0)
    cfg = default_config(name="rb", train=dict(epochs=6, batch_size=4, lr=0.3, n_features=2**11,
                                               seed=1, patience=10, restore_best=True))
    run = tmp_path / "run"
    res = train(cfg, splits, run, data_hash="rb", resume=False)
    best = res.best_checkpoint
    assert best is not None
    from aistudio.train.checkpoint import CheckpointStore
    from aistudio.security.model_io import load_model_arrays
    store = CheckpointStore(run / "checkpoints")
    best_arrays, _ = store.load(best)
    saved = load_model_arrays(run)
    assert np.array_equal(saved["W"], best_arrays["W"])
    assert np.array_equal(saved["b"], best_arrays["b"])


def test_restore_best_default_saves_last_epoch_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    splits = stratified_split(toy_records(20), val=0.2, test=0.2, seed=0)
    cfg = default_config(name="rb0", train=dict(epochs=6, batch_size=4, lr=0.3, n_features=2**11,
                                                seed=1, patience=10))
    run = tmp_path / "run0"
    train(cfg, splits, run, data_hash="rb0", resume=False)
    from aistudio.security.model_io import load_model_arrays
    from aistudio.train.checkpoint import CheckpointStore, LAST
    saved = load_model_arrays(run)
    last_arrays, _ = CheckpointStore(run / "checkpoints").load(LAST)
    assert np.array_equal(saved["W"], last_arrays["W"])


def test_balanced_v2_resolves_with_its_options():
    cfg = resolve("balanced-v2")
    assert cfg.train.optimizer == "lazy_adamw"
    assert cfg.train.restore_best is True
    assert resolve("balanced").train.optimizer == "adamw"
    assert resolve("balanced").train.restore_best is False

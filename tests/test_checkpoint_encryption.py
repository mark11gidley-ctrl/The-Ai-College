import pytest

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.security.crypto import generate_key, load_key
from aistudio.train import CheckpointError, CheckpointStore, SimulatedCrash, train
from tests.test_train import make_splits


def _key():
    return load_key({"AISTUDIO_KEY": generate_key()})


def test_encrypted_checkpoint_is_unreadable_without_key_and_roundtrips(tmp_path):
    import numpy as np
    key = _key()
    store = CheckpointStore(tmp_path / "ck", keep_top_k=2, key=key)
    arrays = {"W": np.arange(6, dtype=np.float32)}
    store.save("last.npz", arrays, {"step": 1, "epoch": 0})
    raw = (tmp_path / "ck" / "last.npz").read_bytes()
    assert raw.startswith(b"AIS1") and b"PK" not in raw[:8]  # not a plain npz on disk
    back, meta = store.load("last.npz")
    assert np.array_equal(back["W"], arrays["W"]) and meta["step"] == 1
    with pytest.raises(CheckpointError, match="AISTUDIO_KEY"):
        CheckpointStore(tmp_path / "ck", keep_top_k=2).load("last.npz")


def test_wrong_key_is_refused(tmp_path):
    import numpy as np
    store = CheckpointStore(tmp_path / "ck", key=_key())
    store.save("last.npz", {"W": np.zeros(2, dtype=np.float32)}, {"step": 1, "epoch": 0})
    with pytest.raises(CheckpointError):
        CheckpointStore(tmp_path / "ck", key=_key()).load("last.npz")


def test_training_with_key_resumes_after_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("AISTUDIO_KEY", generate_key())
    from tests.test_train import cfg
    splits = make_splits()
    with pytest.raises(SimulatedCrash):
        train(cfg(), splits, tmp_path / "enc", data_hash="h", fault_at_step=5)
    assert (tmp_path / "enc" / "checkpoints" / "last.npz").read_bytes().startswith(b"AIS1")
    res = train(cfg(), splits, tmp_path / "enc", data_hash="h")
    assert res.status == "completed"

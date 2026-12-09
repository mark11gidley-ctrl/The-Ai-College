import base64
import os

import numpy as np
import pytest

from aistudio.security.crypto import CryptoError, generate_key
from aistudio.security.model_io import ENC, PLAIN, load_model_arrays, model_file, save_model_arrays
from aistudio.spend import Ledger, LedgerError


@pytest.fixture
def key(monkeypatch):
    k = generate_key()
    monkeypatch.setenv("AISTUDIO_KEY", k)
    return base64.b64decode(k)


def test_model_weights_plain_when_no_key(tmp_path):
    save_model_arrays(tmp_path, {"W": np.arange(6.0).reshape(2, 3), "b": np.zeros(2)}, key=None)
    assert model_file(tmp_path).name == PLAIN
    assert np.array_equal(load_model_arrays(tmp_path)["W"], np.arange(6.0).reshape(2, 3))


def test_model_weights_encrypted_and_no_plain_copy_left(tmp_path, key):
    save_model_arrays(tmp_path, {"W": np.ones((2, 2)), "b": np.zeros(2)}, key=key)
    assert (tmp_path / ENC).exists() and not (tmp_path / PLAIN).exists()
    assert b"PK" not in (tmp_path / ENC).read_bytes()[:4]  # not a zip (npz) on disk
    assert np.array_equal(load_model_arrays(tmp_path)["W"], np.ones((2, 2)))


def test_encrypted_weights_refuse_a_wrong_key(tmp_path, key, monkeypatch):
    save_model_arrays(tmp_path, {"W": np.ones(2), "b": np.zeros(2)}, key=key)
    monkeypatch.setenv("AISTUDIO_KEY", generate_key())
    with pytest.raises(CryptoError):
        load_model_arrays(tmp_path)


def test_ledger_round_trip_encrypted(tmp_path, key):
    path = tmp_path / "spend.json"
    led = Ledger(path, key=key)
    led.record("api", 1.25, "test")
    assert b"api" not in path.read_bytes()  # content hidden on disk
    again = Ledger(path, key=key)
    assert again.spent("api") == pytest.approx(1.25)


def test_encrypted_ledger_refused_without_key(tmp_path, key):
    path = tmp_path / "spend.json"
    Ledger(path, key=key).record("compute", 2.0)
    with pytest.raises(LedgerError):
        Ledger(path)  # must not silently read as empty

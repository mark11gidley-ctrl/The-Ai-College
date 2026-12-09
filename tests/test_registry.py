import json

import numpy as np
import pytest

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.registry import (
    Registry, RegistryError, license_flags, read_safetensors, write_safetensors,
)
from aistudio.train import train


def test_safetensors_roundtrip_and_layout(tmp_path):
    W = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    p = tmp_path / "m.safetensors"
    write_safetensors(p, {"W": W, "b": b}, {"labels": "a,b,c"})
    raw = p.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    assert n % 8 == 0  # header is padded to 8-byte alignment
    header = json.loads(raw[8:8 + n].decode())
    assert header["W"]["dtype"] == "F32" and header["W"]["shape"] == [3, 4]
    back, meta = read_safetensors(p)
    assert np.array_equal(back["W"], W) and np.array_equal(back["b"], b)
    assert meta == {"labels": "a,b,c"}


def test_unsupported_dtype_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_safetensors(tmp_path / "x.safetensors", {"x": np.zeros(2, dtype=np.int8)})


def test_license_flags():
    assert license_flags("CC-BY-NC-4.0") == ["restricts commercial use or derivatives"]
    assert license_flags("Apache-2.0") == []
    assert license_flags("") == ["no license recorded"]


def _finished_run(tmp_path):
    recs = []
    for i in range(12):
        recs.append(Record(text=f"where is my parcel tracking {i}", label="tracking", id=f"t{i}"))
        recs.append(Record(text=f"return this jacket for refund {i}", label="returns", id=f"r{i}"))
    cfg = default_config(name="reg", train={"epochs": 3, "batch_size": 4, "lr": 0.2,
                                            "n_features": 2 ** 12, "seed": 1})
    run = tmp_path / "run"
    train(cfg, stratified_split(recs, val=0.2, test=0.2, seed=0), run, data_hash="d1")
    return run


def test_register_promote_rollback_with_audit(tmp_path):
    run1 = _finished_run(tmp_path / "a")
    run2 = _finished_run(tmp_path / "b")
    reg = Registry(tmp_path / "reg")
    with pytest.raises(RegistryError, match="license"):
        reg.register("clf", run1, license="CC-BY-NC-4.0", author="me")
    reg.register("clf", run1, license="Apache-2.0", author="me", accept_license=True)
    reg.register("clf", run2, license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me", reason="first")
    reg.promote("clf", 2, actor="me", reason="better")
    assert reg.production_version("clf") == 2
    assert reg.rollback("clf", actor="me", reason="regression") == 1
    assert reg.production_version("clf") == 1
    ok, bad = reg.audit.verify()
    assert ok and bad is None
    actions = [json.loads(l)["action"] for l in (tmp_path / "reg" / "audit.log").read_text().splitlines()]
    assert actions.count("promote") == 2 and "rollback" in actions


def test_tampered_weights_block_promotion(tmp_path):
    run = _finished_run(tmp_path / "a")
    reg = Registry(tmp_path / "reg")
    reg.register("clf", run, license="Apache-2.0", author="me")
    weights = tmp_path / "reg" / "clf" / "v1" / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(bytes(data))
    with pytest.raises(RegistryError, match="checksum"):
        reg.promote("clf", 1, actor="me")

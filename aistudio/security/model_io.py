"""Read and write a run's model weights, encrypted at rest when AISTUDIO_KEY is set.

Plain runs keep model_state.npz exactly as before. With a key, the weights are written as
model_state.npz.enc and the plain file is removed, so no unencrypted copy is left behind.
Readers accept either form; an .enc file needs the key in the environment.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import numpy as np

from aistudio.security.crypto import KEY_ENV, decrypt_bytes, encrypt_bytes, load_key

PLAIN = "model_state.npz"
ENC = "model_state.npz.enc"


def save_model_arrays(run_dir: str | Path, arrays: dict[str, np.ndarray], key: bytes | None = None) -> Path:
    run = Path(run_dir)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    data = buf.getvalue()
    if key is None:
        target, other = run / PLAIN, run / ENC
        payload = data
    else:
        target, other = run / ENC, run / PLAIN
        payload = encrypt_bytes(data, key, aad=PLAIN.encode("utf-8"))
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, target)
    if other.exists():
        other.unlink()  # never leave a stale or plaintext copy behind
    return target


def model_file(run_dir: str | Path) -> Path:
    run = Path(run_dir)
    if (run / PLAIN).exists():
        return run / PLAIN
    if (run / ENC).exists():
        return run / ENC
    raise FileNotFoundError(f"no model weights in {run}")


def model_hash(run_dir: str | Path) -> str:
    return hashlib.sha256(model_file(run_dir).read_bytes()).hexdigest()


def load_model_arrays(run_dir: str | Path) -> dict[str, np.ndarray]:
    path = model_file(run_dir)
    if path.name == PLAIN:
        return dict(np.load(path))
    key = load_key(os.environ)  # raises a clear error when AISTUDIO_KEY is missing
    plain = decrypt_bytes(path.read_bytes(), key, aad=PLAIN.encode("utf-8"))
    return dict(np.load(io.BytesIO(plain)))

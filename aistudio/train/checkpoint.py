"""Atomic, checksummed, top-K checkpoints.

Each checkpoint is a single .npz with the model and optimiser arrays plus a JSON
blob holding everything needed to resume exactly: step, epoch position, the
epoch's batch permutation, the RNG bit-generator state, the spike detector,
history, and the config and dataset hashes.

Files are written to a temporary name and renamed, so a crash mid-write never
leaves a half-written checkpoint. A manifest records SHA-256 digests, and a
checkpoint whose digest no longer matches is refused.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

MANIFEST = "manifest.json"
LAST = "last.npz"


class CheckpointError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointStore:
    def __init__(self, directory: str | Path, keep_top_k: int = 2, key: bytes | None = None):
        self.key = key  # when set, checkpoints are encrypted at rest with AES-256-GCM
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_top_k = keep_top_k
        # A kill during save leaves "<name>.tmp" behind. Only one writer may own a
        # checkpoint directory, so any .tmp file present now is stale and safe to remove.
        self.removed_stale_tmp = []
        for stale in sorted(self.dir.glob("*.tmp")):
            stale.unlink()
            self.removed_stale_tmp.append(stale.name)

    # ---- manifest -----------------------------------------------------
    def _manifest(self) -> dict:
        p = self.dir / MANIFEST
        if not p.exists():
            return {"files": {}, "epochs": []}
        return json.loads(p.read_text(encoding="utf-8"))

    def _write_manifest(self, m: dict) -> None:
        tmp = self.dir / (MANIFEST + ".tmp")
        tmp.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.dir / MANIFEST)

    # ---- save ---------------------------------------------------------
    def save(self, name: str, arrays: dict[str, np.ndarray], meta: dict, *, epoch_metric: float | None = None) -> Path:
        final = self.dir / name
        tmp = self.dir / (name + ".tmp")
        payload = dict(arrays)
        payload["__meta__"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez(buf, **payload)
        blob = buf.getvalue()
        if self.key is not None:
            from aistudio.security.crypto import encrypt_bytes
            blob = encrypt_bytes(blob, self.key, aad=name.encode("utf-8"))
        with tmp.open("wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)

        m = self._manifest()
        m["files"][name] = {"sha256": _sha256(final), "step": meta["step"], "epoch": meta["epoch"],
                            "encrypted": self.key is not None}
        if epoch_metric is not None and name.startswith("epoch_"):
            m["epochs"] = [e for e in m["epochs"] if e["file"] != name]
            m["epochs"].append({"file": name, "val_loss": epoch_metric})
            m["epochs"].sort(key=lambda e: e["val_loss"])
            for old in m["epochs"][self.keep_top_k:]:
                (self.dir / old["file"]).unlink(missing_ok=True)
                m["files"].pop(old["file"], None)
            m["epochs"] = m["epochs"][: self.keep_top_k]
            if m["epochs"]:
                m["best"] = m["epochs"][0]["file"]
        self._write_manifest(m)
        return final

    # ---- load ---------------------------------------------------------
    def load(self, name: str) -> tuple[dict[str, np.ndarray], dict]:
        path = self.dir / name
        if not path.exists():
            raise CheckpointError(f"no checkpoint {name}")
        m = self._manifest()
        expected = m["files"].get(name, {}).get("sha256")
        if expected is None:
            raise CheckpointError(f"{name} is not listed in the manifest; refusing to load")
        if _sha256(path) != expected:
            raise CheckpointError(f"{name} failed its checksum; the file was modified or corrupted")
        raw = path.read_bytes()
        if m["files"].get(name, {}).get("encrypted"):
            if self.key is None:
                raise CheckpointError(f"{name} is encrypted; set AISTUDIO_KEY to resume it")
            from aistudio.security.crypto import CryptoError, decrypt_bytes
            try:
                raw = decrypt_bytes(raw, self.key, aad=name.encode("utf-8"))
            except CryptoError as exc:
                raise CheckpointError(f"{name}: {exc}") from exc
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
            meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
        return arrays, meta

    def has_last(self) -> bool:
        return (self.dir / LAST).exists()

    def best_path(self) -> str | None:
        return self._manifest().get("best")

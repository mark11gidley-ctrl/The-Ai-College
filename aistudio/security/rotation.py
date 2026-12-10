"""Encryption key rotation. Every *.enc file under a root is decrypted with the old key and encrypted
with the new key. Each original is copied to a rollback folder first, the new file is verified by
decrypting it, and only then does it replace the original. Rolling back restores every copy."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from aistudio.security.crypto import decrypt_bytes, encrypt_bytes


def _aad(path: Path) -> bytes:
    name = path.name[:-4] if path.name.endswith(".enc") else path.name
    return name.encode("utf-8")


def find_encrypted(root: str | Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*.enc") if p.is_file())


def rotate(root: str | Path, old_key: bytes, new_key: bytes, rollback: str | Path, *, dry_run: bool = False) -> dict:
    root_p, rb = Path(root), Path(rollback)
    skip = rb.resolve()
    files = [f for f in find_encrypted(root_p) if skip not in f.resolve().parents]
    if dry_run:
        return {"files": [str(f) for f in files], "rotated": 0, "dry_run": True}
    rb.mkdir(parents=True, exist_ok=True)
    # Check everything decrypts with the old key before touching anything.
    plain = {}
    for f in files:
        plain[f] = decrypt_bytes(f.read_bytes(), old_key, aad=_aad(f))
    manifest = []
    for f in files:
        rel = f.relative_to(root_p)
        backup = rb / rel
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, backup)
        manifest.append(str(rel))
    (rb / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2), encoding="utf-8")
    for f in files:
        blob = encrypt_bytes(plain[f], new_key, aad=_aad(f))
        if decrypt_bytes(blob, new_key, aad=_aad(f)) != plain[f]:
            raise RuntimeError(f"verification failed for {f}; originals are untouched up to this file")
        tmp = f.with_name(f.name + ".rot")
        tmp.write_bytes(blob)
        os.replace(tmp, f)
    return {"files": [str(f) for f in files], "rotated": len(files), "rollback": str(rb), "dry_run": False}


def rollback(root: str | Path, rollback_dir: str | Path) -> int:
    rb = Path(rollback_dir)
    manifest = json.loads((rb / "manifest.json").read_text(encoding="utf-8"))["files"]
    for rel in manifest:
        shutil.copy2(rb / rel, Path(root) / rel)
    return len(manifest)

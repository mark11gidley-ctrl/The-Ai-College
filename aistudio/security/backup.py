"""Encrypted workspace backups. An archive is a gzip'd tar of the chosen folders, with a manifest of
SHA-256 digests for each member, encrypted as one blob with the key. Restore verifies the manifest
before extracting, and refuses any member whose path would leave the destination."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

from aistudio.security.crypto import decrypt_bytes, encrypt_bytes

AAD = b"aistudio-backup-v1"
MANIFEST = "MANIFEST.json"


class BackupError(RuntimeError):
    pass


def _arcname(f: Path) -> str:
    """The member name for a file: its path without the drive or leading slash, using "/".

    tarfile writes "/" on every platform, so the manifest must too, or a backup made on
    Windows could not be verified.
    """
    parts = f.parts[1:] if f.anchor else f.parts
    return "/".join(parts)


def create(sources: list[str | Path], out: str | Path, key: bytes) -> dict:
    members: dict[str, str] = {}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for src in sources:
            s = Path(src)
            if not s.exists():
                continue
            files = [s] if s.is_file() else sorted(p for p in s.rglob("*") if p.is_file())
            for f in files:
                arc = _arcname(f)
                members[arc] = hashlib.sha256(f.read_bytes()).hexdigest()
                tar.add(f, arcname=arc, recursive=False)
        manifest = json.dumps({"members": members}, indent=2).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(manifest)
        tar.addfile(info, io.BytesIO(manifest))
    Path(out).write_bytes(encrypt_bytes(buf.getvalue(), key, aad=AAD))
    return {"archive": str(out), "files": len(members)}


def _open(archive: str | Path, key: bytes) -> tarfile.TarFile:
    raw = decrypt_bytes(Path(archive).read_bytes(), key, aad=AAD)
    return tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")


def verify(archive: str | Path, key: bytes) -> dict:
    with _open(archive, key) as tar:
        manifest = json.loads(tar.extractfile(MANIFEST).read())["members"]
        bad = []
        for name, digest in manifest.items():
            data = tar.extractfile(name).read()
            if hashlib.sha256(data).hexdigest() != digest:
                bad.append(name)
    if bad:
        raise BackupError(f"{len(bad)} member(s) do not match the manifest: {bad[:3]}")
    return {"ok": True, "files": len(manifest)}


def restore(archive: str | Path, key: bytes, dest: str | Path) -> dict:
    verify(archive, key)
    d = Path(dest).resolve()
    count = 0
    with _open(archive, key) as tar:
        for member in tar.getmembers():
            if member.name == MANIFEST:
                continue
            target = (d / member.name).resolve()
            if not target.is_relative_to(d) or target == d:
                raise BackupError(f"refusing to restore outside the destination: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
            count += 1
    return {"restored": count, "dest": str(d)}

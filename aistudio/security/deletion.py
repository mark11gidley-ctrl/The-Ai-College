"""Right to delete, run tainting, and retention purge.

Deleting records rewrites the dataset without them, so the content hash changes. Every
completed run that used the old version is listed as tainted: a trained model can memorize
training data, so deletion from the data does not remove it from a model. The audit log
stores hashes of record ids, never their text.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from aistudio.data import read_records, write_records
from aistudio.data.versioning import content_hash
from aistudio.security.audit import AuditLog
from aistudio.security.classify import is_expired, meta_path, read_meta

TAINT_FILE = "tainted_runs.json"


def _id_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def runs_using(runs_root: str | Path, data_hash: str) -> list[str]:
    root = Path(runs_root)
    if not root.exists():
        return []
    names = []
    for result in sorted(root.glob("*/result.json")):
        if json.loads(result.read_text(encoding="utf-8")).get("data_hash") == data_hash:
            names.append(result.parent.name)
    return names


def _write_taints(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _encrypted_copy(data_path: Path) -> Path:
    return data_path.with_name(data_path.name + ".enc")


def _rewrite_encrypted_copy(data_path: Path, ids: set[str], key: bytes) -> bool:
    """Re-encrypt the .enc copy without the given records. Returns True if a copy existed."""
    from aistudio.security.crypto import decrypt_bytes, encrypt_bytes
    enc = _encrypted_copy(data_path)
    if not enc.exists():
        return False
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / data_path.name
        plain.write_bytes(decrypt_bytes(enc.read_bytes(), key, aad=data_path.name.encode("utf-8")))
        kept = [r for r in read_records(plain) if r.id not in ids]
        out = Path(tmp) / ("out-" + data_path.name)
        write_records(kept, out)
        blob = encrypt_bytes(out.read_bytes(), key, aad=data_path.name.encode("utf-8"))
    tmp_enc = enc.with_name("." + enc.name + ".tmp")
    tmp_enc.write_bytes(blob)
    os.replace(tmp_enc, enc)
    return True


def delete_records(data_path: str | Path, ids: list[str], *, audit: AuditLog, runs_root: str | Path,
                   taint_path: str | Path, actor: str = "owner", key: bytes | None = None) -> dict:
    data_path = Path(data_path)
    if key is None and _encrypted_copy(data_path).exists():
        # Refuse before touching anything: a delete that leaves the encrypted copy behind is not a delete.
        raise PermissionError("an encrypted copy exists; set AISTUDIO_KEY so it can be purged too")
    recs = read_records(data_path)
    missing = [i for i in ids if i not in {r.id for r in recs if r.id}]
    if missing:
        raise ValueError(f"no record with id {missing}; records without an id cannot be deleted this way")
    old_hash = content_hash(recs)
    keep = [r for r in recs if r.id not in set(ids)]
    tmp = data_path.with_name(".rewrite-" + data_path.name)  # keep the real extension for the writer
    write_records(keep, tmp)
    os.replace(tmp, data_path)
    new_hash = content_hash(keep)

    tainted = runs_using(runs_root, old_hash)
    taint_file = Path(taint_path)
    entries = json.loads(taint_file.read_text(encoding="utf-8")) if taint_file.exists() else []
    entries += [{"run": name, "data_hash": old_hash, "reason": "record deleted"} for name in tainted]
    _write_taints(taint_file, entries)

    enc_rewritten = _rewrite_encrypted_copy(data_path, set(ids), key) if key is not None else False

    audit.append(actor, "delete_records", str(data_path), {
        "removed": len(recs) - len(keep), "encrypted_copy_rewritten": enc_rewritten,
        "id_digests": sorted(_id_digest(i) for i in ids),
        "old_hash": old_hash, "new_hash": new_hash, "tainted_runs": tainted,
    })
    return {"removed": len(recs) - len(keep), "old_hash": old_hash, "new_hash": new_hash,
            "tainted_runs": tainted, "encrypted_copy_rewritten": enc_rewritten}


def find_expired(root: str | Path, now=None) -> list[Path]:
    out = []
    for mp in sorted(Path(root).rglob("*.meta.json")):
        data = mp.with_name(mp.name[: -len(".meta.json")])
        if data.exists() and is_expired(read_meta(data), now):
            out.append(data)
    return out


def purge_expired(root: str | Path, *, audit: AuditLog, confirm: bool, now=None, actor: str = "owner") -> list[str]:
    """Lists expired datasets. Deletes them only when confirm is True."""
    expired = find_expired(root, now)
    if not confirm:
        return [str(p) for p in expired]
    done = []
    for data in expired:
        digest = content_hash(read_records(data))
        data.unlink()
        meta_path(data).unlink(missing_ok=True)
        _encrypted_copy(data).unlink(missing_ok=True)
        audit.append(actor, "retention_purge", str(data), {"content_hash": digest})
        done.append(str(data))
    return done

"""Portable run bundles (.aisb): a zip of the run's files with a manifest of SHA-256 checksums.

Export writes the bundle through a temporary file. Import verifies every checksum and every name
before writing anything, and refuses on the first mismatch. When AISTUDIO_KEY is set, the whole
bundle is encrypted with the same format as checkpoints.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

from aistudio.security.crypto import MAGIC, decrypt_bytes, encrypt_bytes, load_key

BUNDLE_SCHEMA = 1
REQUIRED = ("config.json", "result.json")
OPTIONAL = ("history.json", "inference.json")


class BundleError(ValueError):
    pass


def _run_files(run: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name in REQUIRED + OPTIONAL:
        p = run / name
        if p.exists():
            files[name] = p.read_bytes()
    for name in ("model_state.npz", "model_state.npz.enc"):
        p = run / name
        if p.exists():
            files[name] = p.read_bytes()
            break
    if not any(k.startswith("model_state") for k in files):
        raise BundleError(f"{run} has no model weights; train the run before exporting it")
    for p in sorted(run.glob("calibration.v*.json")):
        files[p.name] = p.read_bytes()
    return files


def export_bundle(run_dir: str | Path, out_path: str | Path) -> dict[str, Any]:
    run = Path(run_dir)
    files = _run_files(run)
    manifest = {"schema": BUNDLE_SCHEMA, "run": run.name,
                "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in files.items()}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        for name, data in files.items():
            z.writestr(name, data)
    blob = buf.getvalue()
    key = os.environ.get("AISTUDIO_KEY")
    if key:
        blob = encrypt_bytes(blob, load_key(), aad=Path(out_path).name.encode("utf-8"))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, out)
    return {"bundle": str(out), "files": len(files), "encrypted": bool(key), "sha256": hashlib.sha256(blob).hexdigest()}


def read_manifest_and_files(bundle_path: str | Path) -> tuple[dict, dict[str, bytes]]:
    raw = Path(bundle_path).read_bytes()
    if raw.startswith(MAGIC):
        if not os.environ.get("AISTUDIO_KEY"):
            raise BundleError("this bundle is encrypted; set AISTUDIO_KEY to import it")
        raw = decrypt_bytes(raw, load_key(), aad=Path(bundle_path).name.encode("utf-8"))
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise BundleError(f"{bundle_path} is not a valid bundle: {exc}") from exc
    manifest = json.loads(z.read("manifest.json"))
    if manifest.get("schema") != BUNDLE_SCHEMA:
        raise BundleError(f"bundle schema {manifest.get('schema')} is not supported (expected {BUNDLE_SCHEMA})")
    files = {}
    for name in z.namelist():
        if name == "manifest.json":
            continue
        if "/" in name or "\\" in name or name.startswith(".") or name not in manifest["files"]:
            raise BundleError(f"unexpected file {name!r} in bundle; refusing to import")
        files[name] = z.read(name)
    return manifest, files


def verify_bundle(bundle_path: str | Path) -> dict[str, Any]:
    manifest, files = read_manifest_and_files(bundle_path)
    for name, meta in manifest["files"].items():
        if name not in files:
            raise BundleError(f"{name} is listed in the manifest but missing from the bundle")
        if hashlib.sha256(files[name]).hexdigest() != meta["sha256"]:
            raise BundleError(f"checksum mismatch for {name}; the bundle is damaged or was changed")
    return {"ok": True, "files": len(files), "run": manifest["run"]}


def import_bundle(bundle_path: str | Path, dest_dir: str | Path) -> dict[str, Any]:
    manifest, files = read_manifest_and_files(bundle_path)
    verify_bundle(bundle_path)  # every checksum before anything is written
    dest = Path(dest_dir)
    if dest.exists() and any(dest.iterdir()):
        raise BundleError(f"{dest} is not empty; choose a new folder so nothing is overwritten")
    tmp = dest.with_name(dest.name + ".importing")
    tmp.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (tmp / name).write_bytes(data)
    dest.mkdir(parents=True, exist_ok=True)
    for child in tmp.iterdir():
        os.replace(child, dest / child.name)
    tmp.rmdir()
    return {"run_dir": str(dest), "files": len(files), "run": manifest["run"]}

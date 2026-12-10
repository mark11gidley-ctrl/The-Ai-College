"""Model registry: versions with checksums, lineage, licences, promotion and rollback.

Layout under the registry root:
  registry.json                   index: model name -> versions, production pointer, history
  <name>/v<k>/model.safetensors   exported weights (checksummed)
  <name>/v<k>/meta.json           the run's config hash, data hash, labels, license, author, eval

Every promotion and rollback is written to the audit log.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

from aistudio.security.audit import AuditLog

STAGES = ("candidate", "production", "archived")
NON_COMMERCIAL = re.compile(r"non[- ]?commercial|\bNC\b|research[- ]only|no[- ]derivatives", re.IGNORECASE)


# ---- safetensors (numpy writer and reader, no dependency) ---------------
_DTYPES = {np.dtype("float32"): "F32", np.dtype("float64"): "F64", np.dtype("int64"): "I64"}
_REV = {v: k for k, v in _DTYPES.items()}


def write_safetensors(path: str | Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> str:
    """Write tensors in the safetensors layout. Returns the sha256 of the file."""
    header: dict = {"__metadata__": {k: str(v) for k, v in (metadata or {}).items()}}
    blobs, offset = [], 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {arr.dtype} for {name}")
        raw = arr.tobytes()
        header[name] = {"dtype": _DTYPES[arr.dtype], "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 8)  # the format pads the header to 8 bytes with spaces
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(len(head).to_bytes(8, "little"))
        fh.write(head)
        for raw in blobs:
            fh.write(raw)
        fh.flush()
    tmp.replace(path)
    return sha256_file(path)


def read_safetensors(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    data = Path(path).read_bytes()
    n = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + n].decode("utf-8"))
    body = data[8 + n:]
    meta = header.pop("__metadata__", {})
    tensors = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        arr = np.frombuffer(body[begin:end], dtype=_REV[info["dtype"]]).reshape(info["shape"])
        tensors[name] = arr.copy()
    return tensors, meta


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def license_flags(license_name: str) -> list[str]:
    flags = []
    if NON_COMMERCIAL.search(license_name or ""):
        flags.append("restricts commercial use or derivatives")
    if not license_name:
        flags.append("no license recorded")
    return flags


class RegistryError(RuntimeError):
    pass


class Registry:
    def __init__(self, root: str | Path, audit: AuditLog | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self.audit = audit or AuditLog(self.root / "audit.log")

    # ---- index ---------------------------------------------------------
    def _index(self) -> dict:
        if not self.index_path.exists():
            return {"models": {}}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save(self, idx: dict) -> None:
        tmp = self.index_path.with_name("registry.json.tmp")
        tmp.write_text(json.dumps(idx, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.index_path)

    def models(self) -> dict:
        return self._index()["models"]

    # ---- register ------------------------------------------------------
    def register(self, name: str, run_dir: str | Path, *, license: str, author: str,
                 parent: str | None = None, accept_license: bool = False, actor: str = "owner") -> dict:
        run = Path(run_dir)
        flags = license_flags(license)
        if flags and not accept_license:
            raise RegistryError(f"license '{license}' {', '.join(flags)}; pass accept_license to register")
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        if result.get("status") not in ("completed", "early_stopped"):
            raise RegistryError(f"run status is {result.get('status')}; only finished runs can be registered")

        idx = self._index()
        versions = idx["models"].setdefault(name, {"versions": [], "production": None, "history": []})
        k = len(versions["versions"]) + 1
        vdir = self.root / name / f"v{k}"
        vdir.mkdir(parents=True, exist_ok=True)
        from aistudio.security.model_io import load_model_arrays
        arrs = load_model_arrays(run)
        weights = {key: arrs[key] for key in ("W", "b")}
        checksum = write_safetensors(vdir / "model.safetensors", weights,
                                     {"format": "aistudio-logreg", "labels": ",".join(result["labels"])})
        # Read back: the exported weights must equal the run's weights exactly.
        back, _ = read_safetensors(vdir / "model.safetensors")
        if not (np.array_equal(back["W"], arrs["W"]) and np.array_equal(back["b"], arrs["b"])):
            shutil.rmtree(vdir)
            raise RegistryError("export read-back does not match the run's weights; export aborted")

        entry = {
            "version": k, "stage": "candidate", "run_dir": str(run), "parent": parent,
            "checksum": checksum, "config_hash": cfg["config_hash"], "data_hash": cfg["data_hash"],
            "code_commit": cfg.get("code_commit"), "labels": result["labels"],
            "ngram_max": cfg["config"]["train"]["ngram_max"], "n_features": cfg["config"]["train"]["n_features"],
            "license": license, "license_flags": flags, "author": author,
            "registered_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        (vdir / "meta.json").write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
        versions["versions"].append(entry)
        self._save(idx)
        self.audit.append(actor, "register", f"{name}@v{k}", {"checksum": checksum, "flags": flags})
        return entry

    def get(self, name: str, version: int) -> dict:
        for v in self.models().get(name, {}).get("versions", []):
            if v["version"] == version:
                return v
        raise RegistryError(f"no {name} v{version}")

    def attach_eval(self, name: str, version: int, eval_result: dict) -> None:
        idx = self._index()
        for v in idx["models"][name]["versions"]:
            if v["version"] == version:
                v["eval"] = {k: eval_result[k] for k in ("metrics", "suite_hash", "metrics_version") if k in eval_result}
        self._save(idx)

    # ---- verify --------------------------------------------------------
    def verify(self, name: str, version: int) -> bool:
        v = self.get(name, version)
        path = self.root / name / f"v{version}" / "model.safetensors"
        return path.exists() and sha256_file(path) == v["checksum"]

    # ---- promote / rollback -------------------------------------------
    def promote(self, name: str, version: int, *, actor: str, reason: str = "") -> None:
        if not self.verify(name, version):
            raise RegistryError(f"{name} v{version} fails its checksum; refusing to promote")
        idx = self._index()
        m = idx["models"][name]
        prev = m["production"]
        for v in m["versions"]:
            if v["version"] == prev:
                v["stage"] = "archived"
            if v["version"] == version:
                v["stage"] = "production"
        m["production"] = version
        m["history"].append({"from": prev, "to": version, "actor": actor, "reason": reason,
                             "at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})
        self._save(idx)
        self.audit.append(actor, "promote", f"{name}@v{version}", {"from": prev, "reason": reason})

    def rollback(self, name: str, *, actor: str, reason: str = "") -> int:
        idx = self._index()
        m = idx["models"][name]
        history = [h for h in m["history"] if h["from"] is not None]
        if not history:
            raise RegistryError(f"{name} has no earlier production version to roll back to")
        target = history[-1]["from"]
        current = m["production"]
        if not self.verify(name, target):
            raise RegistryError(f"{name} v{target} fails its checksum; rollback refused")
        for v in m["versions"]:
            if v["version"] == current:
                v["stage"] = "archived"
            if v["version"] == target:
                v["stage"] = "production"
        m["production"] = target
        m["history"].append({"from": current, "to": target, "actor": actor, "reason": f"rollback: {reason}",
                             "at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})
        self._save(idx)
        self.audit.append(actor, "rollback", f"{name}@v{target}", {"from": current, "reason": reason})
        return target

    def production_version(self, name: str) -> int | None:
        return self.models().get(name, {}).get("production")

    # ---- tags and restore (history is never overwritten) ----------------
    TAGS = ("production", "staging", "experimental")

    def tag(self, name: str, version: int, tag: str, *, actor: str) -> None:
        if tag not in self.TAGS:
            raise RegistryError(f"unknown tag {tag!r}; use one of {list(self.TAGS)}")
        idx = self._index()
        found = False
        for v in idx["models"][name]["versions"]:
            if v["version"] == version:
                tags = set(v.get("tags", []))
                tags.add(tag)
                v["tags"] = sorted(tags)
                found = True
        if not found:
            raise RegistryError(f"no {name} v{version}")
        self._save(idx)
        self.audit.append(actor, "tag", f"{name}@v{version}", {"tag": tag})

    def restore(self, name: str, version: int, *, actor: str, reason: str = "") -> int:
        """Copy an older version's weights and metadata into a NEW version. Returns the new version number."""
        if not self.verify(name, version):
            raise RegistryError(f"{name} v{version} fails its checksum; restore refused")
        idx = self._index()
        m = idx["models"][name]
        src = next(v for v in m["versions"] if v["version"] == version)
        k = len(m["versions"]) + 1
        vdir = self.root / name / f"v{k}"
        vdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / name / f"v{version}" / "model.safetensors", vdir / "model.safetensors")
        entry = {**src, "version": k, "stage": "candidate", "tags": [], "parent": version,
                 "restored_from": version, "restore_reason": reason,
                 "registered_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        (vdir / "meta.json").write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
        m["versions"].append(entry)
        self._save(idx)
        self.audit.append(actor, "restore", f"{name}@v{k}", {"from": version, "reason": reason})
        return k

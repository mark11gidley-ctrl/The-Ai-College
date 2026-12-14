"""A library folder (.aistudio/library) that holds shared specialists. Publishing verifies a file and keeps
the score this computer measured; installing re-checks the file; reports are kept for an admin, and a
takedown removes the file and blocks it from coming back. export_index writes a listing a website could
show later; it holds no model files and no test sets."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from aistudio.library.specialist import (TEST_FILE, SpecialistError, model_files, open_spec, verify)

_LOCK = threading.Lock()
REF = re.compile(r"^([a-z0-9][a-z0-9-]{1,59})(?:@(\d+\.\d+\.\d+))?$")


def _dir(root) -> Path:
    return Path(root) / ".aistudio" / "library"


def _load(root) -> dict:
    p = _dir(root) / "index.json"
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data.setdefault("entries", {})
    data.setdefault("blocked", {})
    return data


def _save(root, data: dict) -> None:
    d = _dir(root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "index.json.tmp"
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, d / "index.json")


def _key(name: str, version: str) -> str:
    return f"{name}@{version}"


def _find(data: dict, ref: str, *, include_removed: bool = False) -> tuple[str, dict]:
    m = REF.match(ref or "")
    if not m:
        raise SpecialistError("name it as name or name@1.0.0")
    name, version = m.group(1), m.group(2)
    live = {k: e for k, e in data["entries"].items()
            if e["name"] == name and (include_removed or not e.get("removed"))}
    if version:
        k = _key(name, version)
        if k not in live:
            raise SpecialistError(f"no {k} in the library")
        return k, live[k]
    if not live:
        raise SpecialistError(f"no {name} in the library")
    k = max(live, key=lambda x: tuple(int(n) for n in live[x]["version"].split(".")))
    return k, live[k]


def _stars(e: dict) -> float | None:
    r = list(e.get("ratings", {}).values())
    return round(sum(r) / len(r), 2) if r else None


def publish(root, spec: str | Path, by: str) -> dict:
    res = verify(spec)
    if not res["matches_claim"]:
        raise SpecialistError(f"the file claims {res['claimed']} but scored {res['verified']['accuracy']} here; "
                              "it isn't listed")
    man = res["manifest"]
    with _LOCK:
        data = _load(root)
        if res["digest"] in data["blocked"]:
            raise SpecialistError("this exact file was taken down from the library and can't be listed again")
        k = _key(man["name"], man["version"])
        old = data["entries"].get(k)
        if old and old["digest"] != res["digest"]:
            raise SpecialistError(f"{k} is already listed with different contents; publish a new version")
        if old and not old.get("removed"):
            return {"listed": k, "already": True, "verified": old["verified"]}
        files = _dir(root) / "files"
        files.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(spec, files / f"{res['digest']}.aicspec")
        data["entries"][k] = {
            "name": man["name"], "version": man["version"], "author": man["author"],
            "description": man["description"], "labels": man["labels"], "licence": man["licence"],
            "licence_note": res["licence_note"], "verified": res["verified"],
            "beats_baseline": res["beats_baseline"], "forked_from": man.get("forked_from"),
            "digest": res["digest"], "published_by": by, "at": int(time.time()),
            "ratings": {}, "reports": [], "removed": False}
        _save(root, data)
    return {"listed": k, "already": False, "verified": res["verified"]}


def list_entries(root, query: str = "") -> list[dict]:
    q = query.lower().strip()
    out = []
    for k, e in _load(root)["entries"].items():
        if e.get("removed"):
            continue
        hay = " ".join([e["name"], e["description"], " ".join(e["labels"])]).lower()
        if q and q not in hay:
            continue
        out.append({"ref": k, "name": e["name"], "version": e["version"], "author": e["author"],
                    "description": e["description"], "labels": e["labels"], "licence": e["licence"],
                    "verified_accuracy": e["verified"]["accuracy"], "baseline": e["verified"]["baseline"],
                    "test_examples": e["verified"]["examples"], "stars": _stars(e),
                    "ratings": len(e.get("ratings", {})), "reports": len(e.get("reports", [])),
                    "forked_from": e.get("forked_from")})
    return sorted(out, key=lambda r: (-(r["stars"] or 0), -r["verified_accuracy"], r["ref"]))


def show(root, ref: str) -> dict:
    k, e = _find(_load(root), ref)
    _, files, _ = open_spec(_dir(root) / "files" / f"{e['digest']}.aicspec")
    return {"ref": k, **{x: e[x] for x in ("name", "version", "author", "description", "labels", "licence",
                                           "licence_note", "verified", "forked_from")},
            "stars": _stars(e), "model_card": files.get("MODEL_CARD.md", b"").decode("utf-8", "replace")}


def install(root, ref: str, runs_dir: str | Path) -> dict:
    data = _load(root)
    k, e = _find(data, ref)
    spec = _dir(root) / "files" / f"{e['digest']}.aicspec"
    manifest, files, digest = open_spec(spec)
    if digest != e["digest"]:
        raise SpecialistError("the stored file changed since it was listed; ask an admin to check the library")
    dest = Path(runs_dir) / f"{e['name']}-{e['version']}"
    if dest.exists():
        raise SpecialistError(f"{dest} already exists; remove it or install another version")
    tmp = dest.with_name(dest.name + ".installing")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n, b in model_files(files).items():
        (tmp / n).write_bytes(b)
    (tmp / TEST_FILE).write_bytes(files[TEST_FILE])
    (tmp / "library.json").write_text(json.dumps({"from_library": k, "digest": digest, "licence": e["licence"],
                                                  "author": e["author"]}, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    return {"installed": k, "run_dir": str(dest), "licence": e["licence"], "licence_note": e["licence_note"]}


def rate(root, ref: str, user: str, stars: int) -> dict:
    if stars not in (1, 2, 3, 4, 5):
        raise SpecialistError("give 1 to 5 stars")
    with _LOCK:
        data = _load(root)
        k, e = _find(data, ref)
        e.setdefault("ratings", {})[user] = stars
        _save(root, data)
    return {"ref": k, "stars": _stars(e), "ratings": len(e["ratings"])}


def report(root, ref: str, user: str, reason: str) -> dict:
    reason = reason.strip()
    if not reason or len(reason) > 1000:
        raise SpecialistError("say what's wrong, in up to 1000 characters")
    with _LOCK:
        data = _load(root)
        k, e = _find(data, ref)
        e.setdefault("reports", []).append({"by": user, "reason": reason, "at": int(time.time())})
        _save(root, data)
    return {"ref": k, "reports": len(e["reports"])}


def reports(root) -> list[dict]:
    return [{"ref": k, "reports": e["reports"]} for k, e in sorted(_load(root)["entries"].items())
            if e.get("reports") and not e.get("removed")]


def takedown(root, ref: str, by: str, reason: str) -> dict:
    if not reason.strip():
        raise SpecialistError("give a reason for the takedown")
    with _LOCK:
        data = _load(root)
        k, e = _find(data, ref)
        e["removed"] = True
        e["removed_by"], e["removed_reason"], e["removed_at"] = by, reason.strip(), int(time.time())
        data["blocked"][e["digest"]] = {"ref": k, "reason": reason.strip()}
        (_dir(root) / "files" / f"{e['digest']}.aicspec").unlink(missing_ok=True)
        _save(root, data)
    return {"removed": k}


def remix(root, ref: str, data_file: str | Path, run_dir: str | Path, *, seed: int = 0) -> dict:
    """Retrains a listed specialist's settings on your own data. The new run records where it came from,
    so a specialist packed from it says it's a fork."""
    import hashlib

    from aistudio.config import RunConfig
    from aistudio.data import read_records, stratified_split
    from aistudio.train import train
    k, e = _find(_load(root), ref)
    _, files, _ = open_spec(_dir(root) / "files" / f"{e['digest']}.aicspec")
    raw = json.loads(files["config.json"])
    cfg = RunConfig.from_dict(raw.get("config", raw))
    out = Path(run_dir)
    if out.exists() and any(out.iterdir()):
        raise SpecialistError(f"{out} isn't empty; choose a new run folder")
    recs = read_records(data_file)
    splits = stratified_split(recs, val=0.15, test=0.15, seed=seed)
    result = train(cfg, splits, out, data_hash=hashlib.sha256(Path(data_file).read_bytes()).hexdigest())
    (out / "library.json").write_text(json.dumps({"forked_from": k, "licence": e["licence"]}, indent=2),
                                      encoding="utf-8")
    return {"run_dir": str(out), "forked_from": k, "status": result.status, "labels": result.labels,
            "licence_note": e["licence_note"]}


def forked_from(run_dir: str | Path) -> str | None:
    p = Path(run_dir) / "library.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("forked_from") or d.get("from_library")


def export_index(root, out: str | Path) -> dict:
    rows = list_entries(root)
    Path(out).write_text(json.dumps({"format": "aicollege-library-index/1", "generated_at": int(time.time()),
                                     "entries": rows}, indent=2), encoding="utf-8")
    return {"file": str(out), "entries": len(rows)}

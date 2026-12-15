"""Plugin folders. A plugin is a directory with plugin.json and the files it lists. Installing or listing a plugin
never imports or runs its code. A plugin is usable only when every listed file matches its SHA-256 in the manifest.
Running plugin code is a separate, explicit step that this module does not perform: see aistudio.plugin_runner."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

MANIFEST = "plugin.json"
REQUIRED = ("name", "version", "entry", "files")


class PluginError(ValueError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_rel(rel: str) -> str:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not rel:
        raise PluginError(f"unsafe path in manifest: {rel}")
    return p.as_posix()


def read_manifest(plugin_dir: str | Path) -> dict:
    mp = Path(plugin_dir) / MANIFEST
    if not mp.exists():
        raise PluginError(f"no {MANIFEST} in {plugin_dir}")
    data = json.loads(mp.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise PluginError(f"manifest missing {', '.join(missing)}")
    if not isinstance(data["files"], dict) or not data["files"]:
        raise PluginError("manifest 'files' must map paths to sha256 values")
    for rel in data["files"]:
        _safe_rel(rel)
    _safe_rel(data["entry"])
    if data["entry"] not in data["files"]:
        raise PluginError("entry must be listed in files")
    return data


def verify(plugin_dir: str | Path) -> dict:
    """Checks every listed file's hash. Returns {ok, name, problems}. Does not import anything."""
    base = Path(plugin_dir)
    try:
        man = read_manifest(base)
    except (PluginError, json.JSONDecodeError) as exc:
        return {"ok": False, "name": base.name, "problems": [str(exc)]}
    problems = []
    for rel, want in man["files"].items():
        p = base / _safe_rel(rel)
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif _sha256(p) != want:
            problems.append(f"checksum mismatch {rel}")
    extra = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()} - set(man["files"]) - {MANIFEST}
    problems += [f"unlisted file {x}" for x in sorted(extra)]
    return {"ok": not problems, "name": man["name"], "version": man["version"], "problems": problems}


def make_manifest(plugin_dir: str | Path, name: str, version: str, entry: str, kind: str = "transform") -> dict:
    """Writes plugin.json listing every file in the folder with its hash. Used by the plugin author."""
    base = Path(plugin_dir)
    files = {p.relative_to(base).as_posix(): _sha256(p) for p in sorted(base.rglob("*"))
             if p.is_file() and p.name != MANIFEST and "__pycache__" not in p.parts}
    data = {"name": name, "version": version, "entry": entry, "kind": kind, "files": files}
    (base / MANIFEST).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def install(src: str | Path, plugins_root: str | Path) -> dict:
    """Copies a plugin folder into plugins_root only if it verifies. Nothing is imported or executed."""
    res = verify(src)
    if not res["ok"]:
        raise PluginError("refusing to install: " + "; ".join(res["problems"]))
    dest = Path(plugins_root) / res["name"]
    if dest.exists():
        raise PluginError(f"plugin {res['name']} is already installed; remove it first")
    shutil.copytree(src, dest)
    return {"installed": res["name"], "version": res["version"], "path": str(dest)}


def list_installed(plugins_root: str | Path) -> list[dict]:
    root = Path(plugins_root)
    if not root.exists():
        return []
    return [{"folder": d.name, **verify(d)} for d in sorted(root.iterdir()) if d.is_dir()]

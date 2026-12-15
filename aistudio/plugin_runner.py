"""Running plugins. Installing a plugin never runs it (see aistudio.plugins); this module is the separate,
explicit step that does.

A plugin can run only when all of these hold:
- every file matches its SHA-256 in plugin.json (aistudio.plugins.verify);
- an admin has trusted it (`aistudio plugin trust NAME`), which records the manifest's own digest, so any
  later change to the plugin's files or manifest takes the trust away;
- its kind is one this module knows. Today that is "transform": JSONL records in, JSONL records out.

How it runs: in a separate Python process (`python -I -B`: it ignores PYTHON* variables and the user's site
folder, and writes no bytecode into the plugin's folder), started in an empty temporary folder, with a minimal environment (no API keys, tokens or other
variables), a time limit and a cap on how much it can write back. The output is checked before it is used.

This is process isolation, not a sandbox: the plugin's code can still read your files and use the network.
Trust only plugins whose code you have read.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from aistudio.plugins import MANIFEST, PluginError, read_manifest, verify

KINDS = ("transform",)
TRUST_FILE = "trusted.json"
MAX_OUTPUT = 64 * 1024 * 1024
MAX_STDERR = 8000
DEFAULT_TIMEOUT = 60.0


def manifest_digest(plugin_dir: str | Path) -> str:
    return hashlib.sha256((Path(plugin_dir) / MANIFEST).read_bytes()).hexdigest()


def _trust_path(plugins_root: Path) -> Path:
    return plugins_root / TRUST_FILE


def _load_trust(plugins_root: Path) -> dict:
    p = _trust_path(plugins_root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _plugin_dir(plugins_root: Path, name: str) -> Path:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise PluginError(f"bad plugin name {name!r}")
    d = plugins_root / name
    if not d.is_dir():
        raise PluginError(f"plugin {name!r} is not installed")
    return d


def trust(plugins_root: str | Path, name: str, *, by: str) -> dict:
    root = Path(plugins_root)
    d = _plugin_dir(root, name)
    res = verify(d)
    if not res["ok"]:
        raise PluginError("refusing to trust: " + "; ".join(res["problems"]))
    man = read_manifest(d)
    kind = man.get("kind", "transform")
    if kind not in KINDS:
        raise PluginError(f"unknown plugin kind {kind!r}; this version runs {list(KINDS)}")
    data = _load_trust(root)
    data[name] = {"digest": manifest_digest(d), "version": man["version"], "by": by}
    _trust_path(root).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return {"trusted": name, "version": man["version"], "digest": data[name]["digest"]}


def untrust(plugins_root: str | Path, name: str) -> bool:
    root = Path(plugins_root)
    data = _load_trust(root)
    if name not in data:
        return False
    del data[name]
    _trust_path(root).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return True


def check_runnable(plugins_root: str | Path, name: str) -> tuple[Path, dict]:
    root = Path(plugins_root)
    d = _plugin_dir(root, name)
    res = verify(d)
    if not res["ok"]:
        raise PluginError("plugin files changed or are missing: " + "; ".join(res["problems"]))
    rec = _load_trust(root).get(name)
    if rec is None:
        raise PluginError(f"plugin {name!r} is not trusted; read its code, then run: aistudio plugin trust {name}")
    if rec.get("digest") != manifest_digest(d):
        raise PluginError(f"plugin {name!r} changed since it was trusted; read it again and re-trust it")
    man = read_manifest(d)
    if man.get("kind", "transform") not in KINDS:
        raise PluginError(f"unknown plugin kind {man.get('kind')!r}")
    return d, man


def _env() -> dict[str, str]:
    keep = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _check_records(out: object) -> list[dict]:
    if not isinstance(out, dict) or not isinstance(out.get("records"), list):
        raise PluginError("plugin output must be a JSON object with a 'records' list")
    recs = out["records"]
    for i, r in enumerate(recs):
        if not isinstance(r, dict) or not isinstance(r.get("text"), str):
            raise PluginError(f"plugin output record {i} needs a 'text' string")
        if "label" in r and r["label"] is not None and not isinstance(r["label"], str):
            raise PluginError(f"plugin output record {i} has a label that isn't a string")
    return recs


def run_transform(plugins_root: str | Path, name: str, records: list[dict], *,
                  timeout: float = DEFAULT_TIMEOUT, python: str | None = None) -> list[dict]:
    d, man = check_runnable(plugins_root, name)
    entry = (d / man["entry"]).resolve()
    payload = json.dumps({"records": records}).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="aic-plugin-") as work:
        try:
            proc = subprocess.run([python or sys.executable, "-I", "-B", str(entry)], input=payload,
                                  capture_output=True, timeout=timeout, cwd=work, env=_env())
        except subprocess.TimeoutExpired:
            raise PluginError(f"plugin {name!r} took longer than {timeout:g} seconds and was stopped") from None
    if len(proc.stdout) > MAX_OUTPUT:
        raise PluginError(f"plugin {name!r} wrote more than {MAX_OUTPUT // (1024 * 1024)} MB")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace")[-MAX_STDERR:].strip()
        raise PluginError(f"plugin {name!r} failed (exit {proc.returncode}): {err or 'no message'}")
    try:
        out = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise PluginError(f"plugin {name!r} did not write JSON") from None
    return _check_records(out)


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            raise PluginError(f"{path}:{n} is not JSON") from None
        if not isinstance(rec, dict):
            raise PluginError(f"{path}:{n} must be a JSON object")
        out.append(rec)
    return out


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


EXAMPLE = '''"""Example transform plugin: reads {"records": [...]} on stdin, writes {"records": [...]} on stdout.
This one tidies whitespace and drops records whose text is empty."""
import json
import sys

data = json.load(sys.stdin)
out = []
for rec in data["records"]:
    text = " ".join(str(rec.get("text", "")).split())
    if text:
        out.append({**rec, "text": text})
json.dump({"records": out}, sys.stdout)
'''


def scaffold(folder: str | Path, name: str) -> Path:
    """Author step: an example transform plugin with its manifest, ready to edit and re-hash."""
    from aistudio.plugins import make_manifest
    d = Path(folder)
    if d.exists() and any(d.iterdir()):
        raise PluginError(f"{d} is not empty")
    d.mkdir(parents=True, exist_ok=True)
    (d / "main.py").write_text(EXAMPLE, encoding="utf-8")
    make_manifest(d, name, "0.1.0", "main.py", kind="transform")
    return d

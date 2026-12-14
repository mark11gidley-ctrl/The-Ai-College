"""Build a release bundle: a zip with the app, docs, launchers and installers, plus SHA-256 checksums.

    python3 scripts/build_release.py [--out dist]

The bundle never includes local state (.aistudio), tests, git data, caches, or anything the secret
scanner flags. It needs only the Python standard library. Installing still needs Python 3.10+ and numpy;
the installers say so and ask before installing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_FILES = ["ai-hub", "ai-hub.cmd", "install.sh", "install.ps1", "pyproject.toml", "README.md",
                 "LICENSE", "CHANGELOG.md", "requirements.lock"]
INCLUDE_DIRS = ["aistudio", "docs"]
EXCLUDE_PARTS = {"__pycache__", ".aistudio", ".git", ".pytest_cache", "tests", ".github", "dist", "runs"}
EXCLUDE_SUFFIXES = {".pyc", ".enc", ".key", ".db", ".log"}
EXCLUDE_NAMES = {"accounts.json", "sources.json", "taints.json", ".env", "pid"}
SECRET_PATTERNS = [re.compile(p) for p in [
    r"\bAKIA[0-9A-Z]{16}\b", r"\bsk-[A-Za-z0-9_-]{20,}\b", r"\bghp_[A-Za-z0-9]{36}\b",
    r"-----BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY-----",
]]


def version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def collect() -> list[Path]:
    files: list[Path] = []
    for name in INCLUDE_FILES:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file():
                files.append(p)
    kept = []
    for p in files:
        rel = p.relative_to(ROOT)
        if set(rel.parts) & EXCLUDE_PARTS or p.suffix in EXCLUDE_SUFFIXES or p.name in EXCLUDE_NAMES:
            continue
        kept.append(p)
    return kept


def leaks(p: Path) -> bool:
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return False
    return any(rx.search(text) for rx in SECRET_PATTERNS)


def rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ver = version()
    name = f"the-ai-college-{ver}"
    files = collect()
    bad = [rel(p) for p in files if leaks(p)]
    if bad:
        raise SystemExit(f"refusing to bundle files that look like secrets: {bad}")
    zpath = out / f"{name}.zip"
    manifest = {}
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            arc = f"{name}/{rel(p)}"
            z.write(p, arc)
            manifest[arc] = sha256(p)
    digest = sha256(zpath)
    (out / f"{name}.zip.sha256").write_text(f"{digest}  {zpath.name}\n", encoding="utf-8")
    return {"zip": str(zpath), "sha256": digest, "files": len(files), "version": ver}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    a = ap.parse_args(argv)
    res = build(Path(a.out))
    print(f"built {res['zip']} ({res['files']} files, version {res['version']})")
    print(f"sha256 {res['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

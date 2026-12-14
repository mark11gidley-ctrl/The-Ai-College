"""Scan files for committed secrets. Exit 1 if any match.

  python3 scripts/secret_scan.py --staged     # what a pre-commit hook runs
  python3 scripts/secret_scan.py FILE...
  python3 scripts/secret_scan.py              # every tracked file (what CI runs)

A line containing "secret-scan: ignore" is skipped; use it only for test fixtures.
"""
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = [
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github token", re.compile(r"\bghp_[A-Za-z0-9]{36}\b")),
    ("private key block", re.compile(r"-----BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY-----")),
    ("literal password/secret assignment", re.compile(
        r"(?i)\b(password|passwd|secret|api[_-]?key|token)\s*[:=]\s*['\"][^'\"\s]{8,}['\"]")),
    ("literal AISTUDIO_KEY", re.compile(r"AISTUDIO_KEY\s*=\s*[A-Za-z0-9+/]{43}=")),
]
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".npz", ".npy", ".safetensors", ".pyc", ".db"}


def staged_files() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
                         capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines() if f]


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines() if f]


def scan(paths: list[str]) -> list[str]:
    hits = []
    for name in paths:
        p = Path(name)
        if not p.is_file() or p.suffix.lower() in SKIP_SUFFIXES:
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if "secret-scan: ignore" in line:
                continue
            for label, pat in PATTERNS:
                if pat.search(line):
                    hits.append(f"{name}:{n}: {label}")
    return hits


def main(argv: list[str]) -> int:
    if argv[:1] == ["--staged"]:
        files = staged_files()
    else:
        files = argv or tracked_files()  # no arguments: scan the whole repository, not nothing
    hits = scan(files)
    for h in hits:
        print(h, file=sys.stderr)
    if hits:
        print(f"secret scan: {len(hits)} possible secret(s); commit blocked", file=sys.stderr)
        return 1
    print(f"secret scan: {len(files)} file(s) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

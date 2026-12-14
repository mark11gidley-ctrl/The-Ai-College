"""Print the release notes for a version from CHANGELOG.md.

Uses the section headed `## <version>` if there is one, otherwise the `## Unreleased` section, and
adds a short download note. Used by the release workflow; safe to run locally.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def section(text: str, version: str) -> str:
    parts = re.split(r"(?m)^## ", text)
    by_head = {p.splitlines()[0].strip(): "\n".join(p.splitlines()[1:]).strip() for p in parts[1:] if p.strip()}
    for head, body in by_head.items():
        if head.split()[0] in (version, f"v{version}"):
            return body
    for head, body in by_head.items():
        if head.lower().startswith("unreleased"):
            return body
    return ""


def notes(version: str, changelog: str) -> str:
    body = section(changelog, version) or "See CHANGELOG.md."
    return (f"{body}\n\n"
            "## Download\n\n"
            "Download `ai-hub.exe`, then double-click it. Windows may warn that the app is from an unknown "
            "publisher because it is not code-signed yet; choose More info, then Run anyway. "
            "`ai-hub.exe.sha256` holds its checksum. Start with docs/getting-started.md.\n")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not re.fullmatch(r"\d+\.\d+\.\d+", argv[0]):
        print("usage: release_notes.py 1.0.0", file=sys.stderr)
        return 2
    sys.stdout.write(notes(argv[0], (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

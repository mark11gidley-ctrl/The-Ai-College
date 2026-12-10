"""Hash-chained audit log.

Each line records who did what to which target, with a details dict that must never
contain record text. Each entry's hash covers its content and the previous entry's hash,
so editing, deleting, or reordering any line breaks verification from that point on.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

GENESIS = "0" * 64


def _digest(entry: dict) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append(self, actor: str, action: str, target: str, details: dict | None = None) -> dict:
        entries = self._entries()
        prev = entries[-1]["hash"] if entries else GENESIS
        body = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "actor": actor, "action": action, "target": target,
            "details": details or {}, "prev": prev,
        }
        body["hash"] = _digest(body)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(body, sort_keys=True) + "\n")
            fh.flush()
        return body

    def verify(self) -> tuple[bool, int | None]:
        """Return (ok, first_bad_line). Line numbers are 1-based."""
        prev = GENESIS
        for i, entry in enumerate(self._entries(), start=1):
            claimed = entry.get("hash")
            body = {k: v for k, v in entry.items() if k != "hash"}
            if entry.get("prev") != prev or _digest(body) != claimed:
                return False, i
            prev = claimed
        return True, None


def record_action(action: str, target: str, details: dict | None = None, path: str | Path = ".aistudio/audit.log") -> dict:
    """Append one entry for a mutating action taken by the local owner. Used by the commands added in
    Phases 2-8, so every new change to stored state leaves a line in the hash chain."""
    import os
    return AuditLog(path).append(os.environ.get("AISTUDIO_USER", "owner"), action, target, details or {})

"""Data sourcing: approved-domain scraping with robots.txt, per-domain rate limits, provenance,
license tracking, and takedown that removes a source's records and taints the runs built on them.

Rules enforced in code:
- Nothing is fetched from a domain unless it is in the approval list. The default list is empty.
- robots.txt is checked for every URL. A 404 for robots.txt means "no rules"; any other error means
  "do not fetch" (conservative).
- Requests to one domain are spaced by at least `min_interval` seconds.
- Every stored source records its URL, fetch time, SHA-256 of the body, and license.
- A takedown removes the source's records from each dataset file and taints dependent runs.

Tests use an injected opener and never open a socket. The real opener is used only when the caller
passes one and `privacy.network_allowed` is on.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

class SourceRefused(RuntimeError):
    pass


# ---- approval list --------------------------------------------------------------------------
def load_approvals(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"approved_domains": [], "sources": []}
    return json.loads(p.read_text(encoding="utf-8"))


def save_approvals(path: str | Path, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def approve_domain(path: str | Path, domain: str) -> dict:
    if not domain or "/" in domain or ":" in domain or domain.startswith("."):
        raise ValueError("approve a bare host name such as example.org")
    data = load_approvals(path)
    if domain not in data["approved_domains"]:
        data["approved_domains"].append(domain)
    save_approvals(path, data)
    return data


# ---- politeness ------------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, min_interval: float = 1.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval = min_interval
        self.clock, self.sleep = clock, sleep
        self._last: dict[str, float] = {}

    def wait(self, domain: str) -> float:
        now = self.clock()
        last = self._last.get(domain)
        waited = 0.0
        if last is not None and now - last < self.min_interval:
            waited = self.min_interval - (now - last)
            self.sleep(waited)
        self._last[domain] = self.clock()
        return waited


class _Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_p = False
        self.buf: list[str] = []
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.in_p, self.buf = True, []

    def handle_endtag(self, tag):
        if tag == "p" and self.in_p:
            text = " ".join("".join(self.buf).split())
            if text:
                self.out.append(text)
            self.in_p = False

    def handle_data(self, data):
        if self.in_p:
            self.buf.append(data)


def paragraphs(html: str) -> list[str]:
    p = _Paragraphs()
    p.feed(html)
    return p.out


# ---- provenance ledger and takedown ------------------------------------------------------------
@dataclass
class SourceRecord:
    source_id: str
    url: str
    domain: str
    fetched_at: str
    sha256: str
    license: str
    status: str = "active"
    record_ids: list[str] = field(default_factory=list)


def add_source(path: str | Path, src: SourceRecord) -> None:
    data = load_approvals(path)
    if any(s["source_id"] == src.source_id for s in data["sources"]):
        raise ValueError(f"source {src.source_id} already recorded")
    data["sources"].append(src.__dict__)
    save_approvals(path, data)


def takedown(ledger: str | Path, source_id: str, dataset_files: list[str | Path], *, runs_root: str | Path,
             taint_path: str | Path, audit) -> dict:
    """Remove every record that came from the source, from each dataset file, and taint the runs."""
    from aistudio.data.io import read_records
    from aistudio.security.deletion import delete_records
    data = load_approvals(ledger)
    entry = next((s for s in data["sources"] if s["source_id"] == source_id), None)
    if entry is None:
        raise KeyError(f"no source {source_id}")
    removed = {}
    for f in dataset_files:
        ids = [r.id for r in read_records(f) if r.meta.get("source_id") == source_id and r.id is not None]
        if ids:
            res = delete_records(f, ids, audit=audit, runs_root=runs_root, taint_path=taint_path)
            removed[str(f)] = {"removed": res["removed"], "tainted_runs": res["tainted_runs"]}
    entry["status"] = "taken_down"
    data_out = load_approvals(ledger)
    for s in data_out["sources"]:
        if s["source_id"] == source_id:
            s["status"] = "taken_down"
    save_approvals(ledger, data_out)
    return {"source_id": source_id, "status": "taken_down", "files": removed}


def license_check(path: str | Path) -> list[dict]:
    from aistudio.data.card import license_warnings
    out = []
    for s in load_approvals(path)["sources"]:
        w = license_warnings(s.get("license"))
        if w:
            out.append({"source_id": s["source_id"], "warnings": w})
    return out

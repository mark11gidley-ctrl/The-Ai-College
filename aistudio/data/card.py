"""Dataset cards: a versioned summary written next to a dataset. Stored as JSON and markdown."""
from __future__ import annotations

import datetime as _dt
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from .schema import Record
from .versioning import content_hash

RESTRICTIVE = ("cc-by-nc", "cc-by-nd", "proprietary", "all rights reserved", "non-commercial", "research only")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")


def _length_stats(values: list[int]) -> dict:
    if not values:
        return {"min": 0, "median": 0, "max": 0, "mean": 0}
    return {"min": min(values), "median": statistics.median(values), "max": max(values),
            "mean": round(statistics.fmean(values), 2)}


def license_warnings(license_name: str | None) -> list[str]:
    if not license_name or not license_name.strip():
        return ["license is unknown; treat this data as restricted until it is confirmed"]
    low = license_name.lower()
    return [f"license '{license_name}' looks restrictive ({hit})" for hit in RESTRICTIVE if hit in low]


def build_card(records: list[Record], *, name: str, source: str, license_name: str | None = None,
               transforms: list[str] | None = None, parent_hash: str | None = None) -> dict:
    labels = Counter(r.label for r in records)
    n = len(records)
    chars = [len(r.text) for r in records]
    tokens = [len(r.text.split()) for r in records]
    pii = {"email": sum(bool(_EMAIL.search(r.text)) for r in records),
           "phone_like": sum(bool(_PHONE.search(r.text)) for r in records)}
    return {
        "name": name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "content_hash": content_hash(records),
        "records": n,
        "source": source,
        "license": license_name or "unknown",
        "license_warnings": license_warnings(license_name),
        "transforms": list(transforms or []),
        "lineage": {"parent_hash": parent_hash},
        "class_balance": {k: {"count": v, "share": round(v / n, 4) if n else 0.0} for k, v in sorted(labels.items())},
        "length_chars": _length_stats(chars),
        "length_tokens": _length_stats(tokens),
        "pii_scan": {"records_with_email": pii["email"], "records_with_phone_like": pii["phone_like"],
                     "note": "pattern scan only; a match is a prompt to review, not proof"},
    }


def to_markdown(card: dict) -> str:
    lines = [f"# Dataset card: {card['name']}", "",
             f"- Records: {card['records']}", f"- Source: {card['source']}", f"- License: {card['license']}",
             f"- Content hash: `{card['content_hash']}`", f"- Parent: {card['lineage']['parent_hash'] or 'none'}",
             f"- Transforms: {', '.join(card['transforms']) or 'none'}", "", "## Class balance", "",
             "| Label | Count | Share |", "|---|---:|---:|"]
    lines += [f"| {k} | {v['count']} | {v['share']:.1%} |" for k, v in card["class_balance"].items()]
    lines += ["", "## Length", "", f"- Characters: {card['length_chars']}", f"- Tokens: {card['length_tokens']}",
              "", "## PII scan", "", f"- Emails: {card['pii_scan']['records_with_email']}",
              f"- Phone-like numbers: {card['pii_scan']['records_with_phone_like']}"]
    if card["license_warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in card["license_warnings"]]
    return "\n".join(lines) + "\n"


def write_card(card: dict, out_dir: str | Path) -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    jp, mp = d / "card.json", d / "card.md"
    jp.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(to_markdown(card), encoding="utf-8")
    return jp, mp

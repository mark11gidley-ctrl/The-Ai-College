"""Spend tracker, cost estimator, and cap enforcement.

Categories and monthly caps (defaults: $50 total, split $25 compute / $15 API tokens /
$10 storage; change with a ledger file's "caps" key). Alerts fire at 50%, 80%, and 100%.
At 100% of a category or of the total, new paid actions are refused. Local actions
cost nothing and are always allowed.

The ledger is a JSON file, so it can be inspected and edited by hand.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

class LedgerError(RuntimeError):
    pass


_MAGIC = b"AIS1"
DEFAULT_CAPS = {"compute": 25.0, "api": 15.0, "storage": 10.0}
TOTAL_CAP = 50.0
ALERTS = (0.5, 0.8, 1.0)


def estimate_cost(hours: float = 0.0, hourly_rate: float = 0.0,
                  tokens: int = 0, price_per_mtok: float = 0.0) -> dict[str, float]:
    """Hardware hours times rate, plus tokens times price (per million tokens)."""
    for name, value in (("hours", hours), ("hourly_rate", hourly_rate),
                        ("tokens", tokens), ("price_per_mtok", price_per_mtok)):
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
    compute = hours * hourly_rate
    api = tokens / 1_000_000 * price_per_mtok
    return {"compute": round(compute, 4), "api": round(api, 4), "total": round(compute + api, 4)}


@dataclass
class Decision:
    allowed: bool
    reason: str


class Ledger:
    """With a key, the file is stored encrypted (same format as checkpoints). Without one, it is
    plain JSON, as before. An encrypted file opened without a key is refused, never read as empty."""

    def __init__(self, path: str | Path, key: bytes | None = None):
        self.path = Path(path)
        self.key = key
        self.data: dict[str, Any] = {"caps": dict(DEFAULT_CAPS), "total_cap": TOTAL_CAP, "entries": []}
        if self.path.exists():
            raw = self.path.read_bytes()
            if raw.startswith(_MAGIC):
                if key is None:
                    raise LedgerError(f"{self.path} is encrypted; set AISTUDIO_KEY to open it")
                from aistudio.security.crypto import decrypt_bytes
                raw = decrypt_bytes(raw, key, aad=self.path.name.encode("utf-8"))
            self.data.update(json.loads(raw.decode("utf-8")))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        plain = json.dumps(self.data, indent=2).encode("utf-8")
        if self.key is None:
            self.path.write_bytes(plain)
        else:
            from aistudio.security.crypto import encrypt_bytes
            blob = encrypt_bytes(plain, self.key, aad=self.path.name.encode("utf-8"))
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, self.path)

    def record(self, category: str, amount: float, note: str = "") -> None:
        if category not in self.data["caps"]:
            raise ValueError(f"unknown category {category!r}; use one of {sorted(self.data['caps'])}")
        if amount < 0:
            raise ValueError("amount must be >= 0")
        self.data["entries"].append({
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "category": category, "amount": round(amount, 4), "note": note,
        })
        self.save()

    def spent(self, category: str | None = None) -> float:
        return round(sum(e["amount"] for e in self.data["entries"]
                         if category is None or e["category"] == category), 4)

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"categories": {}, "total": {}}
        for cat, cap in self.data["caps"].items():
            out["categories"][cat] = _line(self.spent(cat), cap)
        out["total"] = _line(self.spent(), self.data["total_cap"])
        return out

    def check(self, estimate: dict[str, float]) -> Decision:
        """Decide whether a paid action with this estimate may start."""
        if estimate.get("total", 0.0) <= 0:
            return Decision(True, "local action: no cost")
        for cat in ("compute", "api"):
            amt = estimate.get(cat, 0.0)
            if amt <= 0:
                continue
            cap = self.data["caps"][cat]
            if self.spent(cat) + amt > cap:
                return Decision(False, f"{cat} cap ${cap:.2f} would be exceeded "
                                       f"(spent ${self.spent(cat):.2f}, estimate ${amt:.2f})")
        total = estimate["total"]
        if self.spent() + total > self.data["total_cap"]:
            return Decision(False, f"total cap ${self.data['total_cap']:.2f} would be exceeded")
        return Decision(True, f"allowed: estimate ${total:.2f}")


def _line(spent: float, cap: float) -> dict[str, Any]:
    frac = spent / cap if cap > 0 else 1.0
    alert = max((a for a in ALERTS if frac >= a), default=None)
    return {"spent": round(spent, 4), "cap": cap, "fraction": round(frac, 4),
            "alert_at": alert, "blocked": frac >= 1.0}

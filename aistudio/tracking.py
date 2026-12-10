"""Experiment tracking in SQLite: runs, metrics, tags, notes, config diffs, and webhook notifications."""
from __future__ import annotations

import json
import sqlite3
import urllib.request
from pathlib import Path
from typing import Any, Callable

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, status TEXT, steps INTEGER, best_val_loss REAL, data_hash TEXT,
  config_hash TEXT, code_commit TEXT, run_dir TEXT, config_json TEXT, environment_json TEXT);
CREATE TABLE IF NOT EXISTS metrics(run_id TEXT, epoch INTEGER, name TEXT, value REAL);
CREATE TABLE IF NOT EXISTS tags(run_id TEXT, tag TEXT, PRIMARY KEY(run_id, tag));
CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, actor TEXT, text TEXT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP);
"""


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(a: dict, b: dict) -> dict[str, list]:
    fa, fb = flatten(a), flatten(b)
    return {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


class Tracker:
    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def ingest(self, run_dir: str | Path) -> str:
        run = Path(run_dir)
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
        run_id = run.name if run.name else str(run)
        self.db.execute("DELETE FROM metrics WHERE run_id=?", (run_id,))
        self.db.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, result["status"], result["steps"], result.get("best_val_loss"), result.get("data_hash"),
             cfg.get("config_hash"), cfg.get("code_commit"), str(run), json.dumps(cfg.get("config", {})),
             json.dumps(cfg.get("environment", {}))))
        history = json.loads((run / "history.json").read_text(encoding="utf-8")) if (run / "history.json").exists() else []
        for row in history:
            for name in ("train_loss", "val_loss", "val_accuracy"):
                if name in row:
                    self.db.execute("INSERT INTO metrics VALUES (?,?,?,?)",
                                    (run_id, row.get("epoch"), name, float(row[name])))
        self.db.commit()
        return run_id

    def search(self, status: str | None = None, tag: str | None = None) -> list[dict]:
        q = "SELECT run_id, status, steps, best_val_loss, data_hash FROM runs"
        args: list = []
        where = []
        if status:
            where.append("status=?"); args.append(status)
        if tag:
            where.append("run_id IN (SELECT run_id FROM tags WHERE tag=?)"); args.append(tag)
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY best_val_loss IS NULL, best_val_loss"
        cols = ["run_id", "status", "steps", "best_val_loss", "data_hash"]
        return [dict(zip(cols, r)) for r in self.db.execute(q, args).fetchall()]

    def tag(self, run_id: str, tag: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO tags VALUES (?,?)", (run_id, tag))
        self.db.commit()

    def note(self, run_id: str, actor: str, text: str) -> None:
        self.db.execute("INSERT INTO notes(run_id, actor, text) VALUES (?,?,?)", (run_id, actor, text))
        self.db.commit()

    def compare(self, a: str, b: str) -> dict:
        ra = self.db.execute("SELECT config_json, best_val_loss FROM runs WHERE run_id=?", (a,)).fetchone()
        rb = self.db.execute("SELECT config_json, best_val_loss FROM runs WHERE run_id=?", (b,)).fetchone()
        if not ra or not rb:
            raise KeyError("both runs must be ingested first")
        return {"config_diff": config_diff(json.loads(ra[0]), json.loads(rb[0])),
                "best_val_loss": [ra[1], rb[1]]}

    def curve(self, run_id: str, name: str) -> list[tuple[int, float]]:
        return self.db.execute("SELECT epoch, value FROM metrics WHERE run_id=? AND name=? ORDER BY epoch",
                               (run_id, name)).fetchall()


def notify(url: str, payload: dict, *, transport: Callable[[str, bytes], int] | None = None,
           timeout: float = 5.0, network_allowed: bool = False) -> int:
    """POST a JSON notification. Only http(s) URLs are accepted. Returns the HTTP status.
    Sends data off the machine, so it is refused unless privacy.network_allowed is true."""
    if not network_allowed:
        raise PermissionError("webhook notifications are off (privacy.network_allowed is false); nothing is sent")
    if not url.startswith(("http://", "https://")):
        raise ValueError("notification URL must be http or https")
    body = json.dumps(payload).encode("utf-8")
    if transport is not None:
        return transport(url, body)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status

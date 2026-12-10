"""CLI for Phase 3 data quality. Every command takes --json, and none edits an input file."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes as E
from aistudio.data import quality as Q
from aistudio.data.io import read_records


def _emit(obj, as_json: bool) -> None:
    print(json.dumps(obj, indent=2, default=str) if as_json else "\n".join(f"{k}: {v}" for k, v in obj.items()))


def add_quality_commands(d) -> None:
    def cmd(name, fn, help_):
        p = d.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true")
        p.set_defaults(fn=lambda a, f=fn: _run(f, a))
        return p

    p = cmd("quality", _quality, "per-example flags written to a new CSV (never edits data)")
    p.add_argument("data"); p.add_argument("--out", required=True)
    p = cmd("noise-review", _noise, "label-noise review: suspect rows to a CSV for a person to decide")
    p.add_argument("data"); p.add_argument("--out", required=True); p.add_argument("--folds", type=int, default=5)
    p = cmd("holdout-lock", _lock, "split and lock the test set digest; refuses to change a lock")
    p.add_argument("data"); p.add_argument("--lock", required=True)
    p.add_argument("--val", type=float, default=0.15); p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p = cmd("holdout-verify", _verify, "check that the current split still matches the lock")
    p.add_argument("data"); p.add_argument("--lock", required=True)
    p.add_argument("--val", type=float, default=0.15); p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p = cmd("map-preview", _map_preview, "preview a column mapping; writes nothing")
    p.add_argument("file"); p.add_argument("--text", required=True); p.add_argument("--label", required=True)
    p.add_argument("--id", default=None)
    p = cmd("map-write", _map_write, "write a mapped file to a NEW JSONL")
    p.add_argument("file"); p.add_argument("--text", required=True); p.add_argument("--label", required=True)
    p.add_argument("--id", default=None); p.add_argument("--out", required=True)
    p = cmd("queue-labels", _queue_labels, "turn a labelled queue CSV into NEW records")
    p.add_argument("queue"); p.add_argument("--out", required=True)


def _mapping(a) -> dict:
    m = {"text": a.text, "label": a.label}
    if a.id:
        m["id"] = a.id
    return m


def _run(fn, a) -> int:
    try:
        _emit(fn(a), a.json)
        return E.OK
    except (FileExistsError, Q.SafetyRefusal) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return E.BLOCKED
    except ValueError as exc:
        print(f"validation: {exc}", file=sys.stderr)
        return E.VALIDATION
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return E.USER_ERROR


def _audit(action, target, details=None):
    from aistudio.security.audit import record_action
    record_action(action, str(target), details or {})


def _quality(a):
    from aistudio.security.gate import gate
    gate("train", a.out)
    out = Q.write_quality_report(read_records(a.data), a.out)
    _audit("data.quality", a.out, {"records": out["records"]})
    return out


def _noise(a):
    from aistudio.security.gate import gate
    gate("train", a.out)
    out = Q.label_noise_review(read_records(a.data), a.out, n_folds=a.folds)
    _audit("data.noise_review", a.out, {"suspect": out["suspect"]})
    return out


def _lock(a):
    from aistudio.security.gate import gate
    gate("train", a.lock)
    s = Q.lock_holdout(read_records(a.data), a.lock, val=a.val, test=a.test, seed=a.seed)
    _audit("data.holdout_lock", a.lock, {"test_size": len(s.test)})
    return {"lock": a.lock, "test_size": len(s.test), "train_size": len(s.train)}


def _verify(a):
    return Q.verify_holdout(read_records(a.data), a.lock, val=a.val, test=a.test, seed=a.seed)


def _map_preview(a):
    return Q.map_preview(a.file, _mapping(a))


def _map_write(a):
    from aistudio.security.gate import gate
    gate("train", a.out)
    out = Q.map_write(a.file, _mapping(a), a.out)
    _audit("data.map_write", a.out, {"records": out["records"]})
    return out


def _queue_labels(a):
    from aistudio.security.gate import gate
    gate("train", a.out)
    out = Q.labelled_from_queue(a.queue, a.queue, a.out)
    _audit("data.queue_labels", a.out, {"labelled": out["labelled"]})
    return out


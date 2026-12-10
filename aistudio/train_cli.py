"""CLI: lr-find and curves. Both take --json and use the shared exit codes."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes as E
from aistudio.train_tools import curves, find_lr


def add_train_tool_commands(sub) -> None:
    lf = sub.add_parser("lr-find", help="learning-rate range test; writes a CSV and a suggestion")
    lf.add_argument("--profile", default="balanced")
    lf.add_argument("--data", required=True)
    lf.add_argument("--out", required=True, help="CSV path to write")
    lf.add_argument("--steps", type=int, default=40)
    lf.add_argument("--json", action="store_true")
    lf.set_defaults(fn=_lr_find)

    cv = sub.add_parser("curves", help="per-epoch curves and early-stopping position for a run")
    cv.add_argument("run_dir")
    cv.add_argument("--out", help="optional CSV path")
    cv.add_argument("--json", action="store_true")
    cv.set_defaults(fn=_curves)


def _emit(obj, as_json: bool) -> None:
    print(json.dumps(obj, indent=2, default=str) if as_json else "\n".join(f"{k}: {v}" for k, v in obj.items()))


def _lr_find(a) -> int:
    from aistudio.security.gate import gate
    gate("train", a.out)
    try:
        _emit(find_lr(a.profile, a.data, a.out, steps=a.steps), a.json)
        return E.OK
    except FileNotFoundError as exc:
        print(f"lr-find: {exc}", file=sys.stderr)
        return E.USER_ERROR
    except ValueError as exc:
        print(f"lr-find: {exc}", file=sys.stderr)
        return E.VALIDATION


def _curves(a) -> int:
    try:
        _emit(curves(a.run_dir, a.out), a.json)
        return E.OK
    except (FileNotFoundError, ValueError) as exc:
        print(f"curves: {exc}", file=sys.stderr)
        return E.USER_ERROR

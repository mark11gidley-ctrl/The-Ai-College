"""CLI: experiment table and exports, holdout leaderboard, report notebook, scheduled retrain checks."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes

TRACK = Path(".aistudio") / "tracking.db"
RETRAIN_STATE = Path(".aistudio") / "retrain_state.json"


def _table(a) -> int:
    from aistudio.experiments import export_table, run_table
    from aistudio.security.gate import gate
    from aistudio.tracking import Tracker
    gate("read", "experiments")
    rows = run_table(Tracker(TRACK), status=a.status, tag=a.tag)
    if a.out:
        n = export_table(rows, a.format, a.out)
        print(json.dumps({"exported": n, "out": a.out}, indent=2))
    else:
        print(json.dumps(rows, indent=2, default=str))
    return exitcodes.OK


def _leaderboard(a) -> int:
    from aistudio.experiments import leaderboard
    from aistudio.security.gate import gate
    gate("read", "leaderboard")
    dirs = [p for p in Path(a.runs).iterdir() if p.is_dir()] if Path(a.runs).exists() else []
    print(json.dumps(leaderboard(dirs, a.holdout_hash, metric=a.metric), indent=2))
    return exitcodes.OK


def _notebook(a) -> int:
    from aistudio.experiments import notebook_for_run
    from aistudio.security.gate import gate
    gate("read", a.run_dir)
    p = notebook_for_run(a.run_dir, a.out)
    print(json.dumps({"notebook": str(p)}, indent=2))
    return exitcodes.OK


def _retrain_check(a) -> int:
    from aistudio.retrain import check
    from aistudio.security.gate import gate
    gate("read", a.run_dir)
    res = check(a.run_dir, a.data, RETRAIN_STATE, max_runs_per_day=a.max_per_day)
    print(json.dumps(res, indent=2))
    return res["exit_code"]


def _retrain_record(a) -> int:
    from aistudio.retrain import record_run
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", "retrain")
    record_run(RETRAIN_STATE)
    record_action("retrain.record", str(RETRAIN_STATE), {})
    print(json.dumps({"recorded": True}, indent=2))
    return exitcodes.OK


def add_experiment_commands(sub) -> None:
    ex = sub.add_parser("experiments", help="run table, exports, leaderboard, notebook").add_subparsers(
        dest="action", required=True)
    t = ex.add_parser("table"); t.add_argument("--status"); t.add_argument("--tag")
    t.add_argument("--format", choices=["json", "csv", "markdown"], default="json"); t.add_argument("-o", "--out")
    t.set_defaults(fn=_table)
    lb = ex.add_parser("leaderboard", help="holdout-verified runs only")
    lb.add_argument("runs"); lb.add_argument("--holdout-hash", required=True)
    lb.add_argument("--metric", default="accuracy"); lb.set_defaults(fn=_leaderboard)
    nb = ex.add_parser("notebook"); nb.add_argument("run_dir"); nb.add_argument("-o", "--out", required=True)
    nb.set_defaults(fn=_notebook)

    rt = sub.add_parser("retrain", help="scheduled retraining checks").add_subparsers(dest="action", required=True)
    rc = rt.add_parser("check", help="exit 0 retrain, 1 not needed, 3 blocked by budget")
    rc.add_argument("run_dir"); rc.add_argument("data"); rc.add_argument("--max-per-day", type=int, default=1)
    rc.set_defaults(fn=_retrain_check)
    rr = rt.add_parser("record", help="log that a retrain was started"); rr.set_defaults(fn=_retrain_record)

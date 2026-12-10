"""CLI for explanations and monitoring:
  explain text RUN TEXT [--top N]            why one text gets its label
  explain global RUN [--top N] [--corpus F]  largest-weight features per class
  explain errors RUN DATA -o OUT [--all]     error-analysis export (JSONL)
  monitor reference RUN DATA                 save a reference profile inside the run
  monitor drift RUN DATA [--fail-on-alert]   PSI and KS against the saved reference
  monitor prune LOG --days N                 drop prediction-log lines older than N days
Reads need `read`; writing a reference needs `eval`; pruning deletes data so it needs `delete`."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes


def _explain_text(a) -> int:
    from aistudio.explain import explain_text
    from aistudio.security.gate import gate
    gate("read", "explain")
    print(json.dumps(explain_text(a.run_dir, a.text, top=a.top), indent=2))
    return exitcodes.OK


def _explain_global(a) -> int:
    from aistudio.explain import global_importance
    from aistudio.security.gate import gate
    gate("read", "explain")
    corpus = None
    if a.corpus:
        corpus = [r.text for r in _records(a.corpus, a)]
    print(json.dumps(global_importance(a.run_dir, top=a.top, corpus=corpus), indent=2))
    return exitcodes.OK


def _explain_errors(a) -> int:
    from aistudio.explain import error_rows, error_summary, write_error_export
    from aistudio.security.gate import gate
    gate("read", "errors")
    recs = _records(a.data, a)
    rows = error_rows(a.run_dir, recs)
    written = write_error_export(rows, a.output, only_wrong=not a.all)
    print(json.dumps({"summary": error_summary(rows), "written": written, "output": str(a.output)}, indent=2))
    return exitcodes.OK


def _monitor_reference(a) -> int:
    from aistudio.monitor import build_reference
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("eval", f"reference:{a.run_dir}")
    recs = _records(a.data, a)
    try:
        out = build_reference(a.run_dir, [r.text for r in recs])
    except ValueError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_action("monitor.reference", str(a.run_dir), {"n": len(recs)})
    print(json.dumps({"reference": str(out), "n": len(recs)}, indent=2))
    return exitcodes.OK


def _monitor_drift(a) -> int:
    from aistudio.monitor import drift_report
    from aistudio.security.gate import gate
    gate("read", "drift")
    recs = _records(a.data, a)
    try:
        rep = drift_report(a.run_dir, [r.text for r in recs])
    except FileNotFoundError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    print(json.dumps(rep, indent=2))
    if a.fail_on_alert and rep.get("alerts"):
        return exitcodes.BLOCKED
    return exitcodes.OK


def _monitor_prune(a) -> int:
    from aistudio.monitor import prune
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("delete", str(a.log))
    removed = prune(a.log, a.days)
    record_action("monitor.prune", str(a.log), {"days": a.days, "removed": removed})
    print(json.dumps({"removed": removed}, indent=2))
    return exitcodes.OK


def _records(path, a):
    from aistudio.cli import _read
    recs, _meta = _read(Path(path), a, "read_for_monitor")
    return recs


def add_explain_commands(sub) -> None:
    ex = sub.add_parser("explain", help="explain predictions and errors").add_subparsers(dest="action", required=True)
    t = ex.add_parser("text"); t.add_argument("run_dir"); t.add_argument("text")
    t.add_argument("--top", type=int, default=10); t.set_defaults(fn=_explain_text)
    g = ex.add_parser("global"); g.add_argument("run_dir"); g.add_argument("--top", type=int, default=10)
    g.add_argument("--corpus", default=None, help="a dataset whose n-grams name the buckets")
    g.set_defaults(fn=_explain_global)
    e = ex.add_parser("errors"); e.add_argument("run_dir"); e.add_argument("data")
    e.add_argument("-o", "--output", required=True); e.add_argument("--all", action="store_true",
                                                                   help="export every row, not only wrong ones")
    e.set_defaults(fn=_explain_errors)

    mo = sub.add_parser("monitor", help="drift and prediction logging").add_subparsers(dest="action", required=True)
    r = mo.add_parser("reference"); r.add_argument("run_dir"); r.add_argument("data")
    r.set_defaults(fn=_monitor_reference)
    d = mo.add_parser("drift"); d.add_argument("run_dir"); d.add_argument("data")
    d.add_argument("--fail-on-alert", action="store_true"); d.set_defaults(fn=_monitor_drift)
    p = mo.add_parser("prune"); p.add_argument("log"); p.add_argument("--days", type=float, required=True)
    p.set_defaults(fn=_monitor_prune)

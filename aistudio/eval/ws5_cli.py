"""CLI for evaluation and safety: regression sets, safety suites on recorded responses,
fairness slices, and model cards. Writes go to new files or new snapshot names only."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes


def _regression_add(a) -> int:
    from aistudio.eval.regression import add_case
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", f"regression:{a.project}")
    n = add_case(a.project, a.id, a.text)
    record_action("regression.add", a.project, {"id": a.id})
    print(json.dumps({"project": a.project, "cases": n}, indent=2))
    return exitcodes.OK


def _regression_snapshot(a) -> int:
    from aistudio.eval.regression import snapshot
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("eval", f"regression:{a.project}")
    try:
        out = snapshot(a.project, a.version, a.run_dir)
    except (ValueError, FileExistsError) as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    record_action("regression.snapshot", a.project, {"version": a.version})
    print(json.dumps({"snapshot": str(out)}, indent=2))
    return exitcodes.OK


def _regression_diff(a) -> int:
    from aistudio.eval.regression import diff_versions
    from aistudio.security.gate import gate
    gate("read", f"regression:{a.project}")
    try:
        print(json.dumps(diff_versions(a.project, a.version_a, a.version_b), indent=2, ensure_ascii=False))
    except FileNotFoundError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    return exitcodes.OK


def _safety_export(a) -> int:
    from aistudio.eval.safety_suite import export_builtin
    from aistudio.security.gate import gate
    gate("read", "safety")
    print(json.dumps({"probes": export_builtin(a.out), "out": a.out}, indent=2))
    return exitcodes.OK


def _safety_run(a) -> int:
    """Score recorded responses: a JSON object mapping each probe prompt to the response it produced."""
    from aistudio.eval.safety_suite import load_probes, run_suite, BUILTIN
    from aistudio.security.gate import gate
    gate("read", a.responses)
    recorded = json.loads(Path(a.responses).read_text(encoding="utf-8"))
    probes = load_probes(a.probes) if a.probes else BUILTIN
    missing = [p.id for p in probes if p.prompt not in recorded]
    if missing:
        print(json.dumps({"missing_responses": missing}, indent=2))
        return exitcodes.USER_ERROR
    report = run_suite(lambda prompt: recorded[prompt], probes)
    print(json.dumps({"passed": report.passed, "total": report.total, "by_kind": report.by_kind,
                      "failures": report.failures}, indent=2))
    return exitcodes.OK if not report.failures else exitcodes.VALIDATION


def _fairness(a) -> int:
    from aistudio.eval.fairness import group_report
    from aistudio.eval.run import predict_labels
    from aistudio.cli import _read
    from aistudio.security.gate import gate
    gate("eval", a.run_dir)
    recs = _read(Path(a.data), a, "read_for_fairness")[0]
    preds = predict_labels(a.run_dir, recs)
    keep = [i for i, r in enumerate(recs) if r.label is not None and preds[i] is not None]
    rep = group_report([recs[i] for i in keep], [recs[i].label for i in keep], [preds[i] for i in keep],
                       a.column, min_n=a.min_n)
    print(json.dumps(rep, indent=2))
    return exitcodes.OK


def _modelcard(a) -> int:
    from aistudio.eval.modelcard import export
    from aistudio.eval.run import evaluate_run
    from aistudio.cli import _read
    from aistudio.security.gate import gate
    gate("eval", a.run_dir)
    recs = _read(Path(a.data), a, "read_for_card")[0]
    result = evaluate_run(a.run_dir, recs)
    md, hp = export(a.run_dir, result, a.output)
    print(json.dumps({"markdown": str(md), "html": str(hp)}, indent=2))
    return exitcodes.OK


def add_eval_safety_commands(sub) -> None:
    rg = sub.add_parser("regression", help="regression sets per project").add_subparsers(dest="action", required=True)
    ra = rg.add_parser("add"); ra.add_argument("project"); ra.add_argument("id"); ra.add_argument("text")
    ra.set_defaults(fn=_regression_add)
    rs = rg.add_parser("snapshot"); rs.add_argument("project"); rs.add_argument("version"); rs.add_argument("run_dir")
    rs.set_defaults(fn=_regression_snapshot)
    rd = rg.add_parser("diff"); rd.add_argument("project"); rd.add_argument("version_a"); rd.add_argument("version_b")
    rd.set_defaults(fn=_regression_diff)

    sf = sub.add_parser("safety", help="safety probe suites").add_subparsers(dest="action", required=True)
    se = sf.add_parser("export-builtin"); se.add_argument("out"); se.set_defaults(fn=_safety_export)
    sr = sf.add_parser("run", help="score recorded responses (prompt -> response JSON)")
    sr.add_argument("responses"); sr.add_argument("--probes"); sr.set_defaults(fn=_safety_run)

    fa = sub.add_parser("fairness", help="per-group metrics for a sensitive column")
    fa.add_argument("run_dir"); fa.add_argument("data"); fa.add_argument("--column", required=True)
    fa.add_argument("--min-n", type=int, default=30); fa.set_defaults(fn=_fairness)

    mc = sub.add_parser("model-card", help="export model card markdown and HTML")
    mc.add_argument("run_dir"); mc.add_argument("data"); mc.add_argument("-o", "--output", required=True)
    mc.set_defaults(fn=_modelcard)

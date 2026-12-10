"""CLI wiring for the data tools. Output is JSON when --json is given."""
from __future__ import annotations

import json
import sys

from aistudio.data import tools as T


def _out(obj, as_json: bool) -> None:
    print(json.dumps(obj, indent=2, default=str) if as_json else json.dumps(obj, indent=2, default=str))


def add_data_commands(d) -> None:
    from aistudio.data.platform_cli import add_platform_data_commands
    add_platform_data_commands(d)
    i = d.add_parser("inspect", help="counts, labels, lengths, duplicates, encoding"); i.add_argument("file")
    i.add_argument("--json", action="store_true"); i.set_defaults(fn=_inspect)
    s = d.add_parser("split", help="seeded split to a folder, with hashes"); s.add_argument("file")
    s.add_argument("--seed", type=int, required=True); s.add_argument("--out", required=True)
    s.add_argument("--val", type=float, default=0.15); s.add_argument("--test", type=float, default=0.15)
    s.set_defaults(fn=_split)
    dd = d.add_parser("dedupe", help="report exact and near duplicates (never removes rows)")
    dd.add_argument("file"); dd.add_argument("--report", required=True); dd.add_argument("--threshold", type=float, default=0.85)
    dd.set_defaults(fn=_dedupe)
    rd = d.add_parser("redact", help="write a redacted copy (original is not modified)")
    rd.add_argument("file"); rd.add_argument("--out", required=True); rd.set_defaults(fn=_redact)
    sm = d.add_parser("sample", help="stratified sample"); sm.add_argument("file"); sm.add_argument("-n", type=int, required=True)
    sm.add_argument("--seed", type=int, default=0); sm.add_argument("--out", required=True); sm.set_defaults(fn=_sample)
    ic = d.add_parser("import-csv", help="CSV to JSONL with a column mapping")
    ic.add_argument("file"); ic.add_argument("--text", required=True); ic.add_argument("--label", required=True)
    ic.add_argument("--id", dest="id_col"); ic.add_argument("--out", required=True); ic.set_defaults(fn=_import_csv)
    lk = d.add_parser("leakage", help="fail if validation or test text appears in training")
    lk.add_argument("train"); lk.add_argument("val"); lk.add_argument("test"); lk.set_defaults(fn=_leakage)
    df = d.add_parser("diff", help="compare two dataset files by id"); df.add_argument("a"); df.add_argument("b")
    df.set_defaults(fn=_diff)
    vr = d.add_parser("version", help="record a dataset version in a history file")
    vr.add_argument("file"); vr.add_argument("--history", required=True); vr.add_argument("--note", default="")
    vr.set_defaults(fn=_version)
    lq = d.add_parser("label-queue", help="rank examples the model is least sure about, to a CSV")
    lq.add_argument("run_dir"); lq.add_argument("file"); lq.add_argument("--out", required=True)
    lq.add_argument("-n", type=int, default=50); lq.set_defaults(fn=_label_queue)


def _inspect(a) -> int:
    _out(T.inspect(a.file), a.json)
    return 0


def _split(a) -> int:
    _out(T.split_to_folder(a.file, a.out, seed=a.seed, val=a.val, test=a.test), True)
    return 0


def _dedupe(a) -> int:
    _out(T.dedupe_report(a.file, a.report, threshold=a.threshold), True)
    return 0


def _redact(a) -> int:
    try:
        _out(T.redact_copy(a.file, a.out), True)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _sample(a) -> int:
    from aistudio.data.io import write_jsonl
    recs = T.stratified_sample(a.file, a.n, a.seed)
    write_jsonl(recs, a.out)
    print(json.dumps({"out": a.out, "records": len(recs)}))
    return 0


def _import_csv(a) -> int:
    _out(T.import_csv(a.file, a.out, text=a.text, label=a.label, id_col=a.id_col), True)
    return 0


def _leakage(a) -> int:
    try:
        _out(T.leakage(a.train, a.val, a.test), True)
    except T.LeakageFound as exc:
        print(f"leakage blocked: {exc}", file=sys.stderr)
        return 3
    return 0


def _diff(a) -> int:
    _out(T.diff(a.a, a.b), True)
    return 0


def _version(a) -> int:
    _out(T.record_version(a.file, a.history, a.note), True)
    return 0


def _label_queue(a) -> int:
    _out(T.label_queue(a.run_dir, a.file, a.out, a.n), True)
    return 0

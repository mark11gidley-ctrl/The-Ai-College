"""CLI for model tools: card, explain, calibrate, report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from aistudio.data import read_records


def add_model_commands(sub) -> None:
    m = sub.add_parser("model", help="model tools: card, explain, calibrate, report").add_subparsers(dest="action", required=True)
    c = m.add_parser("card"); c.add_argument("run_dir"); c.add_argument("--out"); c.add_argument("--demo", action="store_true")
    c.set_defaults(fn=_card)
    e = m.add_parser("explain"); e.add_argument("run_dir"); e.add_argument("--text", required=True)
    e.add_argument("-k", type=int, default=8); e.set_defaults(fn=_explain)
    cal = m.add_parser("calibrate"); cal.add_argument("run_dir"); cal.add_argument("--val", required=True)
    cal.set_defaults(fn=_calibrate)
    r = m.add_parser("report"); r.add_argument("run_dir"); r.add_argument("data"); r.add_argument("--out", required=True)
    r.add_argument("--format", choices=("html", "markdown"), default="html")
    r.add_argument("--val", default=None, help="validation file; adds a calibration section (markdown)")
    r.set_defaults(fn=_report)


def _card(a) -> int:
    from aistudio.eval.report import model_card
    text = model_card(a.run_dir, demo_data=a.demo)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        print(text)
    return 0


def _explain(a) -> int:
    from aistudio.eval.report import explain
    print(json.dumps(explain(a.run_dir, a.text, a.k), indent=2))
    return 0


def _calibrate(a) -> int:
    from aistudio.eval.report import calibrate
    print(json.dumps(calibrate(a.run_dir, read_records(a.val)), indent=2))
    return 0


def _report(a) -> int:
    from aistudio.eval.report import html_report, per_class
    recs = read_records(a.data)
    if a.format == "html":
        path = html_report(a.run_dir, recs, a.out)
        print(f"wrote {path}")
        return 0
    from aistudio.eval.advanced import markdown_report
    if a.format == "markdown":
        from aistudio.data.io import read_records as _rr  # validation split is optional for the markdown report
        print(f"wrote {markdown_report(a.run_dir, recs, a.out, val=_rr(a.val) if getattr(a, 'val', None) else None)}")
        return 0
    from aistudio.eval.run import predict_probs
    import numpy as np
    labels = json.loads((Path(a.run_dir) / "result.json").read_text(encoding="utf-8"))["labels"]
    probs, _ = predict_probs(a.run_dir, recs)
    lid = {lab: i for i, lab in enumerate(labels)}
    known = [(i, r) for i, r in enumerate(recs) if r.label in lid]
    y = np.array([lid[r.label] for _, r in known], dtype=np.int64)
    pred = np.array([int(np.argmax(probs[i])) for i, _ in known], dtype=np.int64)
    pc = per_class(y, pred, labels)
    lines = ["| label | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['precision']} | {v['recall']} | {v['f1']} | {v['support']} |" for k, v in pc.items()]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0

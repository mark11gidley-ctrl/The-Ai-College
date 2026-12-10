"""CLI: compare-stats (paired bootstrap between two runs) and slices (accuracy by length bucket)."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes as E
from aistudio.data import read_records


def add_advanced_eval_commands(sub) -> None:
    cs = sub.add_parser("compare-stats", help="paired bootstrap significance between two runs")
    cs.add_argument("run_a"); cs.add_argument("run_b"); cs.add_argument("data")
    cs.add_argument("--resamples", type=int, default=2000); cs.add_argument("--seed", type=int, default=0)
    cs.add_argument("--json", action="store_true"); cs.set_defaults(fn=_compare_stats)

    sl = sub.add_parser("slices", help="accuracy and macro-F1 by slice (length bucket)")
    sl.add_argument("run_dir"); sl.add_argument("data"); sl.add_argument("--json", action="store_true")
    sl.set_defaults(fn=_slices)


def _emit(obj, as_json):
    print(json.dumps(obj, indent=2, default=str) if as_json else "\n".join(f"{k}: {v}" for k, v in obj.items()))


def _compare_stats(a) -> int:
    from aistudio.eval.advanced import compare_runs
    try:
        _emit(compare_runs(a.run_a, a.run_b, read_records(a.data), n_resamples=a.resamples, seed=a.seed), a.json)
        return E.OK
    except ValueError as exc:
        print(f"compare-stats: {exc}", file=sys.stderr)
        return E.VALIDATION
    except FileNotFoundError as exc:
        print(f"compare-stats: {exc}", file=sys.stderr)
        return E.USER_ERROR


def _slices(a) -> int:
    import numpy as np
    from aistudio.eval.advanced import length_bucket, slice_metrics
    from aistudio.eval.run import predict_labels
    try:
        recs = read_records(a.data)
        labels = json.loads(open(f"{a.run_dir}/result.json", encoding="utf-8").read())["labels"]
        lid = {l: i for i, l in enumerate(labels)}
        pred = predict_labels(a.run_dir, recs)
        known = [i for i, r in enumerate(recs) if r.label in lid]
        y = np.array([lid[recs[i].label] for i in known])
        p = np.array([lid.get(pred[i], -1) for i in known])
        out = slice_metrics([recs[i] for i in known], y, p, lambda r: length_bucket(r.text))
        _emit({"by": "length", "slices": out}, a.json)
        return E.OK
    except FileNotFoundError as exc:
        print(f"slices: {exc}", file=sys.stderr)
        return E.USER_ERROR

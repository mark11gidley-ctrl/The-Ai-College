"""Phase 4 evaluation: slice metrics, paired-bootstrap significance between two runs, a calibration
comparison (before and after temperature scaling, with the temperature fitted on validation only),
and a Markdown report. Read-only with respect to runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from aistudio.data.schema import Record
from aistudio.eval.report import _softmax, fit_temperature, per_class, reliability, _nll
from aistudio.eval.run import predict_labels, predict_probs


def length_bucket(text: str) -> str:
    n = len(text.split())
    return "short (<5 words)" if n < 5 else ("medium (5-20 words)" if n <= 20 else "long (>20 words)")


def _macro_f1(y: np.ndarray, p: np.ndarray, labels: list[int]) -> float:
    f1s = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def slice_metrics(recs: list[Record], y: np.ndarray, pred: np.ndarray, by: Callable[[Record], str]) -> dict[str, Any]:
    """Accuracy and macro-F1 for each slice. `by` maps a record to a slice name, e.g. length_bucket or a meta tag."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        groups.setdefault(by(r), []).append(i)
    out = {}
    for name, idx in sorted(groups.items()):
        idx = np.array(idx)
        yy, pp = y[idx], pred[idx]
        labs = sorted(set(yy.tolist()) | set(pp.tolist()))
        out[name] = {"n": int(idx.size), "accuracy": round(float((yy == pp).mean()), 4),
                     "macro_f1": round(_macro_f1(yy, pp, labs), 4)}
    return out


def paired_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, n_resamples: int = 2000,
                     seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap on per-example accuracy difference (A minus B) over the same examples."""
    if not (len(y) == len(pred_a) == len(pred_b)):
        raise ValueError("paired bootstrap needs the same examples for both runs")
    if len(y) == 0:
        raise ValueError("paired bootstrap needs at least one example")
    diff = (pred_a == y).astype(float) - (pred_b == y).astype(float)
    rng = np.random.RandomState(seed)
    n = len(diff)
    idx = rng.randint(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_le = float((means <= 0).mean())
    p_ge = float((means >= 0).mean())
    p_two = min(1.0, 2 * min(p_le, p_ge))
    return {"n": n, "accuracy_diff": round(float(diff.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(p_two, 4), "resamples": n_resamples, "seed": seed,
            "significant_at_0.05": bool(lo > 0 or hi < 0)}


def compare_runs(run_a: str | Path, run_b: str | Path, recs: list[Record], *, n_resamples: int = 2000,
                 seed: int = 0) -> dict[str, Any]:
    labels_a = json.loads((Path(run_a) / "result.json").read_text(encoding="utf-8"))["labels"]
    labels_b = json.loads((Path(run_b) / "result.json").read_text(encoding="utf-8"))["labels"]
    if labels_a != labels_b:
        raise ValueError("runs have different label sets; compare runs trained on the same labels")
    pa = predict_labels(run_a, recs)
    pb = predict_labels(run_b, recs)
    known = [i for i, r in enumerate(recs) if r.label in labels_a]
    lid = {l: i for i, l in enumerate(labels_a)}
    y = np.array([lid[recs[i].label] for i in known])
    fa = np.array([lid.get(pa[i], -1) for i in known])
    fb = np.array([lid.get(pb[i], -1) for i in known])
    res = paired_bootstrap(y, fa, fb, n_resamples=n_resamples, seed=seed)
    res.update(run_a=Path(run_a).name, run_b=Path(run_b).name, scored_examples=len(known),
               unscored=len(recs) - len(known))
    return res


def calibration_comparison(run_dir: str | Path, val: list[Record], test: list[Record], bins: int = 10) -> dict[str, Any]:
    """Temperature fitted on validation, then ECE and NLL on test, before and after scaling. Writes nothing."""
    labels = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))["labels"]
    lid = {l: i for i, l in enumerate(labels)}
    out = {}
    for name, recs in (("val", val), ("test", test)):
        probs, _ = predict_probs(run_dir, recs)
        keep = [i for i, r in enumerate(recs) if r.label in lid]
        y = np.array([lid[recs[i].label] for i in keep], dtype=np.int64)
        out[name] = (np.log(np.clip(probs[keep], 1e-12, 1.0)), y)
    T = fit_temperature(*out["val"])
    logits, y = out["test"]
    before = {"ece": reliability(_softmax(logits), y, bins)["ece"], "nll": round(_nll(logits, y, 1.0), 4)}
    after = {"ece": reliability(_softmax(logits / T), y, bins)["ece"], "nll": round(_nll(logits, y, T), 4)}
    return {"temperature_fitted_on": "validation", "temperature": round(T, 4), "test_examples": int(y.size),
            "before": before, "after": after,
            "improved": after["ece"] < before["ece"]}


def markdown_report(run_dir: str | Path, recs: list[Record], out_path: str | Path, *, val: list[Record] | None = None) -> Path:
    from aistudio.eval.report import model_card, top_confusions
    run = Path(run_dir)
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    lid = {l: i for i, l in enumerate(labels)}
    pred = predict_labels(run, recs)
    known = [i for i, r in enumerate(recs) if r.label in lid]
    y = np.array([lid[recs[i].label] for i in known])
    p = np.array([lid.get(pred[i], -1) for i in known])
    lines = ["# Evaluation report", "", model_card(run), "", "## Per-class metrics", ""]
    lines.append("| label | precision | recall | f1 | support |")
    lines.append("|---|---|---|---|---|")
    for lab, m in per_class(y, p, labels).items():
        lines.append(f"| {lab} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")
    lines += ["", "## Top confusions", ""]
    for c in top_confusions(y, p, labels, k=5):
        lines.append(f"- {c['true']} -> {c['predicted']}: {c['count']}")
    lines += ["", "## Slices by length", "", "| slice | n | accuracy | macro-F1 |", "|---|---|---|---|"]
    for name, m in slice_metrics([recs[i] for i in known], y, p, lambda r: length_bucket(r.text)).items():
        lines.append(f"| {name} | {m['n']} | {m['accuracy']} | {m['macro_f1']} |")
    if val is not None:
        cal = calibration_comparison(run, val, recs)
        lines += ["", "## Calibration (temperature fitted on validation)", "",
                  f"- temperature: {cal['temperature']}",
                  f"- test ECE before: {cal['before']['ece']}, after: {cal['after']['ece']}",
                  f"- test NLL before: {cal['before']['nll']}, after: {cal['after']['nll']}"]
    out = Path(out_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out

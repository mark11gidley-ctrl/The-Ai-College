"""Evaluation detail, calibration, explanations, model cards and reports.

Everything here reads a finished run. Calibration writes a NEW file per version and never touches
the model or its original weights.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from aistudio.config import RunConfig
from aistudio.data import Record
from aistudio.eval.metrics import accuracy, confusion_matrix, macro_f1
from aistudio.eval.run import predict_probs
from aistudio.text import ngrams, stable_hash


def per_class(y: np.ndarray, pred: np.ndarray, labels: list[str]) -> dict[str, dict[str, float]]:
    cm = confusion_matrix(y, pred, len(labels))
    out = {}
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[lab] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4), "f1": round(float(f1), 4),
                    "support": int(cm[i, :].sum())}
    return out


def top_confusions(y: np.ndarray, pred: np.ndarray, labels: list[str], k: int = 5) -> list[dict]:
    cm = confusion_matrix(y, pred, len(labels))
    pairs = [(cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
    return [{"true": t, "predicted": p, "count": int(c)} for c, t, p in sorted(pairs, reverse=True)[:k]]


def error_analysis(recs: list[Record], probs: np.ndarray, labels: list[str], k: int = 5) -> dict[str, list]:
    lid = {lab: i for i, lab in enumerate(labels)}
    known = [(i, r) for i, r in enumerate(recs) if r.label in lid]
    if not known:
        return {"worst": [], "near_boundary": []}
    true_p = np.array([probs[i, lid[r.label]] for i, r in known])
    srt = np.sort(probs[[i for i, _ in known]], axis=1)
    margin = srt[:, -1] - srt[:, -2]
    worst = np.argsort(true_p)[:k]
    boundary = np.argsort(margin)[:k]

    def row(j):
        i, r = known[j]
        return {"id": r.id, "label": r.label, "predicted": labels[int(np.argmax(probs[i]))],
                "p_true": round(float(true_p[j]), 4), "text": r.text[:200]}
    return {"worst": [row(j) for j in worst], "near_boundary": [row(j) for j in boundary]}


def reliability(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, Any]:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            gap = abs(conf[m].mean() - correct[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(m.sum()),
                         "confidence": round(float(conf[m].mean()), 4), "accuracy": round(float(correct[m].mean()), 4)})
    return {"ece": round(float(ece), 4), "bins": rows}


def _nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Golden-section search for the temperature that minimises validation NLL."""
    lo, hi = math.log(0.05), math.log(20.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = _nll(logits, y, math.exp(c)), _nll(logits, y, math.exp(d))
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = _nll(logits, y, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = _nll(logits, y, math.exp(d))
    return math.exp((a + b) / 2)


def calibrate(run_dir: str | Path, val_records: list[Record]) -> dict[str, Any]:
    """Temperature scaling on the validation split. Writes calibration.vN.json; never edits the model."""
    run = Path(run_dir)
    probs, labels = predict_probs(run, val_records)
    lid = {lab: i for i, lab in enumerate(labels)}
    known = [(i, r) for i, r in enumerate(val_records) if r.label in lid]
    idx = [i for i, _ in known]
    y = np.array([lid[r.label] for _, r in known], dtype=np.int64)
    logits = np.log(np.clip(probs[idx], 1e-12, 1.0))
    T = fit_temperature(logits, y)
    before = {"nll": _nll(logits, y, 1.0), "ece": reliability(probs[idx], y)["ece"]}
    cal_probs = _softmax(logits / T)
    after = {"nll": _nll(logits, y, T), "ece": reliability(cal_probs, y)["ece"]}
    n = 1 + len(list(run.glob("calibration.v*.json")))
    out = {"version": n, "temperature": round(T, 6), "before": before, "after": after, "n_validation": len(y)}
    (run / f"calibration.v{n}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def explain(run_dir: str | Path, text: str, k: int = 8) -> dict[str, Any]:
    """Top n-grams behind the predicted class: contribution = weight x feature value."""
    run = Path(run_dir)
    cfg = RunConfig.from_dict(json.loads((run / "config.json").read_text(encoding="utf-8"))["config"])
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    probs, _ = predict_probs(run, [Record(text=text, label=labels[0], id="q")])
    pred = int(np.argmax(probs[0]))
    from aistudio.security.model_io import load_model_arrays
    W = load_model_arrays(run)["W"]
    grams = ngrams(text, cfg.train.ngram_max)
    counts: dict[int, tuple[str, int]] = {}
    for g in grams:
        h = stable_hash(g, cfg.train.n_features)
        prev = counts.get(h)
        counts[h] = (g, (prev[1] if prev else 0) + 1)
    if not counts:
        return {"predicted": labels[pred], "top": []}
    vals = {h: 1.0 + math.log(c) for h, (_, c) in counts.items()}
    norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
    rows = []
    for h, (g, _) in counts.items():
        contrib = float(W[pred, h]) * vals[h] / norm
        rows.append({"ngram": g, "contribution": round(contrib, 4)})
    rows.sort(key=lambda r: -abs(r["contribution"]))
    return {"predicted": labels[pred], "top": rows[:k],
            "note": "contributions to the predicted class logit; an n-gram can be shared by several words"}


def model_card(run_dir: str | Path, *, demo_data: bool = False) -> str:
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    hist = json.loads((run / "history.json").read_text(encoding="utf-8")) if (run / "history.json").exists() else []
    best = min(hist, key=lambda h: h["val_loss"]) if hist else None
    lines = [f"# Model card: {cfg.get('name', run.name)}", ""]
    if demo_data:
        lines += ["> **Demo data.** Metrics on synthetic data are demo numbers, not real performance.", ""]
    lines += ["## Intended use", "",
              "A text classifier over the label set below. Review its outputs before acting on them, "
              "especially for high-stakes decisions.", "",
              f"- Labels: {', '.join(res['labels'])}",
              f"- Data hash: `{res['data_hash']}`",
              f"- Config hash: `{res['config_hash']}`",
              f"- Status: {res['status']}, steps: {res['steps']}", ""]
    if best:
        lines += ["## Validation", "", f"- Best epoch {best['epoch']}: val loss {best['val_loss']:.4f}, "
                  f"val accuracy {best['val_accuracy']:.4f}", ""]
    lines += ["## Known limits", "",
              "- Bag-of-n-grams model: it ignores word order beyond the n-gram window and cannot use context.",
              "- Accuracy can drop on text that differs from the training data.",
              "- Labels are only as good as the people who assigned them.", ""]
    return "\n".join(lines)


def html_report(run_dir: str | Path, records: list[Record], out_path: str | Path) -> Path:
    run = Path(run_dir)
    labels = json.loads((run / "result.json").read_text(encoding="utf-8"))["labels"]
    probs, _ = predict_probs(run, records)
    lid = {lab: i for i, lab in enumerate(labels)}
    known = [(i, r) for i, r in enumerate(records) if r.label in lid]
    y = np.array([lid[r.label] for _, r in known], dtype=np.int64)
    pred = np.array([int(np.argmax(probs[i])) for i, _ in known], dtype=np.int64)
    pc = per_class(y, pred, labels)
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['precision']}</td><td>{v['recall']}</td>"
                   f"<td>{v['f1']}</td><td>{v['support']}</td></tr>" for k, v in pc.items())
    body = (f"<h1>Evaluation: {html.escape(run.name)}</h1>"
            f"<p>Accuracy {accuracy(y, pred):.4f}, macro-F1 {macro_f1(y, pred, len(labels)):.4f}, "
            f"n={len(y)}</p><table><tr><th>label</th><th>precision</th><th>recall</th><th>F1</th>"
            f"<th>support</th></tr>{rows}</table>")
    Path(out_path).write_text(f"<!doctype html><meta charset='utf-8'><title>report</title>{body}", encoding="utf-8")
    return Path(out_path)

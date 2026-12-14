"""Drift monitoring and opt-in prediction logging. Everything stays on this machine.

Drift compares live inputs and outputs with a reference profile saved from a known dataset:
- confidence (the top class probability), input length, and predicted-label distribution;
- PSI (population stability index) and a two-sample KS statistic for the numeric signals;
- PSI for the label distribution.

Alerts are printed locally only. Nothing is sent over the network, so no network setting is needed.
Prediction logging is off unless a sampling rate above zero is given. By default only a hash and the
length of each text are stored; raw text is kept only when `store_text` is set, and then it is redacted.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from aistudio.text import sha256_text, stable_hash

REFERENCE_FILE = "monitor_reference.json"
MIN_SAMPLE = 30
SAMPLE_CAP = 2000
PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25
KS_CRITICAL_05 = 1.36   # c(alpha) for alpha = 0.05 in the large-sample KS critical value

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_LONG_NUMBER = re.compile(r"\d{6,}")


# ---- statistics -------------------------------------------------------------
def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `actual` against `expected` using the reference's quantile bins."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.size < 2 or actual.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0
    e_counts, _ = np.histogram(np.clip(expected, edges[0], edges[-1]), bins=edges)
    a_counts, _ = np.histogram(np.clip(actual, edges[0], edges[-1]), bins=edges)
    e = np.maximum(e_counts / e_counts.sum(), 1e-6)
    a = np.maximum(a_counts / a_counts.sum(), 1e-6)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: Counter, actual: Counter) -> float:
    keys = sorted(set(expected) | set(actual))
    if not keys:
        return 0.0
    et, at = sum(expected.values()) or 1, sum(actual.values()) or 1
    total = 0.0
    for k in keys:
        e = max(expected.get(k, 0) / et, 1e-6)
        a = max(actual.get(k, 0) / at, 1e-6)
        total += (a - e) * math.log(a / e)
    return float(total)


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (maximum distance between the empirical CDFs)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    if a.size == 0 or b.size == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_critical(n: int, m: int) -> float:
    return KS_CRITICAL_05 * math.sqrt((n + m) / (n * m))


def verdict(value: float) -> str:
    if math.isnan(value):
        return "insufficient"
    if value < PSI_MODERATE:
        return "stable"
    if value < PSI_SIGNIFICANT:
        return "moderate"
    return "significant"


# ---- reference profile ------------------------------------------------------
def _signals(texts: list[str], run_dir: str | Path) -> dict:
    from aistudio.eval.run import predict_probs
    from aistudio.data.schema import Record
    recs = [Record(text=t, label="_", id=str(i)) for i, t in enumerate(texts)]
    probs, labels = predict_probs(run_dir, recs)
    if len(probs) == 0:
        return {"confidence": [], "length": [], "labels": Counter()}
    conf = probs.max(axis=1)
    pred = [labels[int(j)] for j in probs.argmax(axis=1)]
    return {"confidence": conf, "length": np.array([len(t) for t in texts], dtype=float),
            "labels": Counter(pred)}


def _cap(values) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if arr.size > SAMPLE_CAP:
        arr = arr[np.linspace(0, arr.size - 1, SAMPLE_CAP).astype(int)]
    return [round(float(v), 6) for v in np.sort(arr)]


def build_reference(run_dir: str | Path, texts: list[str]) -> Path:
    """Profile a reference dataset and save it inside the run directory."""
    if len(texts) < MIN_SAMPLE:
        raise ValueError(f"a reference needs at least {MIN_SAMPLE} texts, got {len(texts)}")
    s = _signals(texts, run_dir)
    profile = {"n": len(texts), "confidence": _cap(s["confidence"]), "length": _cap(s["length"]),
               "labels": dict(s["labels"])}
    out = Path(run_dir) / REFERENCE_FILE
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return out


def drift_report(run_dir: str | Path, texts: list[str]) -> dict:
    ref_path = Path(run_dir) / REFERENCE_FILE
    if not ref_path.exists():
        raise FileNotFoundError("no reference profile; build one with `monitor reference` first")
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    n = len(texts)
    if n < MIN_SAMPLE:
        return {"n": n, "status": "insufficient", "min_sample": MIN_SAMPLE, "alerts": [],
                "note": f"need at least {MIN_SAMPLE} new texts for a drift verdict"}
    s = _signals(texts, run_dir)
    # The saved reference is rounded to 6 places, so round the live values the same way. Without this a
    # near-certain model (0.9999997 live vs 1.0 stored) shows a false shift on identical data.
    s["confidence"] = np.round(np.asarray(s["confidence"], dtype=float), 6)
    s["length"] = np.round(np.asarray(s["length"], dtype=float), 6)
    ref_conf = np.asarray(ref["confidence"], dtype=float)
    ref_len = np.asarray(ref["length"], dtype=float)
    p_conf = psi(ref_conf, s["confidence"])
    p_len = psi(ref_len, s["length"])
    p_lab = psi_categorical(Counter(ref["labels"]), s["labels"])
    ks_conf = ks_statistic(ref_conf, s["confidence"])
    ks_len = ks_statistic(ref_len, s["length"])
    checks = {
        "confidence": {"psi": round(p_conf, 4), "ks": round(ks_conf, 4), "verdict": verdict(p_conf)},
        "input_length": {"psi": round(p_len, 4), "ks": round(ks_len, 4), "verdict": verdict(p_len)},
        "label_distribution": {"psi": round(p_lab, 4), "verdict": verdict(p_lab),
                               "live": dict(s["labels"])},
    }
    crit = ks_critical(len(ref_conf), n)
    alerts = []
    for name in ("confidence", "input_length"):
        if checks[name]["verdict"] == "significant":
            alerts.append(f"{name}: PSI {checks[name]['psi']} is above {PSI_SIGNIFICANT}")
    if ks_conf > crit:
        alerts.append(f"confidence: KS {round(ks_conf, 4)} is above the 5% critical value {round(crit, 4)}")
    if checks["label_distribution"]["verdict"] == "significant":
        alerts.append(f"label_distribution: PSI {checks['label_distribution']['psi']} is above {PSI_SIGNIFICANT}")
    return {"n": n, "reference_n": ref["n"], "status": "ok", "checks": checks, "alerts": alerts,
            "alerts_sent": False, "note": "Alerts are printed locally only; nothing is sent over the network."}


# ---- opt-in prediction log ----------------------------------------------------
def sampled(text: str, rate: float) -> bool:
    """Deterministic sampling: the same text is always in or out for a given rate."""
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    return stable_hash(text, 10000) < rate * 10000


def redact(text: str) -> str:
    return _LONG_NUMBER.sub("[number]", _EMAIL.sub("[email]", text))


def log_prediction(path: str | Path, text: str, result: dict, *, rate: float = 0.0,
                   store_text: bool = False, now: float | None = None) -> bool:
    """Append one line if the text is sampled. Returns True when a line was written."""
    if not sampled(text, rate):
        return False
    entry = {"ts": round(time.time() if now is None else now, 3), "text_sha256": sha256_text(text),
             "chars": len(text), "predicted": result.get("predicted", result.get("label")),
             "probability": result.get("probability"), "unknown": bool(result.get("unknown", False))}
    if store_text:
        entry["text"] = redact(text)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return True


def prune(path: str | Path, days: float, now: float | None = None) -> int:
    """Drop log lines older than `days`. Returns how many were removed."""
    p = Path(path)
    if not p.exists():
        return 0
    cutoff = (time.time() if now is None else now) - days * 86400
    keep, removed = [], 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if json.loads(line)["ts"] < cutoff:
            removed += 1
        else:
            keep.append(line)
    p.write_text("".join(k + "\n" for k in keep), encoding="utf-8")
    return removed

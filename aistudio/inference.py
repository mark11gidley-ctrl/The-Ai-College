"""Inference: abstain threshold, batch prediction with resume, streaming stdin, and a side-by-side
playground with saved prompts. Everything runs locally."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, TextIO

import numpy as np

from aistudio.data.schema import Record
from aistudio.eval.run import predict_probs

UNKNOWN = "unknown"


def get_threshold(run_dir: str | Path) -> float:
    f = Path(run_dir) / "inference.json"
    return float(json.loads(f.read_text(encoding="utf-8"))["abstain_threshold"]) if f.exists() else 0.0


def set_threshold(run_dir: str | Path, value: float) -> None:
    if not 0.0 <= value < 1.0:
        raise ValueError("abstain threshold must be at least 0 and below 1")
    (Path(run_dir) / "inference.json").write_text(json.dumps({"abstain_threshold": value}, indent=2), encoding="utf-8")


def predict_texts(run_dir: str | Path, texts: list[str], threshold: float | None = None) -> list[dict[str, Any]]:
    """Each result carries the label, its probability, and `unknown` when below the threshold.
    The label is always one from the run's label set."""
    t = get_threshold(run_dir) if threshold is None else threshold
    recs = [Record(text=x, label="_", id=str(i)) for i, x in enumerate(texts)]
    probs, labels = predict_probs(run_dir, recs)
    out = []
    for i, x in enumerate(texts):
        if len(probs) == 0:
            out.append({"label": UNKNOWN, "probability": 0.0})
            continue
        j = int(np.argmax(probs[i]))
        p = float(probs[i, j])
        out.append({"label": labels[j] if p >= t else UNKNOWN, "predicted": labels[j],
                    "probability": round(p, 4), "unknown": p < t})
    return out


def batch_predict(run_dir: str | Path, in_path: str | Path, out_path: str | Path, *,
                  threshold: float | None = None, chunk: int = 500, progress: TextIO | None = None) -> dict:
    """Read JSONL records (id, text), write JSONL predictions. Resumes: ids already in the output are skipped."""
    from aistudio.data.io import read_records
    recs = read_records(in_path)
    out = Path(out_path)
    done: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line)["id"]))
    todo = [r for r in recs if str(r.id) not in done]
    written = 0
    with out.open("a", encoding="utf-8") as fh:
        for start in range(0, len(todo), chunk):
            block = todo[start:start + chunk]
            preds = predict_texts(run_dir, [r.text for r in block], threshold)
            for r, p in zip(block, preds):
                fh.write(json.dumps({"id": r.id, **p}) + "\n")
                written += 1
            fh.flush()
            if progress is not None:
                progress.write(f"{len(done) + written}/{len(recs)}\n")
                progress.flush()
    return {"total": len(recs), "already_done": len(done), "written": written, "output": str(out)}


def stream_predict(run_dir: str | Path, lines: Iterable[str], out: TextIO, threshold: float | None = None) -> int:
    """One JSON line in, one JSON line out. Input may be a JSON object with `text`, or raw text."""
    n = 0
    for raw in lines:
        raw = raw.rstrip("\n")
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
            text = obj["text"] if isinstance(obj, dict) else str(obj)
        except (json.JSONDecodeError, KeyError, TypeError):
            text = raw
        pred = predict_texts(run_dir, [text], threshold)[0]
        out.write(json.dumps(pred) + "\n")
        out.flush()
        n += 1
    return n


def playground(run_a: str | Path, run_b: str | Path, text: str) -> dict[str, Any]:
    a = predict_texts(run_a, [text])[0]
    b = predict_texts(run_b, [text])[0]
    return {"text": text, "a": {"run": str(run_a), **a}, "b": {"run": str(run_b), **b},
            "agree": a["label"] == b["label"]}


def _prompts_file(specialist: str, project_root: str | Path = ".") -> Path:
    return Path(project_root) / "playground" / f"{specialist}.prompts.json"


def add_prompt(specialist: str, text: str, project_root: str | Path = ".") -> int:
    f = _prompts_file(specialist, project_root)
    f.parent.mkdir(parents=True, exist_ok=True)
    items = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    items.append(text)
    f.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return len(items)


def list_prompts(specialist: str, project_root: str | Path = ".") -> list[str]:
    f = _prompts_file(specialist, project_root)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def export_session(runs: tuple[str, str], texts: list[str], fmt: str = "markdown") -> str:
    rows = [playground(runs[0], runs[1], t) for t in texts]
    if fmt == "json":
        return json.dumps(rows, indent=2)
    lines = ["# Playground session", "", f"A: `{runs[0]}`  B: `{runs[1]}`", "",
             "| input | A | B | agree |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['text'][:80]} | {r['a']['label']} ({r['a']['probability']}) | "
                     f"{r['b']['label']} ({r['b']['probability']}) | {r['agree']} |")
    return "\n".join(lines) + "\n"

"""Eval harness for chat models: checkable answers first, an LLM judge with a fixed rubric second.

A test set is JSONL, one question per line:

    {"id": "q1", "prompt": "What is the capital of France?", "check": {"type": "contains", "value": "Paris"}}
    {"id": "q2", "prompt": "2+2?", "check": {"type": "number", "value": 4, "tolerance": 0}}
    {"id": "q3", "prompt": "Pick one: A, B or C", "check": {"type": "choice", "value": "B"}}
    {"id": "q4", "prompt": "Explain overfitting.", "reference": "...", "check": {"type": "judge"}}

Check types: exact, contains (all of a list, any case), not_contains, regex, number, choice, judge.
Everything except "judge" is decided by code, so the score cannot drift. "judge" asks a judge model
with a fixed rubric; the rubric's hash, the judge's name and its model are stored with the result, so
a changed rubric or judge is visible when two results are compared.

`compare` runs a specialist and its base model over the same set and reports which wins, with a
paired bootstrap interval on the difference, like the classifier experiments.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Callable

from aistudio.chat.dataset import ChatDataError, read_jsonl

CHECK_TYPES = ("exact", "contains", "not_contains", "regex", "number", "choice", "judge")

JUDGE_RUBRIC = """You are grading an answer from an AI assistant.
Score it from 1 to 5:
5 = fully correct and complete, matches the reference answer in substance
4 = correct with a small omission
3 = partly correct, or correct but with a notable mistake
2 = mostly wrong, but on topic
1 = wrong, off topic, or a refusal
Judge only correctness against the reference, not style or length.
Reply with one line: SCORE: <1-5>"""

JUDGE_TEMPLATE = "{rubric}\n\nQuestion:\n{prompt}\n\nReference answer:\n{reference}\n\nAnswer to grade:\n{response}\n"
_SCORE = re.compile(r"SCORE:\s*([1-5])\b", re.I)
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def rubric_hash(rubric: str = JUDGE_RUBRIC) -> str:
    return hashlib.sha256(rubric.encode("utf-8")).hexdigest()[:16]


def validate_item(item: Any, line: int = 0) -> list[str]:
    where = f"line {line}: " if line else ""
    if not isinstance(item, dict):
        return [f"{where}not a JSON object"]
    problems = []
    if not str(item.get("id", "")).strip():
        problems.append(f"{where}needs an id")
    if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
        problems.append(f"{where}needs a prompt")
    chk = item.get("check")
    if not isinstance(chk, dict) or chk.get("type") not in CHECK_TYPES:
        problems.append(f"{where}check.type must be one of {', '.join(CHECK_TYPES)}")
        return problems
    t = chk["type"]
    if t == "judge":
        if not str(item.get("reference", "")).strip():
            problems.append(f"{where}a judge check needs a reference answer")
    elif "value" not in chk:
        problems.append(f"{where}a {t} check needs a value")
    elif t == "regex":
        try:
            re.compile(str(chk["value"]))
        except re.error as exc:
            problems.append(f"{where}regex does not compile: {exc}")
    elif t == "number":
        try:
            float(chk["value"])
        except (TypeError, ValueError):
            problems.append(f"{where}number check value must be a number")
    return problems


def load(path: str | Path) -> list[dict]:
    items = read_jsonl(path)
    problems = [p for i, it in enumerate(items, 1) for p in validate_item(it, i)]
    if problems:
        raise ChatDataError("test set problems:\n" + "\n".join(problems[:20]))
    ids = [str(it["id"]) for it in items]
    if len(set(ids)) != len(ids):
        raise ChatDataError("test set ids must be unique")
    return items


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .!")


def check(item: dict, response: str) -> bool | None:
    """True or False for a code-checked item; None for a judge item."""
    chk = item["check"]
    t, v = chk["type"], chk.get("value")
    r = response or ""
    if t == "exact":
        return _norm(r) == _norm(str(v))
    if t == "contains":
        needles = v if isinstance(v, list) else [v]
        return all(_norm(str(n)) in _norm(r) for n in needles)
    if t == "not_contains":
        needles = v if isinstance(v, list) else [v]
        return not any(_norm(str(n)) in _norm(r) for n in needles)
    if t == "regex":
        return re.search(str(v), r, re.I | re.S) is not None
    if t == "number":
        nums = [float(n.replace(",", ".")) for n in _NUMBER.findall(r)]
        tol = float(chk.get("tolerance", 0))
        return any(abs(n - float(v)) <= tol for n in nums[:3])
    if t == "choice":
        options = [str(o).strip().upper() for o in chk.get("options", ["A", "B", "C", "D", "E"])]
        picked = [x for x in re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", r) if x in options]
        return bool(picked) and picked[0] == str(v).strip().upper()
    return None


def judge_score(judge: Callable[[str], str], item: dict, response: str, rubric: str = JUDGE_RUBRIC) -> int | None:
    """Ask the judge model; returns 1-5, or None if its reply had no score line."""
    reply = judge(JUDGE_TEMPLATE.format(rubric=rubric, prompt=item["prompt"],
                                        reference=item.get("reference", ""), response=response))
    m = _SCORE.search(reply or "")
    return int(m.group(1)) if m else None


def run(items: list[dict], generate: Callable[[str], str], *, judge: Callable[[str], str] | None = None,
        judge_name: str = "", model_name: str = "", rubric: str = JUDGE_RUBRIC,
        clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Run a model over a test set. A judge item counts as passed at a score of 4 or more."""
    rows = []
    for it in items:
        t0 = clock()
        try:
            resp = generate(it["prompt"])
            err = None
        except Exception as exc:  # a failing call is a failed item, not a crashed run
            resp, err = "", f"{type(exc).__name__}: {exc}"
        secs = round(clock() - t0, 3)
        ok = check(it, resp) if err is None else False
        score = None
        if it["check"]["type"] == "judge" and err is None:
            if judge is None:
                ok = None
            else:
                score = judge_score(judge, it, resp, rubric)
                ok = None if score is None else score >= 4
        rows.append({"id": str(it["id"]), "type": it["check"]["type"], "passed": ok, "score": score,
                     "response": resp, "seconds": secs, **({"error": err} if err else {})})
    decided = [r for r in rows if r["passed"] is not None]
    passed = sum(1 for r in decided if r["passed"])
    scores = [r["score"] for r in rows if r["score"] is not None]
    return {"model": model_name, "n": len(rows), "decided": len(decided), "passed": passed,
            "pass_rate": round(passed / len(decided), 4) if decided else None,
            "undecided": len(rows) - len(decided),
            "judge": ({"name": judge_name, "rubric_sha": rubric_hash(rubric),
                       "mean_score": round(sum(scores) / len(scores), 3) if scores else None}
                      if judge is not None else None),
            "rows": rows}


def compare(a: dict, b: dict, *, resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired comparison of two runs over the same items. Positive difference means A is better."""
    pa = {r["id"]: r["passed"] for r in a["rows"]}
    pb = {r["id"]: r["passed"] for r in b["rows"]}
    ids = [i for i in pa if i in pb and pa[i] is not None and pb[i] is not None]
    if not ids:
        return {"n": 0, "verdict": "nothing to compare: no item was decided for both models"}
    diffs = [int(bool(pa[i])) - int(bool(pb[i])) for i in ids]
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    lo, hi = boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]
    if lo > 0:
        verdict = f"{a.get('model') or 'A'} beats {b.get('model') or 'B'}"
    elif hi < 0:
        verdict = f"{b.get('model') or 'B'} beats {a.get('model') or 'A'}"
    else:
        verdict = "no clear difference yet; more test questions would settle it"
    return {"n": len(ids), "a_wins": wins, "b_wins": losses, "ties": len(ids) - wins - losses,
            "difference": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict}


def save(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

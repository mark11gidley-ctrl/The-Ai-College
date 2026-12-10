"""Run an LLM-as-judge (or any scorer) over outputs and record the rubric and judge version with
every score. The rubric is stored as a hash so a changed rubric is visible in the results."""
from __future__ import annotations

import hashlib

from aistudio.eval.compare import Judge


def rubric_hash(rubric: str) -> str:
    return hashlib.sha256(rubric.encode("utf-8")).hexdigest()[:16]


def run_judge(judge: Judge, rows: list[dict]) -> dict:
    """rows: {id, prompt, response, reference}. Returns scores plus a mean and the judge identity."""
    scores = []
    for row in rows:
        s = judge.score(row["prompt"], row["response"], row.get("reference", ""))
        scores.append({"id": row["id"], **s})
    mean = round(sum(s["score"] for s in scores) / len(scores), 4) if scores else None
    return {"judge": judge.name, "judge_version": judge.version, "rubric_sha": rubric_hash(judge.rubric),
            "n": len(scores), "mean_score": mean, "scores": scores}

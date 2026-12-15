"""Challenges. Each names a preset, a goal and a target score. The check scores the learner's run on a
test set generated from the preset with its own seed, which the learner's files never contain, and
compares it with always giving the commonest answer. A failed check says what to try next."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from aistudio.college.lessons import LessonError

HIDDEN_SEED = 424242  # scaffolded demo data uses seed 0, so this set never overlaps it by construction
HIDDEN_PER_LABEL = 60


@dataclass(frozen=True)
class Challenge:
    id: str
    title: str
    preset: str
    goal: str
    target: float
    minutes: int


CHALLENGES = [
    Challenge("spam-hour", "Build a spam filter in an hour", "email-intent",
              "Sort emails into complaint, request, sales, spam and other.", 0.80, 60),
    Challenge("support-router", "Route support tickets", "support-triage",
              "Send each ticket to account, billing, product, returns or shipping.", 0.80, 60),
    Challenge("sentiment", "Read the mood", "sentiment",
              "Tell positive, neutral and negative reviews apart.", 0.80, 45),
]


def get_challenge(cid: str) -> Challenge:
    for c in CHALLENGES:
        if c.id == cid:
            return c
    raise LessonError(f"no challenge {cid!r}; choose from {[c.id for c in CHALLENGES]}")


def hidden_set(c: Challenge) -> list[dict]:
    from aistudio.presets import demo_records, get_preset
    return demo_records(get_preset(c.preset), per_label=HIDDEN_PER_LABEL, seed=HIDDEN_SEED)


def check(cid: str, run_dir: str | Path) -> dict:
    """Returns {passed, score, baseline, target, hints}. Raises LessonError when the run can't be checked."""
    from aistudio.inference import predict_texts
    from aistudio.presets import get_preset
    c = get_challenge(cid)
    run = Path(run_dir)
    res_path = run / "result.json"
    if not res_path.exists():
        raise LessonError(f"{run} has no result.json; train a model first")
    result = json.loads(res_path.read_text(encoding="utf-8"))
    want = sorted(get_preset(c.preset).labels)
    have = sorted(result.get("labels", []))
    if have != want:
        raise LessonError(f"this run's labels are {have}, but the challenge needs {want}. "
                          f"Start from the '{c.preset}' preset.")
    test = hidden_set(c)
    preds = predict_texts(run, [r["text"] for r in test], threshold=0.0)
    right = sum(1 for r, p in zip(test, preds) if p["predicted"] == r["label"])
    score = right / len(test)
    baseline = Counter(r["label"] for r in test).most_common(1)[0][1] / len(test)
    passed = score >= c.target and score > baseline + 0.1
    hints = []
    if not passed:
        hist = result.get("history", [])
        if hist and hist[-1]["epoch"] <= 2:
            hints.append("It trained for only a couple of epochs. Try more epochs.")
        if hist:
            best = min(hist, key=lambda h: h["val_loss"])
            if hist[-1]["val_loss"] - best["val_loss"] > 0.05:
                hints.append("The check-set loss rose after its best epoch, so it is overfitting. More examples "
                             "help most; see the lesson 'Learning by heart'.")
        hints.append("Read its mistakes with the lesson 'Read the mistakes' and fix labels you disagree with.")
        hints.append("Add examples to the labels it confuses most.")
    return {"challenge": c.id, "passed": passed, "score": round(score, 4), "baseline": round(baseline, 4),
            "target": c.target, "examples": len(test), "hints": hints}

"""Lessons. Each one explains one idea in plain words, then looks at the learner's own run and data and
says what that idea looks like there. The observations come from the files, never from a model of ours."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class LessonError(ValueError):
    pass


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    idea: list[str]
    try_it: str
    look: Callable[[Path | None, Path | None], list[str]] = field(repr=False)


def _history(run: Path | None) -> list[dict]:
    if run is None:
        return []
    p = run / "result.json"
    if not p.exists():
        raise LessonError(f"{run} has no result.json; train a model first")
    return json.loads(p.read_text(encoding="utf-8")).get("history", [])


def _records(data: Path | None) -> list[dict]:
    if data is None:
        return []
    if not data.exists():
        raise LessonError(f"no such data file: {data}")
    out = []
    for line in data.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
            except ValueError:
                raise LessonError(f"{data} is not JSON lines") from None
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _look_data(run, data):
    recs = _records(data)
    if not recs:
        return ["Pick a data file to see this in your own data."]
    labels = Counter(str(r.get("label")) for r in recs if r.get("label") is not None)
    texts = Counter(str(r.get("text", "")).strip().lower() for r in recs)
    dupes = sum(n - 1 for n in texts.values() if n > 1)
    unlabelled = sum(1 for r in recs if r.get("label") in (None, ""))
    out = [f"Your file has {len(recs)} examples across {len(labels)} labels."]
    if labels:
        small, n_small = min(labels.items(), key=lambda kv: kv[1])
        big, n_big = max(labels.items(), key=lambda kv: kv[1])
        out.append(f"The biggest label is '{big}' with {n_big}; the smallest is '{small}' with {n_small}.")
        if n_big >= 3 * n_small:
            out.append(f"'{small}' has less than a third as many examples as '{big}', so the model will see it "
                       "rarely. Adding examples of it usually helps more than anything else.")
        if n_small < 50:
            out.append(f"'{small}' has fewer than 50 examples. Aim for at least 50 per label before you trust a score.")
    if dupes:
        out.append(f"{dupes} examples repeat another one word for word. Repeats make a score look better than it is "
                   "if one copy ends up in training and the other in the test set.")
    if unlabelled:
        out.append(f"{unlabelled} examples have no label, so training skips them.")
    return out


def _look_overfit(run, data):
    hist = _history(run)
    if not hist:
        return ["Pick a trained run to see this in your own model."]
    best = min(hist, key=lambda h: h["val_loss"])
    last = hist[-1]
    out = [f"Your run trained for {len(hist)} epochs. The check-set loss was lowest after epoch {best['epoch']} "
           f"({best['val_loss']:.3f})."]
    if last["epoch"] > best["epoch"]:
        rise = last["val_loss"] - best["val_loss"]
        out.append(f"After that it rose by {rise:.3f} while the training loss went from {best['train_loss']:.3f} "
                   f"to {last['train_loss']:.3f}. That is overfitting: the model kept learning its training examples "
                   "by heart and got worse at new ones. The saved model is the one from epoch "
                   f"{best['epoch']}, before that started.")
    else:
        out.append("It was still improving at the last epoch, so more epochs might help.")
    gap = last["val_loss"] - last["train_loss"]
    if gap > 0.3:
        out.append(f"At the end the check-set loss was {gap:.2f} above the training loss, a wide gap. More data, "
                   "or fewer features, usually narrows it.")
    return out


def _look_eval(run, data):
    hist = _history(run)
    recs = _records(data)
    out = []
    labels = Counter(str(r.get("label")) for r in recs if r.get("label") not in (None, ""))
    if labels:
        top, n = labels.most_common(1)[0]
        base = n / sum(labels.values())
        out.append(f"A model that always answered '{top}' would be right {base:.0%} of the time on your data. "
                   "That is the bar to beat, not 0%.")
    if hist:
        best = min(hist, key=lambda h: h["val_loss"])
        acc = best.get("val_accuracy")
        if acc is not None:
            out.append(f"Your model was right {acc:.0%} of the time on the check set at its best epoch.")
            if labels and acc <= base + 0.05:
                out.append("That is barely above always giving the commonest answer, so the model hasn't learned much yet.")
        out.append("The check set picked the best epoch, so its score is a little optimistic. A test set you lock "
                   "before training, and look at once, gives the honest number.")
    return out or ["Pick a trained run and its data to see this in your own model."]


def _look_mistakes(run, data):
    if run is None or data is None:
        return ["Pick a trained run and a labelled file to see your model's mistakes."]
    from aistudio.inference import predict_texts
    recs = [r for r in _records(data) if r.get("label") not in (None, "") and isinstance(r.get("text"), str)][:500]
    if not recs:
        return ["That file has no labelled examples."]
    preds = predict_texts(run, [r["text"] for r in recs], threshold=0.0)
    wrong = [(r, p) for r, p in zip(recs, preds) if p["predicted"] != r["label"]]
    pairs = Counter((r["label"], p["predicted"]) for r, p in wrong)
    out = [f"On {len(recs)} examples from that file, your model got {len(recs) - len(wrong)} right and {len(wrong)} wrong."]
    if pairs:
        (true, guess), n = pairs.most_common(1)[0]
        out.append(f"Its commonest mistake was calling '{true}' examples '{guess}' ({n} times). Read a few of those: "
                   "often the label is wrong, or the two labels overlap and need a clearer rule.")
        sure = sorted(wrong, key=lambda rp: -rp[1]["probability"])[:3]
        for r, p in sure:
            out.append(f"Sure but wrong ({p['probability']:.0%}): \"{r['text'][:90]}\" is labelled '{r['label']}', "
                       f"model said '{p['predicted']}'.")
    if data and run:
        out.append("If this file was also the training data, these numbers flatter the model.")
    return out


LESSONS: list[Lesson] = [
    Lesson("data", "Your data is the model",
           ["A classifier only learns what its examples show it. If a label has few examples, the model sees it "
            "rarely and guesses it rarely.",
            "Balance, enough examples per label, and no repeats matter more than any setting you can change."],
           "Open the Data page, or label more examples of your smallest label.", _look_data),
    Lesson("overfitting", "Learning by heart",
           ["Training lowers the loss on the training examples every epoch. The check set, which the model "
            "doesn't train on, shows whether it's learning the pattern or just memorising.",
            "When the check-set loss starts rising while the training loss keeps falling, the model is overfitting. "
            "The College stops early and keeps the best epoch."],
           "Train the same preset with more epochs and watch where the check-set loss turns.", _look_overfit),
    Lesson("evaluation", "Is it any good?",
           ["A score means nothing without a bar to compare it with. The simplest bar is always giving the "
            "commonest answer.",
            "Lock a test set before training and score it once. Every extra look at it makes the number less honest."],
           "Use the Start here page: it locks a test set and compares your model with simple baselines.", _look_eval),
    Lesson("mistakes", "Read the mistakes",
           ["Accuracy says how often the model is wrong, not why. Reading twenty mistakes teaches more than any chart.",
            "Mistakes the model was sure about are the most useful: the label is often wrong, or two labels overlap."],
           "Fix the labels you disagree with, then train again.", _look_mistakes),
]

COURSES = {"foundations": {"title": "Foundations of building a specialist",
                           "lessons": [lesson.id for lesson in LESSONS], "challenges_needed": 1}}


def get_lesson(lesson_id: str) -> Lesson:
    for lesson in LESSONS:
        if lesson.id == lesson_id:
            return lesson
    raise LessonError(f"no lesson {lesson_id!r}; choose from {[x.id for x in LESSONS]}")


def look(lesson_id: str, run: str | Path | None = None, data: str | Path | None = None) -> list[str]:
    les = get_lesson(lesson_id)
    if not run and not data:
        return []
    return les.look(Path(run) if run else None, Path(data) if data else None)

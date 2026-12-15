"""Progress records, the completion page and the class view. Stored in .aistudio/college/progress.json as
{user: {"lessons": {id: time}, "challenges": {id: {score, baseline, run, at}}}}. Only passed checks are
recorded as passed; every check is also written to the audit log by the caller."""
from __future__ import annotations

import hashlib
import html
import json
import threading
import time
from pathlib import Path

from aistudio.college.lessons import COURSES, LessonError, get_lesson

_LOCK = threading.Lock()


def _path(root: str | Path) -> Path:
    return Path(root) / ".aistudio" / "college" / "progress.json"


def load(root: str | Path) -> dict:
    p = _path(root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save(root: str | Path, data: dict) -> None:
    p = _path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def _user(data: dict, user: str) -> dict:
    return data.setdefault(user, {"lessons": {}, "challenges": {}})


def mark_lesson(root, user: str, lesson_id: str, now: float | None = None) -> None:
    get_lesson(lesson_id)
    with _LOCK:
        data = load(root)
        _user(data, user)["lessons"].setdefault(lesson_id, now or time.time())
        _save(root, data)


def record_check(root, user: str, result: dict, run: str, now: float | None = None) -> None:
    with _LOCK:
        data = load(root)
        ch = _user(data, user)["challenges"]
        prev = ch.get(result["challenge"])
        rec = {"passed": result["passed"], "score": result["score"], "baseline": result["baseline"],
               "run": str(run), "at": now or time.time()}
        # keep the best passing result; until one passes, keep the latest attempt
        if prev is None or not prev["passed"] or (rec["passed"] and rec["score"] > prev["score"]):
            ch[result["challenge"]] = rec
        _save(root, data)


def course_status(root, user: str, course: str = "foundations") -> dict:
    if course not in COURSES:
        raise LessonError(f"no course {course!r}; choose from {sorted(COURSES)}")
    c = COURSES[course]
    me = load(root).get(user, {"lessons": {}, "challenges": {}})
    lessons_left = [x for x in c["lessons"] if x not in me["lessons"]]
    passed = {k: v for k, v in me["challenges"].items() if v["passed"]}
    return {"course": course, "title": c["title"], "lessons_done": len(c["lessons"]) - len(lessons_left),
            "lessons_total": len(c["lessons"]), "lessons_left": lessons_left, "challenges_passed": passed,
            "complete": not lessons_left and len(passed) >= c["challenges_needed"]}


def completion_page(root, user: str, course: str = "foundations") -> str:
    """A local completion page. It records what this College saw on this computer; it is not an accredited
    qualification, and the page says so."""
    st = course_status(root, user, course)
    if not st["complete"]:
        left = ", ".join(st["lessons_left"]) or "none"
        raise LessonError(f"the course isn't finished: lessons left: {left}; challenges passed: "
                          f"{len(st['challenges_passed'])} of {COURSES[course]['challenges_needed']}")
    evidence = json.dumps({"user": user, "course": course, "challenges": st["challenges_passed"]}, sort_keys=True)
    digest = hashlib.sha256(evidence.encode("utf-8")).hexdigest()[:16]
    rows = "".join(f"<li>{html.escape(k)}: {v['score']:.0%} on a hidden test set "
                   f"(always giving the commonest answer scores {v['baseline']:.0%})</li>"
                   for k, v in sorted(st["challenges_passed"].items()))
    e = html.escape
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Course completed</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 16px;"
            "line-height:1.5}h1{font-size:28px}.mut{color:#666;font-size:13px}</style></head><body>"
            f"<p class='mut'>The Ai College</p><h1>{e(user)} completed “{e(st['title'])}”</h1>"
            f"<p>All {st['lessons_total']} lessons, and these challenges:</p><ul>{rows}</ul>"
            f"<p class='mut'>Record {digest}, made on this computer from its own progress file. This is a record "
            "of practice in The Ai College, not an accredited qualification.</p></body></html>")


def class_view(root) -> list[dict]:
    rows = []
    for user, me in sorted(load(root).items()):
        st = course_status(root, user)
        best = max((v["score"] for v in me.get("challenges", {}).values()), default=None)
        rows.append({"user": user, "lessons_done": st["lessons_done"], "lessons_total": st["lessons_total"],
                     "challenges_passed": sorted(st["challenges_passed"]), "best_score": best,
                     "complete": st["complete"]})
    return rows

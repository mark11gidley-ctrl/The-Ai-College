"""`aistudio learn`: lessons, challenges and progress. Reading lessons needs nothing; checking a challenge
needs eval; the class view needs configure (teachers and admins)."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes

ROOT = Path(".")


def _me() -> str:
    from aistudio.security.rbac import current_user
    return current_user()


def _list(a) -> int:
    from aistudio.college.lessons import COURSES, LESSONS
    out = {"courses": {k: {"title": v["title"], "lessons": v["lessons"],
                           "challenges_needed": v["challenges_needed"]} for k, v in COURSES.items()},
           "lessons": [{"id": x.id, "title": x.title} for x in LESSONS]}
    print(json.dumps(out, indent=2))
    return exitcodes.OK


def _lesson(a) -> int:
    from aistudio.college.lessons import LessonError, get_lesson, look
    try:
        les = get_lesson(a.id)
        found = look(a.id, a.run, a.data) if (a.run or a.data) else []
    except LessonError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    lines = [les.title, ""] + les.idea + ["", "Try it: " + les.try_it]
    if found:
        lines += ["", "What I see in yours:"] + [f"- {x}" for x in found]
    print("\n".join(lines))
    return exitcodes.OK


def _done(a) -> int:
    from aistudio.college.lessons import LessonError
    from aistudio.college.progress import mark_lesson
    try:
        mark_lesson(ROOT, _me(), a.id)
    except LessonError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    print(f"marked lesson {a.id} as read")
    return exitcodes.OK


def _challenges(a) -> int:
    from aistudio.college.challenges import CHALLENGES
    print(json.dumps([{"id": c.id, "title": c.title, "preset": c.preset, "goal": c.goal,
                       "target": c.target, "minutes": c.minutes} for c in CHALLENGES], indent=2))
    return exitcodes.OK


def _check(a) -> int:
    from aistudio.college.challenges import check
    from aistudio.college.lessons import LessonError
    from aistudio.college.progress import record_check
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("eval", f"challenge:{a.id}")
    try:
        res = check(a.id, a.run)
    except LessonError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_check(ROOT, _me(), res, a.run)
    record_action("college.check", a.id, {"run": str(a.run), "score": res["score"], "passed": res["passed"]})
    print(json.dumps(res, indent=2))
    return exitcodes.OK if res["passed"] else exitcodes.VALIDATION


def _progress(a) -> int:
    from aistudio.college.progress import course_status
    print(json.dumps(course_status(ROOT, _me(), a.course), indent=2))
    return exitcodes.OK


def _certificate(a) -> int:
    from aistudio.college.lessons import LessonError
    from aistudio.college.progress import completion_page
    try:
        page = completion_page(ROOT, _me(), a.course)
    except LessonError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    Path(a.output).write_text(page, encoding="utf-8")
    print(f"completion page written to {a.output}")
    return exitcodes.OK


def _class(a) -> int:
    from aistudio.college.progress import class_view
    from aistudio.security.gate import gate
    gate("configure", "college:class")
    print(json.dumps(class_view(ROOT), indent=2))
    return exitcodes.OK


def add_learn_commands(sub) -> None:
    lp = sub.add_parser("learn", help="lessons and challenges built into the app").add_subparsers(
        dest="action", required=True)
    lp.add_parser("list").set_defaults(fn=_list)
    le = lp.add_parser("lesson", help="read a lesson; with --run/--data it looks at your own work")
    le.add_argument("id"); le.add_argument("--run"); le.add_argument("--data"); le.set_defaults(fn=_lesson)
    d = lp.add_parser("done", help="mark a lesson as read"); d.add_argument("id"); d.set_defaults(fn=_done)
    lp.add_parser("challenges").set_defaults(fn=_challenges)
    c = lp.add_parser("check", help="score a run on a challenge's hidden test set")
    c.add_argument("id"); c.add_argument("--run", required=True); c.set_defaults(fn=_check)
    p = lp.add_parser("progress"); p.add_argument("--course", default="foundations"); p.set_defaults(fn=_progress)
    ce = lp.add_parser("certificate", help="write a local completion page (not an accredited qualification)")
    ce.add_argument("--course", default="foundations"); ce.add_argument("-o", "--output", required=True)
    ce.set_defaults(fn=_certificate)
    lp.add_parser("class", help="everyone's progress (teachers and admins)").set_defaults(fn=_class)

"""The Studio's Learn pages: the course, each lesson (looking at your own run when you pick one), the
challenges, and a class view for teachers. Posts need the form token and a same-origin request, like
every other Studio form."""
from __future__ import annotations

import html

from aistudio.college.challenges import CHALLENGES, check
from aistudio.college.lessons import COURSES, LESSONS, LessonError, get_lesson, look
from aistudio.college.progress import class_view, course_status, mark_lesson, record_check


class LearnPageError(ValueError):
    pass


def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def _opts(items, chosen: str, blank: str = "") -> str:
    head = f"<option value=''>{_esc(blank)}</option>" if blank else ""
    return head + "".join(f"<option {'selected' if x == chosen else ''}>{_esc(x)}</option>" for x in items)


def _require(app, permission: str, target: str) -> None:
    from aistudio.security.rbac import PermissionDenied, require
    try:
        require(permission, user=app.user, roles_file=app.roles, audit=app.audit, target=target)
    except PermissionDenied as exc:
        raise LearnPageError(str(exc)) from exc


def learn_page(app, token: str, *, lesson: str = "", run: str = "", data: str = "", msg: str = "",
               result: dict | None = None) -> str:
    st = course_status(app.root, app.user)
    csrf = f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
    course = COURSES[st["course"]]
    rows = "".join(
        f"<li><a href='/learn?lesson={_esc(x.id)}'>{_esc(x.title)}</a>"
        f"{'' if x.id in st['lessons_left'] else ' <span class=mut>read</span>'}</li>"
        for x in LESSONS if x.id in course["lessons"])
    body = msg + (f"<div class='card'><h2>{_esc(st['title'])}</h2>"
                  f"<p class='mut'>{st['lessons_done']} of {st['lessons_total']} lessons read, "
                  f"{len(st['challenges_passed'])} of {course['challenges_needed']} challenge passed"
                  f"{'. Course complete.' if st['complete'] else '.'}</p><ol>{rows}</ol></div>")
    if lesson:
        les = get_lesson(lesson)
        found = []
        if run or data:
            run_p = app.run_dir(run) if run else None
            data_p = app.safe_data(data) if data else None
            found = look(lesson, run_p, data_p)
        idea = "".join(f"<p>{_esc(p)}</p>" for p in les.idea)
        seen = ("<h3>What I see in yours</h3><ul>" + "".join(f"<li>{_esc(f)}</li>" for f in found) + "</ul>"
                if found else "")
        body += (f"<div class='card'><h2>{_esc(les.title)}</h2>{idea}<p><b>Try it:</b> {_esc(les.try_it)}</p>"
                 f"<form class='form' method='get' action='/learn'><input type='hidden' name='lesson' value='{_esc(lesson)}'>"
                 f"<label>Your run <select name='run'>{_opts(app.runs(), run, 'none')}</select></label>"
                 f"<label>Your data <select name='data'>{_opts(app.data_files(), data, 'none')}</select></label>"
                 "<button class='btn ghost'>Look at mine</button></form>"
                 f"{seen}<form method='post' action='/learn/done'>{csrf}<input type='hidden' name='lesson' "
                 f"value='{_esc(lesson)}'><button class='btn'>Mark as read</button></form></div>")
    ch = "".join(f"<li><b>{_esc(c.title)}</b> ({_esc(c.id)}): {_esc(c.goal)} Start from the "
                 f"<code>{_esc(c.preset)}</code> preset and reach {c.target:.0%} on a hidden test set.</li>"
                 for c in CHALLENGES)
    res = ""
    if result:
        verdict = "Passed." if result["passed"] else "Not yet."
        hints = "".join(f"<li>{_esc(h)}</li>" for h in result["hints"])
        res = (f"<div class='note'>{verdict} Your model scored {result['score']:.0%} on {result['examples']} "
               f"examples it has never seen. Always giving the commonest answer would score "
               f"{result['baseline']:.0%}.{('<ul>' + hints + '</ul>') if hints else ''}</div>")
    body += (f"<div class='card'><h2>Challenges</h2><ul>{ch}</ul>{res}"
             f"<form class='form' method='post' action='/learn/check'>{csrf}"
             f"<label>Challenge <select name='challenge'>{_opts([c.id for c in CHALLENGES], '')}</select></label>"
             f"<label>Your run <select name='run'>{_opts(app.runs(), run)}</select></label>"
             "<button class='btn'>Check it</button></form>"
             "<p class='mut small'>Needs the trainer role. The hidden test set is made from the preset's own word "
             "lists with a seed your files don't use, so passing shows the model learned the preset's task. It "
             "is practice, not a real-world benchmark.</p></div>")
    return app.page("Learn", body, "/learn")


def class_page(app) -> str:
    _require(app, "configure", "ui:learn:class")
    rows = "".join(
        f"<tr><td>{_esc(r['user'])}</td><td>{r['lessons_done']} of {r['lessons_total']}</td>"
        f"<td>{_esc(', '.join(r['challenges_passed']) or 'none')}</td>"
        f"<td>{'' if r['best_score'] is None else format(r['best_score'], '.0%')}</td>"
        f"<td>{'yes' if r['complete'] else ''}</td></tr>" for r in class_view(app.root))
    body = ("<div class='card'><table><tr><th>Person</th><th>Lessons</th><th>Challenges passed</th>"
            f"<th>Best score</th><th>Complete</th></tr>{rows}</table>"
            + ("" if rows else "<p class='mut'>Nobody has started yet.</p>") + "</div>")
    return app.page("Class progress", body, "/learn")


def handle_post(app, path: str, form: dict[str, str]) -> str:
    g = lambda k: form.get(k, "")  # noqa: E731
    try:
        if path == "/learn/done":
            mark_lesson(app.root, app.user, g("lesson"))
            return learn_page(app, app.token, lesson=g("lesson"),
                              msg="<div class='note'>Marked as read.</div>")
        if path == "/learn/check":
            _require(app, "eval", f"ui:challenge:{g('challenge')}")
            run_dir = app.run_dir(g("run"))
            res = check(g("challenge"), run_dir)
            record_check(app.root, app.user, res, g("run"))
            app.audit.append(app.user, "college.check", g("challenge"),
                             {"run": g("run"), "score": res["score"], "passed": res["passed"]})
            return learn_page(app, app.token, run=g("run"), result=res)
    except LessonError as exc:
        return learn_page(app, app.token, msg=f"<div class='note'>{_esc(exc)}</div>")
    raise LearnPageError("no such action")

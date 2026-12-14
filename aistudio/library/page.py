"""The Studio's Library page: browse listed specialists with the score this computer measured, install
one into runs/, and rate it. Publishing and takedowns stay on the command line."""
from __future__ import annotations

import html

from aistudio.library.catalogue import install, list_entries, rate
from aistudio.library.specialist import SpecialistError


class LibraryPageError(ValueError):
    pass


def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def library_page(app, token: str, *, query: str = "", msg: str = "") -> str:
    csrf = f"<input type='hidden' name='csrf' value='{_esc(token)}'>"
    rows = list_entries(app.root, query[:100])
    cards = "".join(
        f"<div class='card'><h3>{_esc(r['name'])} <span class='mut small'>{_esc(r['version'])} by "
        f"{_esc(r['author'])}</span></h3><p>{_esc(r['description'])}</p>"
        f"<p class='mut small'>Labels: {_esc(', '.join(r['labels']))}. Licence: {_esc(r['licence'])}."
        + (f" Remix of {_esc(r['forked_from'])}." if r["forked_from"] else "") + "</p>"
        f"<p>Scored {r['verified_accuracy']:.0%} on its own {r['test_examples']} test examples, checked on this "
        f"computer. Always giving the commonest answer scores {r['baseline']:.0%}."
        + (f" Rated {r['stars']} of 5 by {r['ratings']}." if r["stars"] is not None else "") + "</p>"
        f"<form class='form' method='post' action='/library/install'>{csrf}"
        f"<input type='hidden' name='ref' value='{_esc(r['ref'])}'><button class='btn'>Install</button></form>"
        f"<form class='form' method='post' action='/library/rate'>{csrf}"
        f"<input type='hidden' name='ref' value='{_esc(r['ref'])}'><label>Your rating <select name='stars'>"
        + "".join(f"<option>{n}</option>" for n in (5, 4, 3, 2, 1)) +
        "</select></label><button class='btn ghost'>Rate</button></form></div>" for r in rows)
    search = (f"<form class='card form' method='get' action='/library'><label>Search <input name='q' "
              f"value='{_esc(query)}' maxlength='100'></label><button class='btn ghost'>Search</button></form>")
    empty = "" if rows else ("<div class='card'><p>Nothing is listed yet. Share one with "
                             "<code>aistudio library pack</code> and <code>aistudio library publish</code>.</p></div>")
    note = ("<p class='mut small'>Installing needs the trainer role. Every listed file was checked for personal "
            "details and an accepted licence, and its score was measured here, not taken from its author.</p>")
    return app.page("Library", msg + search + cards + empty + note, "/library")


def _require(app, permission: str, target: str) -> None:
    from aistudio.security.rbac import PermissionDenied, require
    try:
        require(permission, user=app.user, roles_file=app.roles, audit=app.audit, target=target)
    except PermissionDenied as exc:
        raise LibraryPageError(str(exc)) from exc


def handle_post(app, path: str, form: dict[str, str]) -> str:
    ref = form.get("ref", "")
    try:
        if path == "/library/install":
            _require(app, "register", f"ui:library:{ref}")
            res = install(app.root, ref, app.root / "runs")
            app.audit.append(app.user, "library.install", res["installed"], {"run_dir": res["run_dir"]})
            extra = f" Its licence says: {res['licence_note']}." if res["licence_note"] else ""
            return library_page(app, app.token, msg=f"<div class='note'>Installed as {_esc(res['run_dir'])}."
                                                    f"{_esc(extra)}</div>")
        if path == "/library/rate":
            _require(app, "read", f"ui:library:{ref}")
            try:
                stars = int(form.get("stars", ""))
            except ValueError:
                stars = 0
            res = rate(app.root, ref, app.user, stars)
            return library_page(app, app.token, msg=f"<div class='note'>Thanks. {_esc(res['ref'])} is now rated "
                                                    f"{res['stars']} of 5.</div>")
    except (SpecialistError, LibraryPageError) as exc:
        return library_page(app, app.token, msg=f"<div class='note'>{_esc(exc)}</div>")
    raise LibraryPageError("no such action")

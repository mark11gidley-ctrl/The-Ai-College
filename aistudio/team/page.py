"""Studio /admin page: a read-only view of the workspace health check, the team policy and, on an
on-site server, the server checks. Only admins (configure) can open it; changes stay on the command line."""
from __future__ import annotations

import html
import json


class AdminPageError(ValueError):
    pass


def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def _require(app) -> None:
    from aistudio.security.rbac import PermissionDenied, require
    try:
        require("configure", user=app.user, roles_file=app.roles, audit=app.audit, target="ui:admin")
    except PermissionDenied as exc:
        raise AdminPageError(str(exc)) from exc


def admin_page(app) -> str:
    from aistudio.onsite import CONFIG, doctor
    from aistudio.team.cli import health
    _require(app)
    h = health(app.root)
    problems = "".join(f"<li>{_esc(p)}</li>" for p in h["problems"])
    pol = "".join(f"<tr><td>{_esc(k)}</td><td>{_esc(json.dumps(v))}</td></tr>" for k, v in h["policy"].items())
    body = ["<div class='card'><h3>Workspace health</h3>",
            f"<ul>{problems}</ul>" if problems else "<p>No problems found.</p>",
            f"<p class='mut small'>Admins: {_esc(', '.join(h['admins']) or 'none named')}. "
            f"Datasets checked: {h['datasets']}.</p></div>",
            f"<div class='card'><h3>Policy</h3><table>{pol}</table>"
            "<p class='mut small'>Change it with: aistudio admin policy set KEY VALUE</p></div>"]
    if (app.root / CONFIG).exists():
        d = doctor(app.root)
        rows = "".join(
            f"<tr><td>{_esc(c['name'])}</td><td>{'ok' if c['ok'] else ('fix first' if c['blocking'] else 'warning')}"
            f"</td><td>{_esc(c['detail'])}</td></tr>" for c in d["checks"])
        body.append(f"<div class='card'><h3>On-site server</h3><table><tr><th>Check</th><th>State</th>"
                    f"<th>Detail</th></tr>{rows}</table></div>")
    return app.page("Admin", "".join(body), "")

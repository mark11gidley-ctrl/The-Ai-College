"""`aistudio library`: pack, verify, publish, list, show, install, rate, report, takedown, remix and
export-index. Reading needs nothing beyond read; publishing and installing need register; remixing needs
train; reports and takedowns need delete (admins)."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes

ROOT = Path(".")


def _me() -> str:
    from aistudio.security.rbac import current_user
    return current_user()


def _guarded(fn):
    def run(a) -> int:
        from aistudio.library.specialist import SpecialistError
        try:
            out = fn(a)
        except SpecialistError as exc:
            print(str(exc))
            return exitcodes.VALIDATION
        if isinstance(out, int):
            return out
        print(json.dumps(out, indent=2))
        return exitcodes.OK
    return run


def _gate(permission: str, target: str) -> str:
    from aistudio.security.gate import gate
    return gate(permission, target)


def _audit(action: str, target: str, details: dict) -> None:
    from aistudio.security.audit import record_action
    record_action(action, target, details)


@_guarded
def _pack(a):
    from aistudio.library.specialist import pack
    _gate("read", a.run)
    return pack(a.run, a.test, a.output, name=a.name, version=a.version, licence=a.licence,
                author=a.author, description=a.description)


@_guarded
def _verify(a):
    from aistudio.library.specialist import verify
    res = verify(a.file)
    res.pop("manifest")
    print(json.dumps(res, indent=2))
    return exitcodes.OK if res["matches_claim"] else exitcodes.VALIDATION


@_guarded
def _publish(a):
    from aistudio.library.catalogue import publish
    from aistudio.team.policy import check_publish
    check_publish(_gate("register", f"library:{a.file}"), ROOT)
    res = publish(ROOT, a.file, _me())
    _audit("library.publish", res["listed"], {"accuracy": res["verified"]["accuracy"]})
    return res


@_guarded
def _list(a):
    from aistudio.library.catalogue import list_entries
    _gate("read", "library")
    return list_entries(ROOT, a.query or "")


@_guarded
def _show(a):
    from aistudio.library.catalogue import show
    _gate("read", f"library:{a.ref}")
    return show(ROOT, a.ref)


@_guarded
def _install(a):
    from aistudio.library.catalogue import install
    _gate("register", f"library:{a.ref}")
    res = install(ROOT, a.ref, a.runs)
    _audit("library.install", res["installed"], {"run_dir": res["run_dir"]})
    return res


@_guarded
def _rate(a):
    from aistudio.library.catalogue import rate
    _gate("read", f"library:{a.ref}")
    return rate(ROOT, a.ref, _me(), a.stars)


@_guarded
def _report(a):
    from aistudio.library.catalogue import report
    _gate("read", f"library:{a.ref}")
    res = report(ROOT, a.ref, _me(), a.reason)
    _audit("library.report", res["ref"], {})
    return res


@_guarded
def _reports(a):
    from aistudio.library.catalogue import reports
    _gate("delete", "library:reports")
    return reports(ROOT)


@_guarded
def _takedown(a):
    from aistudio.library.catalogue import takedown
    _gate("delete", f"library:{a.ref}")
    res = takedown(ROOT, a.ref, _me(), a.reason)
    _audit("library.takedown", res["removed"], {"reason": a.reason})
    return res


@_guarded
def _remix(a):
    from aistudio.library.catalogue import remix
    _gate("train", f"library:{a.ref}")
    res = remix(ROOT, a.ref, a.data, a.run, seed=a.seed)
    _audit("library.remix", res["forked_from"], {"run_dir": res["run_dir"]})
    return res


@_guarded
def _export(a):
    from aistudio.library.catalogue import export_index
    _gate("read", "library")
    return export_index(ROOT, a.output)


@_guarded
def _site(a):
    from aistudio.library.site import build
    _gate("read", "library")
    return build(ROOT, a.output, title=a.title)


def add_library_commands(sub) -> None:
    lb = sub.add_parser("library", help="share, check and install specialists").add_subparsers(
        dest="action", required=True)
    p = lb.add_parser("pack", help="make a .aicspec file from a trained run and its test set")
    p.add_argument("run"); p.add_argument("--test", required=True); p.add_argument("-o", "--output", required=True)
    p.add_argument("--name", required=True); p.add_argument("--version", default="1.0.0")
    p.add_argument("--licence", required=True); p.add_argument("--author", required=True)
    p.add_argument("--description", required=True); p.set_defaults(fn=_pack)
    v = lb.add_parser("verify", help="check a file and score its test set here"); v.add_argument("file")
    v.set_defaults(fn=_verify)
    pu = lb.add_parser("publish", help="list a verified file in this library"); pu.add_argument("file")
    pu.set_defaults(fn=_publish)
    li = lb.add_parser("list"); li.add_argument("query", nargs="?"); li.set_defaults(fn=_list)
    s = lb.add_parser("show"); s.add_argument("ref"); s.set_defaults(fn=_show)
    i = lb.add_parser("install"); i.add_argument("ref"); i.add_argument("--runs", default="runs")
    i.set_defaults(fn=_install)
    r = lb.add_parser("rate"); r.add_argument("ref"); r.add_argument("stars", type=int); r.set_defaults(fn=_rate)
    rp = lb.add_parser("report", help="tell an admin something is wrong with a listing")
    rp.add_argument("ref"); rp.add_argument("--reason", required=True); rp.set_defaults(fn=_report)
    lb.add_parser("reports", help="open reports (admins)").set_defaults(fn=_reports)
    t = lb.add_parser("takedown", help="remove a listing and block its file (admins)")
    t.add_argument("ref"); t.add_argument("--reason", required=True); t.set_defaults(fn=_takedown)
    rm = lb.add_parser("remix", help="retrain a listed specialist's settings on your own data")
    rm.add_argument("ref"); rm.add_argument("--data", required=True); rm.add_argument("--run", required=True)
    rm.add_argument("--seed", type=int, default=0); rm.set_defaults(fn=_remix)
    e = lb.add_parser("export-index", help="write the listing as JSON for a website (no model files)")
    e.add_argument("-o", "--output", required=True); e.set_defaults(fn=_export)
    st = lb.add_parser("site", help="write the listing as static web pages for a community site (no model files)")
    st.add_argument("-o", "--output", required=True)
    st.add_argument("--title", default="Specialists from The Ai College"); st.set_defaults(fn=_site)

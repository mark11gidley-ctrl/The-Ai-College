"""Plugin CLI: list and verify are read-only; install and manifest are gated."""
from __future__ import annotations

import json
from pathlib import Path

from aistudio import exitcodes

PLUGINS = Path(".aistudio") / "plugins"


def _list(a) -> int:
    from aistudio.plugins import list_installed
    from aistudio.security.gate import gate
    gate("read", "plugins")
    rows = list_installed(PLUGINS)
    print(json.dumps(rows, indent=2))
    return exitcodes.OK if all(r["ok"] for r in rows) else exitcodes.VALIDATION


def _verify(a) -> int:
    from aistudio.plugins import verify
    res = verify(a.path)
    print(json.dumps(res, indent=2))
    return exitcodes.OK if res["ok"] else exitcodes.VALIDATION


def _install(a) -> int:
    from aistudio.plugins import PluginError, install
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", a.path)
    try:
        res = install(a.path, PLUGINS)
    except PluginError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_action("plugin.install", res["installed"], {"version": res["version"]})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _manifest(a) -> int:
    from aistudio.plugins import make_manifest
    from aistudio.security.gate import gate
    gate("configure", a.path)
    print(json.dumps(make_manifest(a.path, a.name, a.version, a.entry), indent=2))
    return exitcodes.OK


def add_plugin_commands(sub) -> None:
    pg = sub.add_parser("plugin", help="plugin folders (never run at install)").add_subparsers(dest="action", required=True)
    pg.add_parser("list").set_defaults(fn=_list)
    v = pg.add_parser("verify"); v.add_argument("path"); v.set_defaults(fn=_verify)
    i = pg.add_parser("install"); i.add_argument("path"); i.set_defaults(fn=_install)
    m = pg.add_parser("manifest", help="author step: write plugin.json with hashes")
    m.add_argument("path"); m.add_argument("--name", required=True); m.add_argument("--version", required=True)
    m.add_argument("--entry", required=True); m.set_defaults(fn=_manifest)

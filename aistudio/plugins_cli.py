"""Plugin CLI: list and verify are read-only; install, manifest and trust need configure; run needs train
and a trusted, unchanged plugin."""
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
    print(json.dumps(make_manifest(a.path, a.name, a.version, a.entry, kind=a.kind), indent=2))
    return exitcodes.OK


def _trust(a) -> int:
    from aistudio.plugin_runner import trust
    from aistudio.plugins import PluginError
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.security.rbac import current_user
    gate("configure", f"plugin:{a.name}")
    try:
        res = trust(PLUGINS, a.name, by=current_user())
    except PluginError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_action("plugin.trust", a.name, {"version": res["version"], "digest": res["digest"]})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _untrust(a) -> int:
    from aistudio.plugin_runner import untrust
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"plugin:{a.name}")
    done = untrust(PLUGINS, a.name)
    if done:
        record_action("plugin.untrust", a.name, {})
    print(json.dumps({"untrusted": a.name, "was_trusted": done}, indent=2))
    return exitcodes.OK


def _run(a) -> int:
    from aistudio.plugin_runner import read_jsonl, run_transform, write_jsonl
    from aistudio.plugins import PluginError
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", f"plugin:{a.name}")
    records = read_jsonl(a.input)
    try:
        out = run_transform(PLUGINS, a.name, records, timeout=a.timeout)
    except PluginError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    write_jsonl(a.output, out)
    record_action("plugin.run", a.name, {"in": len(records), "out": len(out)})
    print(json.dumps({"plugin": a.name, "records_in": len(records), "records_out": len(out), "output": a.output}, indent=2))
    return exitcodes.OK


def _new(a) -> int:
    from aistudio.plugin_runner import scaffold
    from aistudio.plugins import PluginError
    try:
        d = scaffold(a.folder, a.name)
    except PluginError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    print(f"example transform plugin written to {d}. Edit main.py, then re-run: "
          f"aistudio plugin manifest {d} --name {a.name} --version 0.1.0 --entry main.py")
    return exitcodes.OK


def add_plugin_commands(sub) -> None:
    pg = sub.add_parser("plugin", help="plugin folders (never run at install)").add_subparsers(dest="action", required=True)
    pg.add_parser("list").set_defaults(fn=_list)
    v = pg.add_parser("verify"); v.add_argument("path"); v.set_defaults(fn=_verify)
    i = pg.add_parser("install"); i.add_argument("path"); i.set_defaults(fn=_install)
    m = pg.add_parser("manifest", help="author step: write plugin.json with hashes")
    m.add_argument("path"); m.add_argument("--name", required=True); m.add_argument("--version", required=True)
    m.add_argument("--entry", required=True); m.add_argument("--kind", default="transform"); m.set_defaults(fn=_manifest)
    t = pg.add_parser("trust", help="allow an installed plugin to run (admin); changes to it undo this")
    t.add_argument("name"); t.set_defaults(fn=_trust)
    u = pg.add_parser("untrust"); u.add_argument("name"); u.set_defaults(fn=_untrust)
    r = pg.add_parser("run", help="run a trusted transform plugin on a JSONL file")
    r.add_argument("name"); r.add_argument("--input", required=True); r.add_argument("--output", required=True)
    r.add_argument("--timeout", type=float, default=60.0); r.set_defaults(fn=_run)
    n = pg.add_parser("new", help="author step: write an example transform plugin")
    n.add_argument("folder"); n.add_argument("--name", required=True); n.set_defaults(fn=_new)

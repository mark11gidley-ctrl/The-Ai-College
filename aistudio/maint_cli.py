"""CLI: export, import, verify, cache, migrate, runs show|tail|compare, completion."""
from __future__ import annotations

import json
import sys

from aistudio import bundle as B
from aistudio import maintenance as M


def add_maintenance_commands(sub) -> None:
    ex = sub.add_parser("export", help="export a run to a .aisb bundle"); ex.add_argument("run_dir")
    ex.add_argument("--out", required=True); ex.set_defaults(fn=_export)
    im = sub.add_parser("import", help="import a .aisb bundle after verifying it"); im.add_argument("bundle")
    im.add_argument("--dest", required=True); im.set_defaults(fn=_import)
    vf = sub.add_parser("verify-bundle", help="check a bundle's checksums without importing"); vf.add_argument("bundle")
    vf.set_defaults(fn=_verify)

    ca = sub.add_parser("cache", help="feature cache: status, prune").add_subparsers(dest="action", required=True)
    cs = ca.add_parser("status"); cs.add_argument("--dir", default=".aistudio/cache"); cs.set_defaults(fn=_cache_status)
    cp = ca.add_parser("prune"); cp.add_argument("--dir", default=".aistudio/cache")
    cp.add_argument("--dry-run", action="store_true"); cp.add_argument("--yes", action="store_true")
    cp.add_argument("--legacy-only", action="store_true"); cp.set_defaults(fn=_cache_prune)

    mg = sub.add_parser("migrate", help="detect older layouts; dry run unless --apply"); mg.add_argument("--apply", action="store_true")
    mg.set_defaults(fn=_migrate)

    rn = sub.add_parser("run", help="show, tail or compare runs").add_subparsers(dest="action", required=True)
    rs = rn.add_parser("show"); rs.add_argument("run_dir"); rs.set_defaults(fn=_run_show)
    rt = rn.add_parser("tail"); rt.add_argument("run_dir"); rt.add_argument("-n", type=int, default=10); rt.set_defaults(fn=_run_tail)
    rc = rn.add_parser("compare"); rc.add_argument("a"); rc.add_argument("b"); rc.set_defaults(fn=_run_compare)

    cm = sub.add_parser("completion", help="print a shell completion script"); cm.add_argument("shell", choices=("bash", "zsh", "powershell"))
    cm.set_defaults(fn=_completion)


def _p(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _export(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("read", a.out)
    try:
        out = B.export_bundle(a.run_dir, a.out)
        record_action("bundle.export", a.out, {"run": a.run_dir, "files": out["files"]})
        _p(out)
    except B.BundleError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def _import(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", a.dest)
    try:
        out = B.import_bundle(a.bundle, a.dest)
        record_action("bundle.import", a.dest, {"bundle": a.bundle, "files": out["files"]})
        _p(out)
    except B.BundleError as exc:
        print(f"import refused: {exc}", file=sys.stderr)
        return 2
    return 0


def _verify(a) -> int:
    try:
        _p(B.verify_bundle(a.bundle))
    except B.BundleError as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 2
    return 0


def _cache_status(a) -> int:
    _p(M.cache_status(a.dir))
    return 0


def _cache_prune(a) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    dry = a.dry_run or not a.yes
    if not dry:
        gate("delete", a.dir)
        out = M.cache_prune(a.dir, dry_run=False, confirm=True, legacy_only=a.legacy_only)
        record_action("cache.prune", a.dir, {"removed": out.get("removed", 0)})
        _p(out)
        return 0
    if not dry:
        print("This deletes feature-cache entries. Re-run with --yes to confirm after reviewing the dry run.",
              file=sys.stderr)
    _p(M.cache_prune(a.dir, dry_run=dry, confirm=a.yes and not a.dry_run, legacy_only=a.legacy_only))
    return 0


def _migrate(a) -> int:
    if a.apply:
        print("migrate --apply is not enabled: the only steps are reviewed by hand. Review the dry run first.",
              file=sys.stderr)
        return 2
    _p(M.migrate("."))
    return 0


def _run_show(a) -> int:
    _p(M.run_show(a.run_dir))
    return 0


def _run_tail(a) -> int:
    _p(M.run_tail(a.run_dir, a.n))
    return 0


def _run_compare(a) -> int:
    _p(M.run_compare(a.a, a.b))
    return 0


def _completion(a) -> int:
    from aistudio.cli import build_parser
    print(M.completion_script(a.shell, build_parser()), end="")
    return 0

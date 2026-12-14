"""`aistudio server init|doctor|backup|start`: the on-site server edition. Every command needs configure
(workspace admins), since each one reads or changes how the whole workspace is served."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from aistudio import exitcodes

ROOT = Path(".")


def _init(a) -> int:
    from aistudio.onsite import init
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", "server init")
    res = init(ROOT, host=a.host, port=a.port, tls_cert=a.tls_cert, tls_key=a.tls_key,
               backup_dir=a.backup_dir, backup_keep=a.keep, service_user=a.service_user, force=a.force)
    record_action("server.init", str(ROOT / ".aistudio" / "server.json"),
                  {"host": a.host, "port": a.port, "tls": bool(a.tls_cert)})
    print(json.dumps(res, indent=2))
    print("Next: aistudio server doctor (deploy/README.txt has the rest)", file=sys.stderr)
    return exitcodes.OK


def _doctor(a) -> int:
    from aistudio.onsite import doctor
    from aistudio.security.gate import gate
    gate("configure", "server doctor")
    res = doctor(ROOT)
    print(json.dumps(res, indent=2))
    return exitcodes.OK if res["ready"] else exitcodes.VALIDATION


def _backup(a) -> int:
    from aistudio.onsite import backup
    from aistudio.security.audit import record_action
    from aistudio.security.crypto import load_key
    from aistudio.security.gate import gate
    gate("configure", "server backup")
    res = backup(ROOT, key=load_key())
    record_action("server.backup", res["archive"], {"files": res["files"], "removed": len(res["removed"])})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _start(a) -> int:
    from aistudio.onsite import doctor, load
    from aistudio.security.gate import gate
    from aistudio.webui import UIError, serve
    gate("configure", "server start")
    report = doctor(ROOT)
    if not report["ready"]:
        for c in report["checks"]:
            if c["blocking"] and not c["ok"]:
                print(f"server: {c['name']}: {c['detail']}", file=sys.stderr)
        print("server: not starting until these are fixed (aistudio server doctor shows every check)",
              file=sys.stderr)
        return exitcodes.VALIDATION
    for name in report["warnings"]:
        detail = next(c["detail"] for c in report["checks"] if c["name"] == name)
        print(f"server: warning: {name}: {detail}", file=sys.stderr)
    cfg = load(ROOT)

    def resolve(p):
        return None if not p else str(p if Path(p).is_absolute() else ROOT / p)

    def ready(httpd):
        print(f"The Ai College server on {httpd.scheme}://{cfg['host']}:{httpd.server_address[1]}/ "
              "(sign-in required)", flush=True)
    try:
        httpd = serve(ROOT, cfg["host"], cfg["port"], ready=ready, accounts=True,
                      tls_cert=resolve(cfg.get("tls_cert")), tls_key=resolve(cfg.get("tls_key")))
        httpd.serve_forever()
    except UIError as exc:
        print(f"server: {exc}", file=sys.stderr)
        return exitcodes.VALIDATION
    except KeyboardInterrupt:
        pass
    return exitcodes.OK


def add_server_commands(sub) -> None:
    s = sub.add_parser("server", help="on-site server edition: set up, check, back up and start")
    ss = s.add_subparsers(dest="action", required=True)
    i = ss.add_parser("init", help="write .aistudio/server.json and deploy/ service files")
    i.add_argument("--host", required=True, help="address to listen on, e.g. 0.0.0.0 for the whole network")
    i.add_argument("--port", type=int, default=8443)
    i.add_argument("--tls-cert", help="PEM certificate (required unless the host is loopback)")
    i.add_argument("--tls-key", help="PEM private key for --tls-cert")
    i.add_argument("--backup-dir", default="backups")
    i.add_argument("--keep", type=int, default=7, help="how many nightly backups to keep")
    i.add_argument("--service-user", default="aicollege")
    i.add_argument("--force", action="store_true", help="replace files from an earlier init")
    i.set_defaults(fn=_init)
    ss.add_parser("doctor", help="check the server is safe to start").set_defaults(fn=_doctor)
    ss.add_parser("backup", help="make an encrypted backup and keep the newest few").set_defaults(fn=_backup)
    ss.add_parser("start", help="serve the Studio with sign-in and HTTPS").set_defaults(fn=_start)

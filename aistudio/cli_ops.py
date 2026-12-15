"""CLI commands for the registry, serving, sweeps, tracking, jobs, and access control.

Wired into aistudio.cli.build_parser by add_commands(). Each mutating command calls
require() so the role checks run before anything changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from aistudio.data import read_records, stratified_split
from aistudio.jobs import LocalBackend
from aistudio.registry import Registry, RegistryError
from aistudio.security.audit import AuditLog
from aistudio.security.rbac import current_user, require

ROLES = Path(".aistudio") / "roles.json"
TRACK_DB = Path(".aistudio") / "tracking.db"
REG_ROOT = Path("registry")


def _audit() -> AuditLog:
    return AuditLog(Path(".aistudio") / "audit.log")


def _need(perm: str, args) -> str:
    return require(perm, user=current_user(), roles_file=ROLES, audit=_audit(), target=getattr(args, "cmd", ""))


# ---- registry ------------------------------------------------------------
def cmd_registry(args) -> int:
    reg = Registry(REG_ROOT, audit=_audit())
    if args.action == "list":
        print(json.dumps(reg.models(), indent=2))
        return 0
    if args.action == "register":
        _need("register", args)
        try:
            entry = reg.register(args.name, args.run_dir, license=args.license, author=args.author,
                                 parent=args.parent, accept_license=args.accept_license,
                                 actor=current_user())
        except RegistryError as exc:
            print(f"registry: {exc}", file=sys.stderr)
            return 4
        print(json.dumps(entry, indent=2))
        return 0
    if args.action == "promote":
        _need("promote", args)
        reg.promote(args.name, args.version, actor=current_user(), reason=args.reason or "")
        print(f"{args.name} v{args.version} is now production")
        return 0
    if args.action == "rollback":
        _need("rollback", args)
        target = reg.rollback(args.name, actor=current_user(), reason=args.reason or "")
        print(f"{args.name} rolled back to v{target}")
        return 0
    if args.action == "verify":
        ok = reg.verify(args.name, args.version)
        print("checksum ok" if ok else "CHECKSUM MISMATCH")
        return 0 if ok else 1
    return 2


# ---- serving -------------------------------------------------------------
def cmd_serve(args) -> int:
    from aistudio.serve import make_server
    reg = Registry(REG_ROOT, audit=_audit())
    from pathlib import Path as _P
    keys = args.api_keys or (str(_P(".aistudio") / "api_keys.json")
                             if (_P(".aistudio") / "api_keys.json").exists() else None)
    httpd, _ = make_server(reg, args.models, host=args.host, port=args.port, api_keys_file=keys,
                           key_rate_capacity=args.key_rate_capacity, key_rate_refill=args.key_rate_refill,
                           audit=_audit(), tls_cert=args.tls_cert, tls_key=args.tls_key)
    auth = "API keys required" if keys else "no API keys configured"
    from aistudio.serve import _is_loopback
    reach = "loopback only" if _is_loopback(args.host) else "reachable from your network"
    print(f"serving {args.models} on {httpd.scheme}://{args.host}:{httpd.server_address[1]} "
          f"({reach}; {auth}; Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


# ---- sweeps --------------------------------------------------------------
def cmd_sweep(args) -> int:
    from aistudio.sweep import grid, markdown_table, random_search, run_trials
    _need("train", args)
    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    base = spec.get("base", {})
    space = spec["space"]
    recs = read_records(args.data)
    splits = stratified_split(recs, val=0.2, test=0.2, seed=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.method == "grid":
        results = run_trials(grid(space), splits, out / "runs", base=base, workers=args.workers)
    elif args.method == "random":
        results = run_trials(random_search(space, args.n, seed=args.seed), splits, out / "runs",
                             base=base, workers=args.workers)
    else:
        from aistudio.sweep import successive_halving as sh
        results = sh(grid(space), splits, out / "runs", base=base, workers=args.workers)
    table = markdown_table(results)
    (out / "results.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


# ---- tracking ------------------------------------------------------------
def cmd_track(args) -> int:
    from aistudio.tracking import Tracker
    tr = Tracker(TRACK_DB)
    if args.action == "ingest":
        _need("train", args)
        print(tr.ingest(args.run_dir))
    elif args.action == "search":
        for row in tr.search(status=args.status, tag=args.tag):
            print(json.dumps(row))
    elif args.action == "tag":
        _need("train", args)
        tr.tag(args.run_id, args.tag)
    elif args.action == "note":
        _need("train", args)
        tr.note(args.run_id, current_user(), args.text)
    elif args.action == "compare":
        print(json.dumps(tr.compare(args.a, args.b), indent=2))
    return 0


# ---- jobs ----------------------------------------------------------------
def cmd_jobs(args) -> int:
    b = LocalBackend(Path(".aistudio") / "jobs")
    if args.action == "submit":
        _need("train", args)
        job = b.submit({"config": args.config, "data": args.data, "run_dir": args.run_dir,
                        "allow_sensitive": args.allow_sensitive})
        print(job)
    elif args.action == "status":
        print(b.status(args.job))
    elif args.action == "logs":
        print(b.logs(args.job))
    elif args.action == "cancel":
        _need("train", args)
        b.cancel(args.job)
        print("cancel requested; the run checkpoints before stopping")
    elif args.action == "fetch":
        print(b.fetch(args.job))
    return 0


# ---- access control ------------------------------------------------------
def cmd_access(args) -> int:
    if args.action == "whoami":
        from aistudio.security.rbac import role_of
        user = current_user()
        print(json.dumps({"user": user, "role": role_of(user, ROLES)}, indent=2))
    elif args.action == "set":
        _need("promote", args)
        roles = json.loads(ROLES.read_text(encoding="utf-8")) if ROLES.exists() else {}
        roles[args.user] = args.role
        ROLES.parent.mkdir(parents=True, exist_ok=True)
        ROLES.write_text(json.dumps(roles, indent=2), encoding="utf-8")
        _audit().append(current_user(), "set_role", args.user, {"role": args.role})
        print(f"{args.user} is now {args.role}")
    return 0


# ---- dependency lock -----------------------------------------------------
def cmd_lock(args) -> int:
    from importlib import metadata
    names = ["numpy", "PyYAML", "cryptography", "pillow"]
    lines = []
    for n in names:
        try:
            lines.append(f"{n}=={metadata.version(n)}")
        except metadata.PackageNotFoundError:
            pass
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(lines)} pinned packages")
    return 0


def cmd_images(args) -> int:
    from aistudio.data.images import exact_duplicates, near_duplicate_clusters, scan_folder, write_manifest
    out = scan_folder(args.folder)
    n = write_manifest(args.manifest, out["items"])
    print(json.dumps({"images": n, "corrupt": out["corrupt"],
                      "exact_duplicate_groups": exact_duplicates(out["items"]),
                      "near_duplicate_groups": near_duplicate_clusters(out["items"])}, indent=2))
    return 0


def cmd_preview(args) -> int:
    from aistudio.data.preview import write
    recs = read_records(args.file)
    print(write(recs, args.output, title=Path(args.file).name))
    return 0


def add_commands(sub) -> None:
    im = sub.add_parser("images", help="scan an image folder: label, corrupt files, duplicates")
    im.add_argument("folder"); im.add_argument("--manifest", default="manifest.jsonl")
    im.set_defaults(fn=cmd_images)
    pv = sub.add_parser("preview", help="write a static HTML preview of a dataset")
    pv.add_argument("file"); pv.add_argument("-o", "--output", default="preview.html")
    pv.set_defaults(fn=cmd_preview)
    reg_p = sub.add_parser("registry", help="model registry")
    reg = reg_p.add_subparsers(dest="action", required=True)
    reg.add_parser("list").set_defaults(fn=cmd_registry)
    r = reg.add_parser("register"); r.add_argument("name"); r.add_argument("run_dir")
    r.add_argument("--license", required=True); r.add_argument("--author", required=True)
    r.add_argument("--parent"); r.add_argument("--accept-license", action="store_true")
    r.set_defaults(fn=cmd_registry)
    for act in ("promote", "verify"):
        p = reg.add_parser(act); p.add_argument("name"); p.add_argument("version", type=int)
        p.add_argument("--reason"); p.set_defaults(fn=cmd_registry)
    rb = reg.add_parser("rollback"); rb.add_argument("name"); rb.add_argument("--reason")
    rb.set_defaults(fn=cmd_registry)

    sv = sub.add_parser("serve", help="serve production models (loopback, or your network with TLS and keys)")
    sv.set_defaults(fn=cmd_serve)
    sv.add_argument("models", nargs="+"); sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--api-keys", default=None,
                    help="key file from `keys issue`; /predict and /metrics then need a key "
                         "(default: .aistudio/api_keys.json if it exists)")
    sv.add_argument("--tls-cert", help="PEM certificate; serve over HTTPS")
    sv.add_argument("--tls-key", help="PEM private key for --tls-cert")
    sv.add_argument("--key-rate-capacity", type=int, default=20)
    sv.add_argument("--key-rate-refill", type=float, default=10.0)

    sw = sub.add_parser("sweep", help="hyperparameter search")
    sw.add_argument("spec", help="YAML with base: and space:"); sw.add_argument("data")
    sw.add_argument("--method", choices=["grid", "random", "halving"], default="grid")
    sw.add_argument("-n", type=int, default=6); sw.add_argument("--seed", type=int, default=0)
    sw.add_argument("--workers", type=int, default=None); sw.add_argument("--out", default="sweeps/latest")
    sw.set_defaults(fn=cmd_sweep)

    tk = sub.add_parser("track", help="experiment tracking").add_subparsers(dest="action", required=True)
    tk.add_parser("ingest").add_argument("run_dir")
    ts = tk.add_parser("search"); ts.add_argument("--status"); ts.add_argument("--tag")
    tt = tk.add_parser("tag"); tt.add_argument("run_id"); tt.add_argument("tag")
    tn = tk.add_parser("note"); tn.add_argument("run_id"); tn.add_argument("text")
    tc = tk.add_parser("compare"); tc.add_argument("a"); tc.add_argument("b")
    for name in ("ingest", "search", "tag", "note", "compare"):
        tk.choices[name].set_defaults(fn=cmd_track)

    jb = sub.add_parser("jobs", help="local jobs").add_subparsers(dest="action", required=True)
    js = jb.add_parser("submit"); js.add_argument("config"); js.add_argument("data"); js.add_argument("run_dir")
    js.add_argument("--allow-sensitive", action="store_true"); js.set_defaults(fn=cmd_jobs)
    for act in ("status", "logs", "cancel", "fetch"):
        jb.add_parser(act).add_argument("job")
        jb.choices[act].set_defaults(fn=cmd_jobs)

    ac = sub.add_parser("access", help="roles").add_subparsers(dest="action", required=True)
    ac.add_parser("whoami").set_defaults(fn=cmd_access)
    aset = ac.add_parser("set"); aset.add_argument("user")
    aset.add_argument("role", choices=["viewer", "trainer", "admin"]); aset.set_defaults(fn=cmd_access)

    cp = sub.add_parser("compare", help="per-example win rate of two runs on one dataset")
    cp.add_argument("run_a"); cp.add_argument("run_b"); cp.add_argument("data")
    cp.add_argument("--details", action="store_true")
    from aistudio.cli import DEFAULT_AUDIT
    cp.add_argument("--audit", default=str(DEFAULT_AUDIT))
    cp.set_defaults(fn=cmd_compare)
    lk = sub.add_parser("lock", help="write requirements.lock")
    lk.add_argument("--out", default="requirements.lock"); lk.set_defaults(fn=cmd_lock)


def cmd_compare(args) -> int:
    from aistudio.cli import _read
    from aistudio.eval.compare import win_rate
    from aistudio.eval.run import predict_labels

    recs, _meta = _read(Path(args.data), args, "read_for_eval")
    known = [r for r in recs if r.label is not None]
    truth = [r.label for r in known]
    pa = predict_labels(args.run_a, known)
    pb = predict_labels(args.run_b, known)
    result = win_rate(truth, pa, pb)
    result["run_a"], result["run_b"], result["n"] = args.run_a, args.run_b, len(known)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    if args.details:
        for row in result["rows"]:
            print(json.dumps(row))
    return 0

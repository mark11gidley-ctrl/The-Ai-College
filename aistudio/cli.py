"""Command line interface.

  python3 -m aistudio doctor
  python3 -m aistudio keygen
  python3 -m aistudio data validate|clean|stats|info|classify|encrypt|scan-pii FILE
  python3 -m aistudio data delete FILE --ids a,b --yes
  python3 -m aistudio data purge DIR [--yes]
  python3 -m aistudio train CONFIG DATA RUN_DIR [--allow-sensitive]
  python3 -m aistudio eval RUN_DIR DATA [--no-cache]
  python3 -m aistudio runs list [DIR]
  python3 -m aistudio spend status|estimate|record
  python3 -m aistudio audit verify
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

from aistudio.config import RunConfig, _expand_env
from aistudio.data import (
    CleanConfig, DataValidationError, clean, dataset_stats, read_records, stratified_split,
    write_records,
)
from aistudio.data.clean import redact
from aistudio.data.io import READERS
from aistudio.data.schema import validate_records
from aistudio.data.versioning import content_hash
from aistudio.eval import evaluate_run
from aistudio.security.audit import AuditLog
from aistudio.security.classify import (
    CLASSES, PolicyError, check_training, meta_path, read_meta, write_meta,
)
from aistudio.security.crypto import CryptoError, decrypt_bytes, encrypt_file, generate_key, load_key
from aistudio.security.deletion import delete_records, find_expired, purge_expired
from aistudio.spend import Ledger, estimate_cost
from aistudio.train import train

STATE = Path(".aistudio")
DEFAULT_LEDGER = STATE / "spend.json"
DEFAULT_AUDIT = STATE / "audit.log"
DEFAULT_TAINTS = STATE / "tainted_runs.json"
DEFAULT_CHECKPOINT_EVERY = 200  # steps; CLI-only default, see docs/phase0-audit.md problem 4


# ---------- helpers -------------------------------------------------------
def _base(path: Path) -> Path:
    """The plaintext name of a possibly encrypted file: data.jsonl.enc -> data.jsonl."""
    return path.with_suffix("") if path.suffix == ".enc" else path


def _audit(args) -> AuditLog:
    return AuditLog(getattr(args, "audit", DEFAULT_AUDIT))


def _read(path: Path, args, action: str):
    """Read records, decrypting .enc files, and audit the read when the data is sensitive."""
    base = _base(path)
    meta = read_meta(base)
    if path.suffix == ".enc":
        key = load_key()
        plain = decrypt_bytes(path.read_bytes(), key, aad=base.name.encode("utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / base.name
            tmp_file.write_bytes(plain)
            recs = read_records(tmp_file)
    else:
        recs = read_records(path)
    if meta and meta["classification"] == "sensitive":
        _audit(args).append("owner", action, str(base), {"records": len(recs)})
    return recs, meta


def _write(records, out: Path, args, action: str, classification: str | None):
    write_records(records, out)
    if classification:
        write_meta(out, classification)
    if classification == "sensitive":
        _audit(args).append("owner", action, str(out), {"records": len(records)})


def _load_config(path: str) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw.setdefault("name", Path(path).stem)
    train_raw = raw.setdefault("train", {})
    if "checkpoint_every_steps" not in train_raw:
        train_raw["checkpoint_every_steps"] = DEFAULT_CHECKPOINT_EVERY
        print(f"note: train.checkpoint_every_steps not set; using {DEFAULT_CHECKPOINT_EVERY}")
    return RunConfig.from_dict(_expand_env(raw))


# ---------- data ----------------------------------------------------------
def cmd_data_validate(args) -> int:
    path = Path(args.file)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        print(f"{path}: unsupported extension", file=sys.stderr)
        return 2
    good, errors = validate_records(reader(path))
    for e in errors:
        print(f"{path}: {e}")
    print(f"{path}: {len(good)} valid, {len(errors)} error(s)")
    return 1 if errors else 0


def cmd_data_clean(args) -> int:
    src = Path(args.file)
    recs, meta = _read(src, args, "read")
    cc = CleanConfig(redact_pii=not args.no_redact, toxicity_wordlist=args.wordlist)
    kept, report = clean(recs, cc)
    _write(kept, Path(args.output), args, "write", meta["classification"] if meta else None)
    print(report.summary())
    print(f"wrote {len(kept)} records to {args.output}")
    return 0


def cmd_data_stats(args) -> int:
    recs, _ = _read(Path(args.file), args, "read")
    print(json.dumps(dataset_stats(recs), indent=2, default=str))
    return 0


def cmd_data_info(args) -> int:
    base = _base(Path(args.file))
    meta = read_meta(base)
    print(json.dumps(meta or {"classification": None, "note": "unclassified"}, indent=2))
    return 0


def cmd_data_classify(args) -> int:
    base = _base(Path(args.file))
    if not base.exists():
        raise FileNotFoundError(base)
    meta = write_meta(base, args.as_class, retention_days=args.retention_days,
                      allow_training=args.allow_training, allow_remote=args.allow_remote,
                      source_url=args.source_url)
    _audit(args).append("owner", "classify", str(base), {"class": args.as_class})
    print(json.dumps(meta, indent=2))
    return 0


def cmd_data_encrypt(args) -> int:
    src = Path(args.file)
    out = encrypt_file(src, load_key())
    _audit(args).append("owner", "encrypt", str(src), {"output": out.name})
    print(f"wrote {out}; the plaintext was left in place")
    if args.remove_original:
        if not args.yes:
            print("refusing to remove the plaintext without --yes", file=sys.stderr)
            return 2
        src.unlink()
        _audit(args).append("owner", "delete_plaintext", str(src), {})
        print(f"removed {src}")
    return 0


def cmd_data_scan_pii(args) -> int:
    recs, _ = _read(Path(args.file), args, "read")
    _, counts = redact(recs)
    flagged = {}
    for index, r in enumerate(recs, start=1):
        _, c = redact([r])
        kinds = sorted(k for k, n in c.items() if n)
        if kinds:
            flagged[r.id or f"record-{index}"] = kinds
    print(json.dumps({"counts": counts, "records_flagged": len(flagged), "flagged_ids": flagged},
                     indent=2))
    print("Review flagged records before training. This report never prints record text.")
    return 0


def cmd_data_delete(args) -> int:
    path = _base(Path(args.file))
    ids = [i for i in args.ids.split(",") if i]
    if not args.yes:
        print(f"would delete {len(ids)} record(s) from {path}; re-run with --yes to confirm")
        return 2
    key = load_key() if os.environ.get("AISTUDIO_KEY") else None
    out = delete_records(path, ids, audit=_audit(args), runs_root=args.runs, taint_path=args.taints,
                         key=key)
    print(json.dumps(out, indent=2))
    if out["tainted_runs"]:
        print("warning: these runs trained on the deleted data and remain tainted. A model can "
              "memorize training data; retrain them or record a documented exception.")
    return 0


def cmd_data_purge(args) -> int:
    expired = find_expired(args.root)
    if not args.yes:
        print(json.dumps({"expired": [str(p) for p in expired],
                          "note": "re-run with --yes to delete these"}, indent=2))
        return 0
    done = purge_expired(args.root, audit=_audit(args), confirm=True)
    print(json.dumps({"deleted": done}, indent=2))
    return 0


# ---------- train / eval / runs ------------------------------------------
def cmd_train(args) -> int:
    from aistudio.train.loop import install_sigterm_handler
    install_sigterm_handler()  # SIGTERM (cloud shutdown, job cancel) checkpoints and stops cleanly
    cfg = _load_config(args.config)
    data_path = Path(args.data)
    recs, meta = _read(data_path, args, "read_for_training")
    try:
        check_training(meta, allow_sensitive_flag=args.allow_sensitive)
    except PolicyError as exc:
        print(f"policy: {exc}", file=sys.stderr)
        return 4
    if not recs:
        print("no records", file=sys.stderr)
        return 2
    splits = stratified_split(recs, val=cfg.split.val, test=cfg.split.test, seed=cfg.split.seed)
    data_hash = content_hash(recs)

    ledger = Ledger(args.ledger)
    est = estimate_cost(hours=args.estimate_hours, hourly_rate=cfg.hardware.gpu_hourly_rate)
    decision = ledger.check(est)
    print(f"cost check: {decision.reason}")
    if not decision.allowed:
        return 3

    res = train(cfg, splits, args.run_dir, data_hash=data_hash)
    if res.cost > 0:
        ledger.record("compute", res.cost, note=f"train {cfg.name}")
    print(json.dumps({"status": res.status, "steps": res.steps, "best_val_loss": res.best_val_loss,
                      "best_checkpoint": res.best_checkpoint, "data_hash": data_hash,
                      "run_dir": str(args.run_dir)}, indent=2))
    return 0


def cmd_eval(args) -> int:
    recs, meta = _read(Path(args.data), args, "read_for_eval")
    res = evaluate_run(args.run_dir, recs, use_cache=not args.no_cache)
    print(json.dumps(res, indent=2))
    return 0


def cmd_runs_list(args) -> int:
    root = Path(args.directory)
    if not root.exists():
        print(f"{root}: not found", file=sys.stderr)
        return 2
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        rp = d / "result.json"
        if not rp.exists():
            print(f"{d.name:<24} (no result.json)")
            continue
        r = json.loads(rp.read_text(encoding="utf-8"))
        print(f"{d.name:<24} {r['status']:<16} steps={r['steps']:<6} "
              f"best_val_loss={r['best_val_loss']} data={r['data_hash'][:12]}")
    return 0


# ---------- spend / audit / keys / doctor --------------------------------
def cmd_spend(args) -> int:
    ledger = Ledger(args.ledger)
    if args.action == "status":
        print(json.dumps(ledger.status(), indent=2))
    elif args.action == "estimate":
        est = estimate_cost(args.hours, args.rate, args.tokens, args.price_per_mtok)
        print(json.dumps({"estimate": est, "decision": ledger.check(est).reason}, indent=2))
    elif args.action == "record":
        ledger.record(args.category, args.amount, args.note or "")
        print(f"recorded ${args.amount:.2f} under {args.category}")
    return 0


def cmd_audit_verify(args) -> int:
    ok, bad = AuditLog(args.log).verify()
    if ok:
        print(f"audit log intact: {args.log}")
        return 0
    print(f"audit log broken at line {bad}: {args.log}", file=sys.stderr)
    return 1


def cmd_keygen(args) -> int:
    print(generate_key())
    print("Store this as AISTUDIO_KEY in your environment or keychain. It is not written anywhere.",
          file=sys.stderr)
    return 0


def cmd_doctor(args) -> int:
    checks = []

    def add(name, ok, detail):
        checks.append((name, ok, detail))

    add("python >= 3.10", sys.version_info >= (3, 10), platform.python_version())
    required = ("numpy", "yaml")
    optional = ("pyarrow", "torch", "safetensors", "PIL", "cryptography")
    for mod in required + optional:
        try:
            m = __import__(mod)
            add(f"module {mod}", True, getattr(m, "__version__", "ok"))
        except ImportError:
            if mod in required:
                add(f"module {mod}", False, "MISSING (required)")
            else:
                add(f"module {mod}", True, "not installed (optional)")
    key_set = bool(os.environ.get("AISTUDIO_KEY"))
    add("AISTUDIO_KEY", True, "set" if key_set else "not set (needed only for encrypted files)")
    free_gb = shutil.disk_usage(Path.cwd()).free / 1e9
    add("free disk >= 5 GB", free_gb >= 5, f"{free_gb:.1f} GB")
    add("cpu count", True, str(os.cpu_count()))
    try:
        mem_kb = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal"))
        add("RAM", True, f"{mem_kb / 1e6:.1f} GB")
    except (OSError, StopIteration):
        add("RAM", True, "unknown")
    gpu = shutil.which("nvidia-smi") is not None
    add("GPU", True, "nvidia-smi found" if gpu else "none (CPU-only; local CPU training only)")
    for name, ok, detail in checks:
        print(f"[{'ok' if ok else '!!'}] {name}: {detail}")
    return 0 if all(ok for _, ok, _ in checks) else 1


# ---------- parser --------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aistudio")
    sub = p.add_subparsers(dest="cmd", required=True)
    audit_default = {"default": str(DEFAULT_AUDIT)}

    d = sub.add_parser("data", help="dataset commands").add_subparsers(dest="action", required=True)
    v = d.add_parser("validate"); v.add_argument("file"); v.set_defaults(fn=cmd_data_validate)
    c = d.add_parser("clean"); c.add_argument("file"); c.add_argument("-o", "--output", required=True)
    c.add_argument("--no-redact", action="store_true"); c.add_argument("--wordlist")
    c.add_argument("--audit", **audit_default); c.set_defaults(fn=cmd_data_clean)
    s = d.add_parser("stats"); s.add_argument("file"); s.add_argument("--audit", **audit_default)
    s.set_defaults(fn=cmd_data_stats)
    i = d.add_parser("info"); i.add_argument("file"); i.set_defaults(fn=cmd_data_info)
    cl = d.add_parser("classify"); cl.add_argument("file")
    cl.add_argument("--as", dest="as_class", required=True, choices=CLASSES)
    cl.add_argument("--retention-days", type=int)
    cl.add_argument("--allow-training", action=argparse.BooleanOptionalAction, default=None)
    cl.add_argument("--allow-remote", action=argparse.BooleanOptionalAction, default=None)
    cl.add_argument("--source-url"); cl.add_argument("--audit", **audit_default)
    cl.set_defaults(fn=cmd_data_classify)
    en = d.add_parser("encrypt"); en.add_argument("file")
    en.add_argument("--remove-original", action="store_true")
    en.add_argument("--yes", action="store_true"); en.add_argument("--audit", **audit_default)
    en.set_defaults(fn=cmd_data_encrypt)
    sp = d.add_parser("scan-pii"); sp.add_argument("file"); sp.add_argument("--audit", **audit_default)
    sp.set_defaults(fn=cmd_data_scan_pii)
    dl = d.add_parser("delete"); dl.add_argument("file")
    dl.add_argument("--ids", required=True, help="comma-separated record ids")
    dl.add_argument("--yes", action="store_true", help="confirm the deletion")
    dl.add_argument("--runs", default="runs"); dl.add_argument("--taints", default=str(DEFAULT_TAINTS))
    dl.add_argument("--audit", **audit_default); dl.set_defaults(fn=cmd_data_delete)
    pg = d.add_parser("purge"); pg.add_argument("root")
    pg.add_argument("--yes", action="store_true", help="confirm deletion of expired data")
    pg.add_argument("--audit", **audit_default); pg.set_defaults(fn=cmd_data_purge)

    t = sub.add_parser("train", help="train from a YAML config and a data file")
    t.add_argument("config"); t.add_argument("data"); t.add_argument("run_dir")
    t.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    t.add_argument("--estimate-hours", type=float, default=0.0)
    t.add_argument("--allow-sensitive", action="store_true",
                   help="allow training on this sensitive dataset (only if its policy permits)")
    t.add_argument("--audit", **audit_default)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="evaluate a run on a dataset")
    e.add_argument("run_dir"); e.add_argument("data")
    e.add_argument("--no-cache", action="store_true"); e.add_argument("--audit", **audit_default)
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("runs").add_subparsers(dest="action", required=True)
    rl = r.add_parser("list"); rl.add_argument("directory", nargs="?", default="runs")
    rl.set_defaults(fn=cmd_runs_list)

    spd = sub.add_parser("spend", help="spend tracker")
    spd.add_argument("action", choices=["status", "estimate", "record"])
    spd.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    spd.add_argument("--hours", type=float, default=0.0)
    spd.add_argument("--rate", type=float, default=0.0)
    spd.add_argument("--tokens", type=int, default=0)
    spd.add_argument("--price-per-mtok", type=float, default=0.0)
    spd.add_argument("--category", choices=["compute", "api", "storage"])
    spd.add_argument("--amount", type=float)
    spd.add_argument("--note")
    spd.set_defaults(fn=cmd_spend)

    au = sub.add_parser("audit").add_subparsers(dest="action", required=True)
    av = au.add_parser("verify"); av.add_argument("--log", default=str(DEFAULT_AUDIT))
    av.set_defaults(fn=cmd_audit_verify)

    sub.add_parser("keygen", help="print a new AISTUDIO_KEY").set_defaults(fn=cmd_keygen)
    from aistudio.cli_ops import add_commands
    add_commands(sub)
    from aistudio.presets import add_commands as add_preset_commands
    add_preset_commands(sub)
    sub.add_parser("doctor", help="check hardware, libraries, and disk").set_defaults(fn=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (DataValidationError, ValueError, FileNotFoundError, PolicyError, CryptoError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

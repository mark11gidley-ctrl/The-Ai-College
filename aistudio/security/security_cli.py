"""CLI for WS6: local accounts (off unless used), key rotation, encrypted backups, and the
data-subject export. Account and key changes need `configure` (admin); reads need `read`."""
from __future__ import annotations

import getpass
import json
from pathlib import Path

from aistudio import exitcodes

ACCOUNTS = Path(".aistudio") / "accounts.json"
ROTATION_ROOT = Path(".aistudio") / "rotation-backups"


def _password(a) -> str:
    if getattr(a, "password_stdin", False):
        return input()
    return getpass.getpass("password: ")


def _users_add(a) -> int:
    from aistudio.security.accounts import AccountError, add_user
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"user:{a.name}")
    try:
        add_user(ACCOUNTS, a.name, _password(a), a.role)
    except AccountError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    record_action("user.add", a.name, {"role": a.role})
    print(json.dumps({"added": a.name, "role": a.role}, indent=2))
    return exitcodes.OK


def _users_list(a) -> int:
    from aistudio.security.accounts import list_users
    from aistudio.security.gate import gate
    gate("read", "users")
    print(json.dumps(list_users(ACCOUNTS), indent=2))
    return exitcodes.OK


def _users_disable(a) -> int:
    from aistudio.security.accounts import AccountError, set_disabled
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"user:{a.name}")
    try:
        set_disabled(ACCOUNTS, a.name, not a.enable)
    except AccountError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    record_action("user.enable" if a.enable else "user.disable", a.name, {})
    print(json.dumps({"user": a.name, "disabled": not a.enable}, indent=2))
    return exitcodes.OK


def _users_reset(a) -> int:
    from aistudio.security.accounts import AccountError, reset_password
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"user:{a.name}")
    try:
        reset_password(ACCOUNTS, a.name, _password(a))
    except AccountError as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    record_action("user.reset_password", a.name, {})
    print(json.dumps({"reset": a.name, "sessions_revoked": True}, indent=2))
    return exitcodes.OK


def _rotate(a) -> int:
    from aistudio.security.crypto import CryptoError, load_key
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.security.rotation import rotate
    import base64
    gate("configure", "rotate-key")
    try:
        old = load_key()
        new = base64.b64decode(Path(a.new_key_file).read_text(encoding="utf-8").strip(), validate=True)
    except (CryptoError, ValueError, OSError) as exc:
        print(str(exc))
        return exitcodes.USER_ERROR
    if len(new) != 32:
        print("new key must decode to 32 bytes")
        return exitcodes.USER_ERROR
    try:
        res = rotate(a.root, old, new, a.rollback or ROTATION_ROOT / "latest", dry_run=a.dry_run)
    except Exception as exc:  # noqa: BLE001 - report and point at the rollback copies
        print(f"rotation stopped: {exc}. Originals are in the rollback folder if any were moved.")
        return exitcodes.INTERNAL
    if not a.dry_run:
        record_action("key.rotate", a.root, {"files": len(res["files"])})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _backup(a) -> int:
    from aistudio.security.backup import create
    from aistudio.security.audit import record_action
    from aistudio.security.crypto import load_key
    from aistudio.security.gate import gate
    gate("configure", "backup")
    res = create(a.sources, a.out, load_key())
    record_action("backup.create", a.out, {"files": res["files"]})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _backup_verify(a) -> int:
    from aistudio.security.backup import BackupError, verify
    from aistudio.security.crypto import load_key
    from aistudio.security.gate import gate
    gate("read", "backup")
    try:
        print(json.dumps(verify(a.archive, load_key()), indent=2))
    except BackupError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    return exitcodes.OK


def _backup_restore(a) -> int:
    from aistudio.security.backup import BackupError, restore
    from aistudio.security.audit import record_action
    from aistudio.security.crypto import load_key
    from aistudio.security.gate import gate
    gate("configure", "restore")
    try:
        res = restore(a.archive, load_key(), a.dest)
    except BackupError as exc:
        print(str(exc))
        return exitcodes.VALIDATION
    record_action("backup.restore", a.dest, {"restored": res["restored"]})
    print(json.dumps(res, indent=2))
    return exitcodes.OK


def _subject(a) -> int:
    from aistudio.privacy.subject import export_subject
    from aistudio.security.gate import gate
    gate("read", "subject export")
    print(json.dumps(export_subject(a.files, a.subject, a.out), indent=2))
    return exitcodes.OK


def add_security_commands(sub) -> None:
    us = sub.add_parser("users", help="local accounts (optional)").add_subparsers(dest="action", required=True)
    ua = us.add_parser("add"); ua.add_argument("name"); ua.add_argument("--role", default="viewer",
                                                                         choices=["viewer", "trainer", "admin"])
    ua.add_argument("--password-stdin", action="store_true"); ua.set_defaults(fn=_users_add)
    us.add_parser("list").set_defaults(fn=_users_list)
    ud = us.add_parser("disable"); ud.add_argument("name"); ud.add_argument("--enable", action="store_true")
    ud.set_defaults(fn=_users_disable)
    ur = us.add_parser("reset-password"); ur.add_argument("name"); ur.add_argument("--password-stdin", action="store_true")
    ur.set_defaults(fn=_users_reset)

    rk = sub.add_parser("rotate-key", help="re-encrypt every .enc file under a root with a new key")
    rk.add_argument("root"); rk.add_argument("--new-key-file", required=True)
    rk.add_argument("--rollback"); rk.add_argument("--dry-run", action="store_true"); rk.set_defaults(fn=_rotate)

    bk = sub.add_parser("backup", help="encrypted workspace archives").add_subparsers(dest="action", required=True)
    bc = bk.add_parser("create"); bc.add_argument("sources", nargs="+"); bc.add_argument("-o", "--out", required=True)
    bc.set_defaults(fn=_backup)
    bv = bk.add_parser("verify"); bv.add_argument("archive"); bv.set_defaults(fn=_backup_verify)
    br = bk.add_parser("restore"); br.add_argument("archive"); br.add_argument("--dest", required=True)
    br.set_defaults(fn=_backup_restore)

    pv = sub.add_parser("privacy", help="privacy requests").add_subparsers(dest="action", required=True)
    ps = pv.add_parser("export-subject"); ps.add_argument("subject"); ps.add_argument("files", nargs="+")
    ps.add_argument("-o", "--out", required=True); ps.set_defaults(fn=_subject)

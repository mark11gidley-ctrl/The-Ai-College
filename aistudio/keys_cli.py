"""CLI for serving API keys: keys issue|list|revoke. The token is printed once; only its hash is stored.
Issuing and revoking need the `configure` permission (admin by default). Listing needs `read`."""
from __future__ import annotations

import json
from pathlib import Path

KEYS_FILE = Path(".aistudio") / "api_keys.json"


def _issue(a) -> int:
    from aistudio import apikeys
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"key:{a.name}")
    try:
        token = apikeys.issue(KEYS_FILE, a.name, a.scope or ["classify"], days=a.days)
    except apikeys.KeyError_ as exc:
        print(str(exc))
        return 2
    record_action("apikey.issue", a.name, {"scopes": sorted(a.scope or ["classify"]), "days": a.days})
    print("Copy this key now. It will not be shown again:")
    print(token)
    return 0


def _list(a) -> int:
    from aistudio import apikeys
    from aistudio.security.gate import gate
    gate("read", "api keys")
    rows = apikeys.listing(KEYS_FILE) if KEYS_FILE.exists() else []
    print(json.dumps(rows, indent=2))
    return 0


def _revoke(a) -> int:
    from aistudio import apikeys
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"key:{a.name}")
    try:
        n = apikeys.revoke(KEYS_FILE, a.name)
    except apikeys.KeyError_ as exc:
        print(str(exc))
        return 1
    record_action("apikey.revoke", a.name, {"revoked": n})
    print(f"revoked {n} key(s) named {a.name}")
    return 0


def add_key_commands(sub) -> None:
    from aistudio.apikeys import SCOPES
    k = sub.add_parser("keys", help="serving API keys: issue, list, revoke").add_subparsers(
        dest="action", required=True)
    i = k.add_parser("issue", help="issue a key (shown once)")
    i.add_argument("name")
    i.add_argument("--scope", action="append", choices=SCOPES,
                   help="repeatable; default classify")
    i.add_argument("--days", type=int, default=30, help="1 to 365")
    i.set_defaults(fn=_issue)
    k.add_parser("list", help="list keys without their secrets").set_defaults(fn=_list)
    r = k.add_parser("revoke", help="revoke every active key with this name")
    r.add_argument("name")
    r.set_defaults(fn=_revoke)

"""On-site server edition: run The Ai College on a machine inside an organisation's own network.

`aistudio server init` writes .aistudio/server.json and a deploy/ folder (a systemd service, a nightly
encrypted-backup timer, and a Docker Compose file). It also turns on the policy that everyone signs in.
`aistudio server doctor` checks that the server is safe to start. `aistudio server start` refuses to
start while any blocking check fails, then serves the Studio with sign-in and HTTPS.
`aistudio server backup` makes an encrypted backup and keeps the newest few.

Nothing here opens a socket itself: start hands over to webui.serve, which owns the listening code."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import stat
import sys
import time
from pathlib import Path
from typing import Any

FORMAT = "aicollege-server/1"
CONFIG = Path(".aistudio") / "server.json"
DEPLOY = "deploy"
BACKUP_SOURCES = (".aistudio", "data", "runs", "projects")
BACKUP_PREFIX = "aicollege-"
BACKUP_SUFFIX = ".backup"
BACKUP_MAX_AGE_HOURS = 48
_HOST_RE = re.compile(r"^[A-Za-z0-9.:-]{1,253}$")
_SAFE_TEXT = re.compile(r"^[^\x00-\x1f\x7f\"'`$\\]*$")


class ServerError(ValueError):
    pass


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_text(name: str, value: str) -> str:
    """Values go into service files, so refuse newlines, quotes and shell characters outright."""
    if not _SAFE_TEXT.match(value):
        raise ServerError(f"{name} has a character that can't go in a service file: {value!r}")
    return value


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    if cfg.get("format") != FORMAT:
        raise ServerError(f"server.json is not in the {FORMAT} format")
    host = cfg.get("host")
    if not isinstance(host, str) or not _HOST_RE.match(host):
        raise ServerError("host must be a hostname or IP address")
    port = cfg.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ServerError("port must be a whole number from 1 to 65535")
    cert, key = cfg.get("tls_cert"), cfg.get("tls_key")
    if bool(cert) != bool(key):
        raise ServerError("give both a TLS certificate and key, or neither")
    if not cert and not _is_loopback(host):
        raise ServerError(f"{host} is reachable from the network, so a TLS certificate and key are required")
    for name in ("tls_cert", "tls_key", "backup_dir"):
        if cfg.get(name) is not None:
            if not isinstance(cfg[name], str) or not cfg[name]:
                raise ServerError(f"{name} must be a path")
            _check_text(name, cfg[name])
    keep = cfg.get("backup_keep", 7)
    if not isinstance(keep, int) or isinstance(keep, bool) or not 1 <= keep <= 365:
        raise ServerError("backup_keep must be from 1 to 365")
    return cfg


def load(root: str | Path = ".") -> dict[str, Any]:
    path = Path(root) / CONFIG
    if not path.exists():
        raise ServerError("no server set up here yet: aistudio server init --host HOST --tls-cert C --tls-key K")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ServerError(f"server.json is not valid JSON: {exc}") from None
    return validate(cfg)


def _posix(p: str | None) -> str | None:
    return Path(p).as_posix() if p else p


def _resolve(root: Path, p: str | None) -> Path | None:
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else root / q


def _write_new(path: Path, text: str, force: bool) -> None:
    if path.exists() and not force:
        raise ServerError(f"{path} already exists; pass --force to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


SERVICE = """[Unit]
Description=The Ai College (on-site server)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={user}
WorkingDirectory={root}
EnvironmentFile=-/etc/aicollege/env
ExecStart={python} -m aistudio server start
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths={root}
UMask=0077

[Install]
WantedBy=multi-user.target
"""

BACKUP_SERVICE = """[Unit]
Description=The Ai College nightly encrypted backup

[Service]
Type=oneshot
User={user}
WorkingDirectory={root}
EnvironmentFile=/etc/aicollege/env
ExecStart={python} -m aistudio server backup
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths={root}
UMask=0077
"""

BACKUP_TIMER = """[Unit]
Description=Run The Ai College backup every night

[Timer]
OnCalendar=*-*-* 02:30:00
Persistent=true
RandomizedDelaySec=15m

[Install]
WantedBy=timers.target
"""

COMPOSE = """# The Ai College on-site server. The workspace folder is mounted at /work, so keep the TLS
# certificate and key inside the workspace and give their paths relative to it in server.json.
# Put AISTUDIO_KEY=... in deploy/aicollege.env (readable only by you); it encrypts the backups.
services:
  aicollege:
    build: {build}
    image: aicollege:local
    command: ["server", "start"]
    working_dir: /work
    volumes:
      - {workspace}:/work
    ports:
      - "{port}:{port}"
    env_file:
      - path: ./aicollege.env
        required: false
    read_only: true
    tmpfs:
      - /tmp
    security_opt:
      - no-new-privileges:true
    cap_drop:
      - ALL
    restart: unless-stopped
"""

README = """The Ai College on-site server
==============================

Files in this folder:
  aicollege.service          systemd service that runs `aistudio server start`
  aicollege-backup.service   one encrypted backup (`aistudio server backup`)
  aicollege-backup.timer     runs that backup every night at 02:30
  docker-compose.yml         the same server in a container, if you prefer Docker

Before the first start:
  1. Make an admin account:   aistudio users add NAME --role admin
  2. Make a backup key:       aistudio keygen   (keep a copy somewhere safe and offline)
  3. Put AISTUDIO_KEY=... in /etc/aicollege/env (systemd) or deploy/aicollege.env (Docker),
     readable only by the service user.
  4. Check everything:        aistudio server doctor

With systemd (as root):
  cp deploy/aicollege*.service deploy/aicollege-backup.timer /etc/systemd/system/
  systemctl daemon-reload
  systemctl enable --now aicollege.service aicollege-backup.timer

With Docker:
  cd deploy && docker compose up -d

The service user ({user}) must own the workspace folder. Nothing in these files reaches the internet;
model providers stay off unless an admin turns them on.
"""


def init(root: str | Path = ".", *, host: str, port: int = 8443, tls_cert: str | None = None,
         tls_key: str | None = None, backup_dir: str = "backups", backup_keep: int = 7,
         service_user: str = "aicollege", force: bool = False) -> dict[str, Any]:
    from aistudio.team.policy import set_value
    root = Path(root)
    # Service files use forward slashes; on Windows, Path.as_posix turns C:\x\y into C:/x/y.
    tls_cert, tls_key, backup_dir = (_posix(v) for v in (tls_cert, tls_key, backup_dir))
    cfg = validate({"format": FORMAT, "host": host, "port": port, "tls_cert": tls_cert, "tls_key": tls_key,
                    "backup_dir": backup_dir, "backup_keep": backup_keep})
    if not re.match(r"^[a-z_][a-z0-9_-]{0,31}$", service_user):
        raise ServerError("the service user must be a plain Linux user name")
    abs_root = _check_text("workspace path", root.resolve().as_posix())
    python = _check_text("python path", Path(sys.executable).as_posix())
    files = {
        "aicollege.service": SERVICE.format(user=service_user, root=abs_root, python=python),
        "aicollege-backup.service": BACKUP_SERVICE.format(user=service_user, root=abs_root, python=python),
        "aicollege-backup.timer": BACKUP_TIMER,
        "docker-compose.yml": COMPOSE.format(build="..", workspace="..", port=port),
        "README.txt": README.format(user=service_user),
    }
    deploy = root / DEPLOY
    targets = [root / CONFIG] + [deploy / n for n in files]
    for t in targets:  # check every file first, so a refusal leaves nothing half-written
        if t.exists() and not force:
            raise ServerError(f"{t} already exists; pass --force to replace it")
    _write_new(root / CONFIG, json.dumps(cfg, indent=2) + "\n", force)
    for name, text in files.items():
        _write_new(deploy / name, text, force)
    set_value("require_accounts", True, root)
    return {"config": str(root / CONFIG), "deploy": [str(deploy / n) for n in files],
            "policy": {"require_accounts": True}}


def _backups(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.name.startswith(BACKUP_PREFIX) and p.name.endswith(BACKUP_SUFFIX))


def doctor(root: str | Path = ".", *, environ=None, now: float | None = None) -> dict[str, Any]:
    """Each check is {name, ok, blocking, detail}. Start refuses while a blocking check fails."""
    from aistudio.security.accounts import list_users
    from aistudio.security.crypto import KEY_ENV
    from aistudio.team.cli import health
    from aistudio.team.policy import load as load_policy
    root = Path(root)
    env = os.environ if environ is None else environ
    t = time.time() if now is None else now
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "blocking": blocking, "detail": detail})

    try:
        cfg = load(root)
        add("config", True, f"{cfg['host']}:{cfg['port']}")
    except ServerError as exc:
        add("config", False, str(exc))
        cfg = None

    if cfg is not None:
        cert, key = _resolve(root, cfg.get("tls_cert")), _resolve(root, cfg.get("tls_key"))
        if cert is None:
            add("https", _is_loopback(cfg["host"]), "no certificate; only this computer can connect")
        else:
            missing = [str(p) for p in (cert, key) if not p.is_file()]
            add("https", not missing, "certificate and key found" if not missing
                else "missing: " + ", ".join(missing))
            if key.is_file():
                if os.name == "posix":
                    mode = stat.S_IMODE(key.stat().st_mode)
                    add("key-permissions", not mode & 0o077,
                        "only the owner can read the key" if not mode & 0o077
                        else f"the private key can be read by others (mode {mode:o}); run chmod 600 on it")
                else:
                    add("key-permissions", True, "not checked on this system; keep the key in a folder only "
                        "the service account can open", blocking=False)

    acc = root / ".aistudio" / "accounts.json"
    users = list_users(acc) if acc.exists() else []
    admins = [u["name"] for u in users if u["role"] == "admin" and not u["disabled"]]
    add("admin-account", bool(admins), f"{len(admins)} admin account(s)" if admins
        else "no admin sign-in account: aistudio users add NAME --role admin")

    pol = load_policy(root)
    add("sign-in-required", pol["require_accounts"], "the policy requires sign-in" if pol["require_accounts"]
        else "turn it on: aistudio admin policy set require_accounts true")

    h = health(root)
    add("workspace-health", h["ok"], "no problems" if h["ok"] else "; ".join(h["problems"]))

    add("backup-key", bool(env.get(KEY_ENV)), f"{KEY_ENV} is set" if env.get(KEY_ENV)
        else f"{KEY_ENV} is not set, so backups can't run", blocking=False)
    folder = _resolve(root, (cfg or {}).get("backup_dir") or "backups")
    found = _backups(folder)
    if not found:
        add("recent-backup", False, "no backup yet: aistudio server backup", blocking=False)
    else:
        age_h = (t - found[-1].stat().st_mtime) / 3600
        add("recent-backup", age_h <= BACKUP_MAX_AGE_HOURS, f"newest is {age_h:.0f} hours old",
            blocking=False)

    blocking = [c["name"] for c in checks if c["blocking"] and not c["ok"]]
    warnings = [c["name"] for c in checks if not c["blocking"] and not c["ok"]]
    return {"ready": not blocking, "blocking": blocking, "warnings": warnings, "checks": checks}


def backup(root: str | Path = ".", *, key: bytes, now: float | None = None) -> dict[str, Any]:
    from aistudio.security.backup import create
    root = Path(root)
    cfg = load(root)
    folder = _resolve(root, cfg.get("backup_dir") or "backups")
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(time.time() if now is None else now))
    out = folder / f"{BACKUP_PREFIX}{stamp}{BACKUP_SUFFIX}"
    n = 1
    while out.exists():
        n += 1
        out = folder / f"{BACKUP_PREFIX}{stamp}-{n}{BACKUP_SUFFIX}"
    sources = [root / s for s in BACKUP_SOURCES if (root / s).exists()]
    res = create(sources, out, key)
    removed = []
    for old in _backups(folder)[:-cfg.get("backup_keep", 7)]:
        old.unlink()
        removed.append(old.name)
    return {"archive": str(out), "files": res["files"], "removed": removed}

"""Layered settings with a typed schema.

Precedence, highest first: CLI flags, environment variables (AISTUDIO_<SECTION>_<KEY>), the active
settings profile, the project file (aistudio.toml), the user file, built-in defaults.

Every setting has a type, default and constraint. Secrets are never file-safe: a file that contains
a secret-looking key is an error, and `settings set` refuses such keys. Built-in defaults equal the
behaviour the code had before settings existed, so nothing changes when no files are present.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_FILE = "aistudio.toml"
SECRET_HINTS = ("password", "secret", "token", "api_key", "apikey", "private_key")
ENV_PREFIX = "AISTUDIO_"


class SettingsError(ValueError):
    """Message always names the setting, the source, and how to fix it."""


@dataclass(frozen=True)
class Setting:
    key: str                 # dotted: section.name
    kind: type               # bool, int, float, str
    default: Any
    description: str
    choices: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    validator: str | None = None  # name of a special check

    @property
    def file_safe(self) -> bool:
        return not any(h in self.key.lower() for h in SECRET_HINTS)


SCHEMA: dict[str, Setting] = {s.key: s for s in [
    Setting("privacy.telemetry", str, "off", "Telemetry. Fixed at off; no code path sends data.", choices=("off",)),
    Setting("privacy.network_allowed", bool, False, "Allow any network call. Off by default."),
    Setting("privacy.redact_pii_on_import", bool, True, "Redact PII when importing data."),
    Setting("privacy.keep_raw_text", bool, True, "Keep raw text in stored data. False stores features and hashes only where the workflow allows."),
    Setting("privacy.default_classification", str, "original", "Classification for new data sidecars.",
            choices=("public", "original", "sensitive", "scraped")),
    Setting("storage.data_dir", str, "data", "Folder for datasets."),
    Setting("storage.runs_dir", str, "runs", "Folder for training runs."),
    Setting("storage.cache_dir", str, ".aistudio/cache", "Folder for the feature cache. The AISTUDIO_CACHE variable overrides it."),
    Setting("storage.cache_max_gb", float, 10.0, "Warn when the cache is larger than this. Never deletes automatically.", minimum=0.1),
    Setting("storage.checkpoint_top_k", int, 2, "Checkpoints kept per run.", minimum=1, maximum=50),
    Setting("storage.retention_days", int, 0, "Retention for sensitive data. 0 is off. Purges always need confirmation.", minimum=0, maximum=3650),
    Setting("compute.threads", int, 0, "Threads for numpy. 0 is automatic.", minimum=0, maximum=256),
    Setting("compute.max_memory_mb", int, 0, "Training aborts cleanly above this estimate. 0 is off.", minimum=0),
    Setting("compute.feature_cache_mmap", bool, True, "Memory-map cached features on read."),
    Setting("compute.seed_default", int, 0, "Default seed when none is given.", minimum=0),
    Setting("training.default_profile", str, "balanced", "Default general profile.",
            choices=("baseline-fast", "balanced", "thorough", "low-memory")),
    Setting("training.default_schedule", str, "cosine", "Default learning-rate schedule.", choices=("constant", "linear", "cosine")),
    Setting("training.default_patience", int, 3, "Default early-stopping patience (epochs).", minimum=1, maximum=100),
    Setting("training.default_sweep_budget", int, 0, "Default number of sweep trials. 0 is no sweep.", minimum=0, maximum=10000),
    Setting("serving.host", str, "127.0.0.1", "Bind address. Only loopback is allowed.", validator="loopback"),
    Setting("serving.port", int, 8765, "Port.", minimum=1, maximum=65535),
    Setting("serving.rate_limit_per_minute", int, 60, "Global request limit per minute.", minimum=1),
    Setting("serving.max_request_bytes", int, 65536, "Largest accepted request body.", minimum=1024, maximum=16 * 1024 * 1024),
    Setting("ui.output_format", str, "text", "Output format for tools.", choices=("text", "json")),
    Setting("ui.color", str, "auto", "Colour output.", choices=("auto", "always", "never")),
    Setting("ui.confirm_destructive", bool, True, "Ask before destructive actions. Cannot be turned off outside the admin role."),
]}


def user_config_path(environ: dict | None = None) -> Path:
    env = os.environ if environ is None else environ
    if sys.platform.startswith("win"):
        base = env.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "aistudio" / "config.toml"
    base = env.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "aistudio" / "config.toml"


def _coerce(setting: Setting, raw: Any, where: str) -> Any:
    try:
        if setting.kind is bool:
            if isinstance(raw, bool):
                value = raw
            elif str(raw).lower() in ("true", "1", "yes", "on"):
                value = True
            elif str(raw).lower() in ("false", "0", "no", "off"):
                value = False
            else:
                raise ValueError
        elif setting.kind is int:
            value = int(raw) if not isinstance(raw, bool) else int(raw)
        elif setting.kind is float:
            value = float(raw)
        else:
            value = str(raw)
    except (TypeError, ValueError):
        raise SettingsError(f"{setting.key} from {where}: {raw!r} is not a {setting.kind.__name__}. "
                            f"Set it to a {setting.kind.__name__}.")
    if setting.choices and value not in setting.choices:
        raise SettingsError(f"{setting.key} from {where}: {value!r} is not one of {list(setting.choices)}. "
                            f"Use one of those values.")
    if setting.minimum is not None and value < setting.minimum:
        raise SettingsError(f"{setting.key} from {where}: {value} is below the minimum {setting.minimum}.")
    if setting.maximum is not None and value > setting.maximum:
        raise SettingsError(f"{setting.key} from {where}: {value} is above the maximum {setting.maximum}.")
    if setting.validator == "loopback":
        try:
            ok = value in ("localhost",) or ipaddress.ip_address(value).is_loopback
        except ValueError:
            ok = False
        if not ok:
            raise SettingsError(f"{setting.key} from {where}: {value!r} is not a loopback address. "
                                f"Use 127.0.0.1; other hosts need approval.")
    return value


def _flatten(section_tree: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in section_tree.items():
        dotted = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, dotted + "."))
        else:
            out[dotted] = v
    return out


def _read_toml(path: Path) -> dict:
    import tomllib
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"{path}: {exc}. Fix the syntax at the line named in the message.")


def _check_file_keys(flat: dict[str, Any], where: str) -> None:
    for key in flat:
        if not all(s.isidentifier() for s in key.split(".")):
            raise SettingsError(f"{where}: key {key!r} is not valid. Use section.name.")
        if any(h in key.lower() for h in SECRET_HINTS):
            raise SettingsError(f"{where}: {key!r} looks like a secret. Secrets are never stored in files; "
                                f"set them as environment variables instead (for example AISTUDIO_KEY).")
        if key not in SCHEMA and key.split(".")[0] != "profile":
            raise SettingsError(f"{where}: unknown setting {key!r}. Run `settings show` to list valid keys.")


def _env_values(environ: dict) -> dict[str, str]:
    out = {}
    for name, val in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        rest = name[len(ENV_PREFIX):]
        for key in SCHEMA:
            if key.replace(".", "_").upper() == rest:
                out[key] = val
    return out


def resolve(project_root: str | Path = ".", *, cli: dict[str, Any] | None = None,
            environ: dict | None = None, user_file: str | Path | None = None,
            profile: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """Return (values, sources). sources maps each key to where its value came from."""
    env = dict(os.environ if environ is None else environ)
    root = Path(project_root)
    values: dict[str, Any] = {k: s.default for k, s in SCHEMA.items()}
    sources = {k: "default" for k in SCHEMA}

    user_path = Path(user_file) if user_file else user_config_path(env)
    layers: list[tuple[str, dict[str, Any]]] = []
    if user_path.exists():
        flat = _flatten({k: v for k, v in _read_toml(user_path).items() if k != "profile"})
        _check_file_keys(flat, str(user_path))
        layers.append((f"user file {user_path}", flat))

    project_path = root / PROJECT_FILE
    active = None
    if project_path.exists():
        tree = _read_toml(project_path)
        active = (tree.get("active") or {}).get("profile")
        flat = _flatten({k: v for k, v in tree.items() if k not in ("profile", "active")})
        _check_file_keys(flat, str(project_path))
        layers.append((f"project file {project_path}", flat))
        profiles = tree.get("profile", {})
        if profile is None:
            profile = active
        if profile:
            if profile not in profiles:
                raise SettingsError(f"settings profile {profile!r} is not defined in {project_path}. "
                                    f"Add a [profile.{profile}] table or choose another profile.")
            pflat = _flatten(profiles[profile])
            _check_file_keys(pflat, f"{project_path} [profile.{profile}]")
            layers.append((f"settings profile {profile} in {project_path}", pflat))

    # Lowest first, so later layers overwrite earlier ones.
    for where, flat in layers:
        for key, raw in flat.items():
            values[key] = _coerce(SCHEMA[key], raw, where)
            sources[key] = where
    for key, raw in _env_values(env).items():
        values[key] = _coerce(SCHEMA[key], raw, f"environment {key.replace('.', '_').upper()}")
        sources[key] = "environment"
    for key, raw in (cli or {}).items():
        if key not in SCHEMA:
            raise SettingsError(f"unknown CLI setting {key!r}.")
        values[key] = _coerce(SCHEMA[key], raw, "command line")
        sources[key] = "command line"
    return values, sources


def validate_all(project_root: str | Path = ".", environ: dict | None = None,
                 user_file: str | Path | None = None) -> list[str]:
    """Every problem, one message each. Each file and each settings profile is checked on its own,
    so one bad value does not hide the others."""
    env = dict(os.environ if environ is None else environ)
    problems: list[str] = []
    user_path = Path(user_file) if user_file else user_config_path(env)
    sources: list[tuple[str, dict]] = []
    if user_path.exists():
        sources.append((str(user_path), {k: v for k, v in _read_toml(user_path).items() if k != "profile"}))
    project_path = Path(project_root) / PROJECT_FILE
    if project_path.exists():
        tree = _read_toml(project_path)
        sources.append((str(project_path), {k: v for k, v in tree.items() if k not in ("profile", "active")}))
        for pname, ptree in tree.get("profile", {}).items():
            sources.append((f"{project_path} [profile.{pname}]", ptree))
    for where, tree in sources:
        flat = _flatten(tree)
        try:
            _check_file_keys(flat, where)
        except SettingsError as exc:
            problems.append(str(exc))
            continue
        for key, raw in flat.items():
            try:
                _coerce(SCHEMA[key], raw, where)
            except SettingsError as exc:
                problems.append(str(exc))
    return problems


# ---------- writing ----------------------------------------------------------
def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))


def _write_tree(path: Path, flat: dict[str, Any]) -> None:
    tree: dict[str, dict[str, Any]] = {}
    for key, v in flat.items():
        section, name = key.split(".", 1)
        tree.setdefault(section, {})[name] = v
    lines = []
    for section in sorted(tree):
        lines.append(f"[{section}]")
        for name in sorted(tree[section]):
            lines.append(f"{name} = {_toml_value(tree[section][name])}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def set_value(key: str, raw: Any, *, project_root: str | Path = ".", user: bool = False,
              user_file: str | Path | None = None) -> Path:
    if key not in SCHEMA:
        raise SettingsError(f"unknown setting {key!r}. Run `settings show` to list valid keys.")
    if not SCHEMA[key].file_safe:
        raise SettingsError(f"{key} is a secret and cannot be stored in a file. Use an environment variable.")
    value = _coerce(SCHEMA[key], raw, "settings set")
    path = Path(user_file) if (user and user_file) else (user_config_path() if user else Path(project_root) / PROJECT_FILE)
    flat = {}
    if path.exists():
        flat = _flatten({k: v for k, v in _read_toml(path).items() if k not in ("profile", "active")})
    flat[key] = value
    _write_tree(path, flat)
    return path


def reset_value(key: str, *, project_root: str | Path = ".", user: bool = False,
                user_file: str | Path | None = None) -> Path:
    path = Path(user_file) if (user and user_file) else (user_config_path() if user else Path(project_root) / PROJECT_FILE)
    if not path.exists():
        return path
    flat = _flatten({k: v for k, v in _read_toml(path).items() if k not in ("profile", "active")})
    flat.pop(key, None)
    _write_tree(path, flat)
    return path


def set_active_profile(name: str, project_root: str | Path = ".") -> Path:
    path = Path(project_root) / PROJECT_FILE
    tree = _read_toml(path) if path.exists() else {}
    if name not in tree.get("profile", {}):
        raise SettingsError(f"settings profile {name!r} is not defined in {path}. Add [profile.{name}] first.")
    tree["active"] = {"profile": name}
    lines = []
    flat = _flatten({k: v for k, v in tree.items() if k not in ("profile", "active")})
    body = _write_tree_text(flat)
    lines.append(body)
    lines.append("[active]")
    lines.append(f"profile = {_toml_value(name)}")
    for pname in sorted(tree.get("profile", {})):
        lines.append(f"[profile.{pname}]")
        for k, v in sorted(_flatten(tree["profile"][pname]).items()):
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_tree_text(flat: dict[str, Any]) -> str:
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"aistudio-settings-{os.getpid()}.toml"
    _write_tree(tmp, flat)
    text = tmp.read_text(encoding="utf-8")
    tmp.unlink(missing_ok=True)
    return text


def _audit(action: str, target: str, details: dict) -> None:
    try:
        from aistudio.security.audit import AuditLog
        from aistudio.cli import DEFAULT_AUDIT
        AuditLog(DEFAULT_AUDIT).append(os.environ.get("USER", "owner"), action, target, details)
    except Exception:  # auditing must not hide the real error; the write itself already happened
        pass


# ---------- commands ---------------------------------------------------------
def add_commands(sub) -> None:
    st = sub.add_parser("settings", help="layered settings: show, get, set, reset, validate, use")
    act = st.add_subparsers(dest="action", required=True)
    show = act.add_parser("show"); show.add_argument("--sources", action="store_true")
    show.add_argument("--json", action="store_true"); show.add_argument("--profile"); show.set_defaults(fn=_cmd_show)
    get = act.add_parser("get"); get.add_argument("key"); get.set_defaults(fn=_cmd_get)
    s = act.add_parser("set"); s.add_argument("key"); s.add_argument("value")
    s.add_argument("--user", action="store_true"); s.set_defaults(fn=_cmd_set)
    r = act.add_parser("reset"); r.add_argument("key"); r.add_argument("--user", action="store_true")
    r.set_defaults(fn=_cmd_reset)
    act.add_parser("validate").set_defaults(fn=_cmd_validate)
    use = act.add_parser("use"); use.add_argument("name"); use.set_defaults(fn=_cmd_use)


def _cmd_show(args) -> int:
    values, sources = resolve(".", profile=args.profile)
    if args.json:
        print(json.dumps({"values": values, "sources": sources} if args.sources else values, indent=2))
        return 0
    for k in sorted(values):
        tail = f"   [{sources[k]}]" if args.sources else ""
        print(f"{k} = {values[k]!r}{tail}")
    return 0


def _cmd_get(args) -> int:
    if args.key not in SCHEMA:
        print(f"unknown setting {args.key!r}", file=sys.stderr)
        return 1
    values, _ = resolve(".")
    print(values[args.key])
    return 0


def _cmd_set(args) -> int:
    from aistudio.security.gate import gate
    gate("configure", args.key)
    try:
        path = set_value(args.key, args.value, user=args.user)
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _audit("settings.set", args.key, {"file": str(path), "scope": "user" if args.user else "project"})
    print(f"set {args.key} in {path}")
    return 0


def _cmd_reset(args) -> int:
    from aistudio.security.gate import gate
    gate("configure", args.key)
    path = reset_value(args.key, user=args.user)
    _audit("settings.reset", args.key, {"file": str(path)})
    print(f"reset {args.key} in {path}")
    return 0


def _cmd_validate(args) -> int:
    problems = validate_all(".")
    if not problems:
        print("settings ok")
        return 0
    for p in problems:
        print(p, file=sys.stderr)
    return 2


def _cmd_use(args) -> int:
    from aistudio.security.gate import gate
    gate("configure", args.name)
    try:
        path = set_active_profile(args.name)
    except SettingsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _audit("settings.use", args.name, {"file": str(path)})
    print(f"active settings profile is now {args.name}")
    return 0

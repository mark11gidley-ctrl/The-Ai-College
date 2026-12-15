"""Admin controls for a workspace, kept in .aistudio/policy.json and changed only by an admin.

    publish_roles         roles that may publish to the library (default: trainer and admin)
    monthly_spend_cap     the most the spend ledger may allow in a month, in dollars (default: none)
    monthly_token_cap     the most hosted-model tokens any one budget may allow a month (default: none)
    allow_hosted_models   whether hosted models (paid APIs) may be used at all (default: true)
    max_retention_days    the longest sensitive data may be kept (default: none)
    require_accounts      the Studio must run with sign-in accounts (default: false)

A missing file means no extra limits, so a solo installation behaves as before. Limits only tighten:
a command can ask for less than the policy allows, never more.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aistudio.security.rbac import PERMISSIONS, PermissionDenied

POLICY = Path(".aistudio") / "policy.json"
DEFAULTS: dict[str, Any] = {
    "publish_roles": ["trainer", "admin"],
    "monthly_spend_cap": None,
    "monthly_token_cap": None,
    "allow_hosted_models": True,
    "max_retention_days": None,
    "require_accounts": False,
}


class PolicyValueError(ValueError):
    pass


def _validate(key: str, value: Any) -> Any:
    if key not in DEFAULTS:
        raise PolicyValueError(f"unknown policy {key!r}; choose from {sorted(DEFAULTS)}")
    if key == "publish_roles":
        if not isinstance(value, list) or not all(isinstance(r, str) and r in PERMISSIONS and r != "none" for r in value):
            raise PolicyValueError("publish_roles must be a list of roles: viewer, trainer, admin")
        return sorted(set(value))
    if key in ("allow_hosted_models", "require_accounts"):
        if not isinstance(value, bool):
            raise PolicyValueError(f"{key} must be true or false")
        return value
    if value is None:
        return None
    if key == "monthly_spend_cap":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise PolicyValueError("monthly_spend_cap must be a number of dollars, 0 or more, or null")
        return float(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PolicyValueError(f"{key} must be a whole number, 0 or more, or null")
    return value


def load(root: str | Path = ".") -> dict[str, Any]:
    path = Path(root) / POLICY
    out = dict(DEFAULTS)
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise PolicyValueError(f"{path} must hold a JSON object")
        for k, v in raw.items():
            out[k] = _validate(k, v)
    return out


def set_value(key: str, value: Any, root: str | Path = ".") -> dict[str, Any]:
    path = Path(root) / POLICY
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[key] = _validate(key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return load(root)


# ---- the checks other commands call -----------------------------------------------------------------

def check_publish(role: str, root: str | Path = ".") -> None:
    allowed = load(root)["publish_roles"]
    if role != "admin" and role not in allowed:
        raise PermissionDenied(f"this workspace lets only {', '.join(allowed)} publish to the library")


def spend_cap(requested: float, root: str | Path = ".") -> float:
    cap = load(root)["monthly_spend_cap"]
    return requested if cap is None else min(requested, cap)


def check_hosted(monthly_tokens: int, root: str | Path = ".") -> int:
    """Returns the token budget to use. Refuses when hosted models are switched off."""
    pol = load(root)
    if not pol["allow_hosted_models"]:
        raise PermissionDenied("an admin has switched off hosted models for this workspace")
    cap = pol["monthly_token_cap"]
    return monthly_tokens if cap is None else min(monthly_tokens, cap)


def retention_problems(files: list[Path], root: str | Path = ".") -> list[dict]:
    """Sensitive datasets kept, or set to be kept, longer than the policy allows."""
    from aistudio.security.classify import read_meta
    limit = load(root)["max_retention_days"]
    out = []
    for f in files:
        meta = read_meta(f)
        if not meta or meta.get("classification") != "sensitive" or limit is None:
            continue
        days = meta.get("retention_days")
        if days is None or days > limit:
            out.append({"file": str(f), "retention_days": days, "policy_days": limit})
    return out

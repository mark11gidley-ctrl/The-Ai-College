"""Shared exit codes for every command.

0 success, 1 user error, 2 validation failure, 3 blocked by a safety check, 4 internal error.
"""
from __future__ import annotations

OK = 0
USER_ERROR = 1
VALIDATION = 2
BLOCKED = 3
INTERNAL = 4

NAMES = {OK: "success", USER_ERROR: "user error", VALIDATION: "validation failure",
         BLOCKED: "blocked by a safety check", INTERNAL: "internal error"}


def code_for(exc: BaseException) -> int:
    """Map an exception to the shared table. Imported lazily to avoid import cycles."""
    from aistudio.security.rbac import PermissionDenied
    name = type(exc).__name__
    if isinstance(exc, PermissionDenied) or name in {"FlowRefused", "LeakageFound", "PermissionError"}:
        return BLOCKED
    if name in {"DataValidationError", "PresetError", "SettingsError", "BundleError", "ValueError",
                "ServerError", "GGUFError", "RouterError",
                "ScorecardError"}:
        return VALIDATION
    if isinstance(exc, (FileNotFoundError, KeyError)) or name == "TorchMissing":
        return USER_ERROR
    return INTERNAL

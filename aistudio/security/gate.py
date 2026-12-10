"""One call for CLI commands that change state: check the role, audit a denial, return the role."""
from __future__ import annotations

import os
from pathlib import Path

from aistudio.security.audit import AuditLog
from aistudio.security.rbac import require

ROLES = Path(".aistudio") / "roles.json"
AUDIT = Path(".aistudio") / "audit.log"


def gate(permission: str, target: str = "") -> str:
    """Raises PermissionDenied (and audits the denial) unless the current user holds `permission`."""
    return require(permission, user=os.environ.get("AISTUDIO_USER", "owner"), roles_file=ROLES,
                   audit=AuditLog(AUDIT), target=target)

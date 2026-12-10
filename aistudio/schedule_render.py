"""Render scheduled-run entries as text (crontab or Windows schtasks). Nothing is installed here;
the person copies the output or runs the install command themselves."""
from __future__ import annotations

import shlex


def render(kind: str, *, name: str, schedule: str, command: list[str], workdir: str) -> str:
    cmd = " ".join(shlex.quote(c) for c in command)
    if kind == "cron":
        if len(schedule.split()) != 5:
            raise ValueError("cron schedule must have five fields, e.g. '0 3 * * *'")
        return f"# {name}\n{schedule} cd {shlex.quote(workdir)} && {cmd}\n"
    if kind == "schtasks":
        win = " ".join(command).replace('"', '\\"')
        return (f'schtasks /Create /TN "{name}" /SC DAILY /ST 03:00 /F '
                f'/TR "cmd /c cd /d \\"{workdir}\\" && {win}"\n')
    raise ValueError("kind must be cron or schtasks")

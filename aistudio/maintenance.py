"""Maintenance: cache status and prune (confirmation required), migrate (dry run by default),
run show, tail and compare, and shell completion generated from the argparse tree."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from aistudio.tracking import config_diff


def cache_status(cache_dir: str | Path) -> dict[str, Any]:
    root = Path(cache_dir)
    if not root.exists():
        return {"cache_dir": str(root), "entries": 0, "bytes": 0, "unreadable": []}
    entries = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    size = sum(f.stat().st_size for d in entries for f in d.rglob("*") if f.is_file())
    return {"cache_dir": str(root), "entries": len(entries), "bytes": size,
            "mb": round(size / 1e6, 2), "legacy_npz": len(list(root.glob("*.npz")))}


def cache_prune(cache_dir: str | Path, *, dry_run: bool = True, confirm: bool = False,
                legacy_only: bool = False) -> dict[str, Any]:
    """Removes feature-cache entries. Dry run by default. Real removal needs confirm=True."""
    root = Path(cache_dir)
    targets: list[Path] = []
    if root.exists():
        targets += [p for p in root.glob("*.npz")]          # older layout; no longer read
        if not legacy_only:
            targets += [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    report = {"would_remove": [str(t) for t in targets], "count": len(targets), "dry_run": dry_run}
    if dry_run:
        return report
    if not confirm:
        raise PermissionError("cache prune deletes files; pass confirm=True (CLI: --yes) after reviewing the dry run")
    for t in targets:
        shutil.rmtree(t) if t.is_dir() else t.unlink()
    report["removed"] = len(targets)
    return report


def migrate(project_root: str | Path, *, dry_run: bool = True) -> dict[str, Any]:
    """Detect older layouts and list the steps. Applies only when dry_run is False (and the caller
    has confirmed). Current steps: legacy .npz feature cache, and plain weights in a project that
    now has encryption enabled."""
    root = Path(project_root)
    steps = []
    cache = root / ".aistudio" / "cache"
    legacy = list(cache.glob("*.npz")) if cache.exists() else []
    if legacy:
        steps.append({"step": "remove legacy .npz feature cache", "count": len(legacy),
                      "reason": "the cache now uses memory-mapped .npy folders; old entries are never read"})
    runs = root / "runs"
    plain_runs = []
    if runs.exists() and os.environ.get("AISTUDIO_KEY"):
        plain_runs = [d.name for d in runs.iterdir() if (d / "model_state.npz").exists()]
    if plain_runs:
        steps.append({"step": "encrypt plain model weights", "runs": plain_runs,
                      "reason": "AISTUDIO_KEY is set; new saves are encrypted, old plain copies remain readable"})
    if not dry_run:
        raise PermissionError("migrate changes files; re-run with --apply after reviewing the dry run")
    return {"dry_run": True, "steps": steps}


def run_show(run_dir: str | Path) -> dict[str, Any]:
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    res = json.loads((run / "result.json").read_text(encoding="utf-8"))
    return {"run": run.name, "status": res["status"], "steps": res["steps"], "best_val_loss": res["best_val_loss"],
            "labels": res["labels"], "data_hash": res["data_hash"], "config_hash": res["config_hash"],
            "config": cfg["config"]}


def run_tail(run_dir: str | Path, n: int = 10) -> list[dict]:
    hist = json.loads((Path(run_dir) / "history.json").read_text(encoding="utf-8")) \
        if (Path(run_dir) / "history.json").exists() else []
    return hist[-n:]


def run_compare(a: str | Path, b: str | Path) -> dict[str, Any]:
    ra, rb = run_show(a), run_show(b)
    return {"a": ra["run"], "b": rb["run"], "config_diff": config_diff(ra["config"], rb["config"]),
            "best_val_loss": {"a": ra["best_val_loss"], "b": rb["best_val_loss"]},
            "same_data": ra["data_hash"] == rb["data_hash"]}


def completion_script(shell: str, parser) -> str:
    """A completion script listing top-level and second-level subcommands and their options."""
    import argparse
    top = []
    nested: dict[str, list[str]] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sp in action.choices.items():
                top.append(name)
                subs = [a for a in sp._actions if isinstance(a, argparse._SubParsersAction)]
                if subs:
                    nested[name] = list(subs[0].choices)
    words = " ".join(sorted(top))
    if shell == "bash":
        cases = "\n".join(f'    {k}) COMPREPLY=( $(compgen -W "{" ".join(v)}" -- "$cur") ) ;;' for k, v in nested.items())
        return (f'_aistudio() {{\n  local cur="${{COMP_WORDS[COMP_CWORD]}}"\n  if [ $COMP_CWORD -eq 1 ]; then\n'
                f'    COMPREPLY=( $(compgen -W "{words}" -- "$cur") ); return\n  fi\n'
                f'  case "${{COMP_WORDS[1]}}" in\n{cases}\n  esac\n}}\ncomplete -F _aistudio python3 aistudio\n')
    if shell == "zsh":
        cases = "\n".join(f"    {k}) _values 'action' {' '.join(v)} ;;" for k, v in nested.items())
        return (f"#compdef aistudio\n_aistudio() {{\n  if (( CURRENT == 2 )); then\n    _values 'command' {words}\n"
                f"  else\n    case $words[2] in\n{cases}\n    esac\n  fi\n}}\ncompdef _aistudio aistudio\n")
    if shell == "powershell":
        names = ", ".join(f"'{t}'" for t in sorted(top))
        return ("Register-ArgumentCompleter -Native -CommandName aistudio -ScriptBlock {\n"
                "  param($wordToComplete, $commandAst)\n"
                f"  @({names}) | Where-Object {{ $_ -like \"$wordToComplete*\" }} | ForEach-Object {{\n"
                "    [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }\n}\n")
    raise ValueError("shell must be bash, zsh or powershell")

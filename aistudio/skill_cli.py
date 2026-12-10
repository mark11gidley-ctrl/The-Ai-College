"""CLI: skill list|new|validate|pack|install and create (guided flow). All take --json and never run pack code."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from aistudio import exitcodes as E


def _bind(p, fn):
    p.set_defaults(fn=lambda a, f=fn: _wrap(f, a))


def add_skill_commands(sub) -> None:
    sk = sub.add_parser("skill", help="skill packs: list, new, validate, pack, install").add_subparsers(dest="action", required=True)
    ls = sk.add_parser("list"); ls.add_argument("--dir", default="skills"); ls.add_argument("--json", action="store_true")
    _bind(ls, _list)
    nw = sk.add_parser("new"); nw.add_argument("name"); nw.add_argument("--labels", required=True)
    nw.add_argument("--out", default="skill-drafts"); nw.add_argument("--json", action="store_true"); _bind(nw, _new)
    va = sk.add_parser("validate"); va.add_argument("path"); va.add_argument("--json", action="store_true")
    _bind(va, _validate)
    pk = sk.add_parser("pack"); pk.add_argument("folder"); pk.add_argument("--out", required=True)
    pk.add_argument("--json", action="store_true"); _bind(pk, _pack)
    ins = sk.add_parser("install"); ins.add_argument("source", help="a .json pack file or builtin:NAME")
    ins.add_argument("--dir", default="skills"); ins.add_argument("--json", action="store_true"); _bind(ins, _install)

    cr = sub.add_parser("create", help="guided creation: data check, plan, train (no promotion)")
    cr.add_argument("--profile", default="balanced"); cr.add_argument("--data", required=True)
    cr.add_argument("--run-dir", required=True); cr.add_argument("--dry-run", action="store_true")
    cr.add_argument("--json", action="store_true"); cr.set_defaults(fn=_create)


def _emit(obj, as_json):
    print(json.dumps(obj, indent=2, default=str) if as_json else json.dumps(obj, indent=2, default=str))


def _wrap(fn, a) -> int:
    from aistudio.skills import PackError
    try:
        _emit(fn(a), a.json)
        return E.OK
    except FileExistsError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return E.BLOCKED
    except PackError as exc:
        print(f"skill: {exc}", file=sys.stderr)
        return E.VALIDATION
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return E.USER_ERROR


def _list(a):
    from aistudio.skills import list_skills
    return list_skills(a.dir)


def _new(a):
    from aistudio.skills import new_pack_folder
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", a.name)
    labels = [l.strip() for l in a.labels.split(",") if l.strip()]
    folder = new_pack_folder(a.name, labels, a.out)
    record_action("skill.new", str(folder), {"labels": labels})
    return {"folder": str(folder)}


def _validate(a):
    from aistudio.skills import PackError, build_pack, load_pack, validate_pack, _sha, _META_KEYS
    p = Path(a.path)
    if p.is_dir():
        meta = json.loads((p / "pack.json").read_text(encoding="utf-8"))
        texts = {n: (p / n).read_text(encoding="utf-8") for n in ("README.md", "data.jsonl", "template.csv") if (p / n).exists()}
        stored = meta.get("files", {})
        for n, t in texts.items():
            if n in stored and stored[n] != _sha(t):
                raise PackError(f"{n} changed since the skill was installed")
        pack = build_pack({k: meta[k] for k in _META_KEYS}, texts)
        problems = validate_pack(pack)
    else:
        problems = validate_pack(load_pack(p))
    if problems:
        raise PackError("; ".join(problems))
    return {"valid": True, "path": str(p)}


def _pack(a):
    from aistudio.skills import pack_folder
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", a.out)
    out = pack_folder(a.folder, a.out)
    record_action("skill.pack", str(out), {"from": str(a.folder)})
    return {"pack": str(out)}


def _install(a):
    from aistudio.skills import install_pack
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", a.source)
    dest = install_pack(a.source, a.dir)
    record_action("skill.install", str(dest), {"source": a.source})
    return {"installed_to": str(dest)}


def _create(a):
    from aistudio.creation import create
    result = create(a.profile, a.data, a.run_dir, dry_run=a.dry_run)
    if result.get("stopped_at") not in (None,) and not a.dry_run:
        _emit(result, a.json)
        return E.VALIDATION
    _emit(result, a.json)
    return E.OK

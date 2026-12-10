"""CLI: predict (text, batch, stream, threshold), playground (compare, prompts, export), versions
(history, tag, restore). Mutating versions commands check the role and write to the audit log."""
from __future__ import annotations

import json
import sys

from aistudio import inference as I


def add_inference_commands(sub) -> None:
    pr = sub.add_parser("predict", help="predict: text, batch, stream, threshold").add_subparsers(dest="action", required=True)
    t = pr.add_parser("text"); t.add_argument("--run", required=True); t.add_argument("--text", required=True)
    t.add_argument("--threshold", type=float); t.set_defaults(fn=_text)
    b = pr.add_parser("batch"); b.add_argument("--run", required=True); b.add_argument("--in", dest="inp", required=True)
    b.add_argument("--out", required=True); b.add_argument("--threshold", type=float); b.set_defaults(fn=_batch)
    s = pr.add_parser("stream"); s.add_argument("--run", required=True); s.add_argument("--threshold", type=float)
    s.set_defaults(fn=_stream)
    th = pr.add_parser("threshold"); th.add_argument("--run", required=True); th.add_argument("value", type=float)
    th.set_defaults(fn=_threshold)

    pg = sub.add_parser("playground", help="compare two runs side by side; saved prompts").add_subparsers(dest="action", required=True)
    c = pg.add_parser("compare"); c.add_argument("run_a"); c.add_argument("run_b"); c.add_argument("--text", required=True)
    c.set_defaults(fn=_compare)
    pa = pg.add_parser("prompts-add"); pa.add_argument("specialist"); pa.add_argument("--text", required=True)
    pa.set_defaults(fn=_prompt_add)
    pl = pg.add_parser("prompts-list"); pl.add_argument("specialist"); pl.set_defaults(fn=_prompt_list)
    ex = pg.add_parser("export"); ex.add_argument("run_a"); ex.add_argument("run_b")
    ex.add_argument("--text", action="append", required=True); ex.add_argument("--format", choices=("markdown", "json"),
                                                                             default="markdown")
    ex.set_defaults(fn=_export)

    vs = sub.add_parser("versions", help="version history, tags, restore").add_subparsers(dest="action", required=True)
    h = vs.add_parser("history"); h.add_argument("name"); h.set_defaults(fn=_history)
    tg = vs.add_parser("tag"); tg.add_argument("name"); tg.add_argument("version", type=int)
    tg.add_argument("tag", choices=("production", "staging", "experimental")); tg.set_defaults(fn=_tag)
    rs = vs.add_parser("restore"); rs.add_argument("name"); rs.add_argument("version", type=int)
    rs.add_argument("--reason", default=""); rs.set_defaults(fn=_restore)


def _text(a) -> int:
    print(json.dumps(I.predict_texts(a.run, [a.text], a.threshold)[0], indent=2))
    return 0


def _batch(a) -> int:
    print(json.dumps(I.batch_predict(a.run, a.inp, a.out, threshold=a.threshold, progress=sys.stderr), indent=2))
    return 0


def _stream(a) -> int:
    I.stream_predict(a.run, sys.stdin, sys.stdout, a.threshold)
    return 0


def _threshold(a) -> int:
    try:
        I.set_threshold(a.run, a.value)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"abstain threshold for {a.run} is {a.value}")
    return 0


def _compare(a) -> int:
    print(json.dumps(I.playground(a.run_a, a.run_b, a.text), indent=2))
    return 0


def _prompt_add(a) -> int:
    print(f"saved prompt {I.add_prompt(a.specialist, a.text)} for {a.specialist}")
    return 0


def _prompt_list(a) -> int:
    for i, t in enumerate(I.list_prompts(a.specialist), 1):
        print(f"{i}. {t}")
    return 0


def _export(a) -> int:
    print(I.export_session((a.run_a, a.run_b), a.text, a.format), end="")
    return 0


def _registry():
    from aistudio.cli_ops import REG_ROOT, _audit
    from aistudio.registry import Registry
    return Registry(REG_ROOT, audit=_audit())


def _history(a) -> int:
    reg = _registry()
    for v in reg.models().get(a.name, {}).get("versions", []):
        extra = f" restored_from=v{v['restored_from']}" if v.get("restored_from") else ""
        print(f"v{v['version']} stage={v['stage']} tags={v.get('tags', [])} checksum={v['checksum'][:12]}{extra}")
    return 0


def _actor() -> str:
    from aistudio.security.rbac import current_user
    return current_user()


def _tag(a) -> int:
    from aistudio.cli_ops import ROLES
    from aistudio.security.rbac import require
    from aistudio.registry import RegistryError
    from aistudio.cli_ops import _audit
    require("promote", user=_actor(), roles_file=ROLES, audit=_audit(), target=f"{a.name}@v{a.version}")
    try:
        _registry().tag(a.name, a.version, a.tag, actor=_actor())
    except RegistryError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"tagged {a.name} v{a.version} as {a.tag}")
    return 0


def _restore(a) -> int:
    from aistudio.cli_ops import ROLES, _audit
    from aistudio.registry import RegistryError
    from aistudio.security.rbac import require
    require("register", user=_actor(), roles_file=ROLES, audit=_audit(), target=f"{a.name}@v{a.version}")
    try:
        new = _registry().restore(a.name, a.version, actor=_actor(), reason=a.reason)
    except RegistryError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"restored v{a.version} as new v{new}; history is kept")
    return 0

"""`aistudio router`: set up a team of specialists, ask it questions, and score it.

  aistudio router show
  aistudio router add NAME --run runs/my-run [--min-confidence 0.6] [--about TEXT]
  aistudio router add NAME --ollama helpdesk:latest [--about TEXT]
  aistudio router remove NAME
  aistudio router gate --run runs/gate [--min-confidence 0.5] | --none
  aistudio router train-gate --examples banking=bank.jsonl --examples travel=trips.jsonl --run-dir runs/gate
  aistudio router fallback --ollama qwen2.5:14b [--votes 1] | --none
  aistudio router ask "where is my card?" [--no-fallback]
  aistudio router eval test.jsonl [--sweep] [--no-fallback] [--limit N] [-o report.json]

Changing the team needs the register role, training a gate needs train, asking needs classify and scoring
needs eval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from aistudio import exitcodes


def _run(fn):
    def run(a) -> int:
        from aistudio.chat.ollama import OllamaError
        from aistudio.router.core import RouterError
        try:
            out = fn(a)
        except (RouterError, OllamaError) as exc:
            print(str(exc), file=sys.stderr)
            return exitcodes.VALIDATION
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return exitcodes.OK
    return run


@_run
def _show(a):
    from aistudio.router import core
    cfg = core.load()
    return {**cfg, "file": str(core.config_path()), "notes": core.notes(".", cfg)}


@_run
def _add(a):
    from aistudio.router import core
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", f"router:{a.name}")
    out = core.add_specialist(".", a.name, run=a.run, ollama=a.ollama, min_confidence=a.min_confidence,
                              about=a.about or "")
    record_action("router.add", a.name, out["added"])
    return out


@_run
def _remove(a):
    from aistudio.router import core
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", f"router:{a.name}")
    out = core.remove_specialist(".", a.name)
    record_action("router.remove", a.name, {})
    return out


@_run
def _gate(a):
    from aistudio.router import core
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    if bool(a.run) == bool(a.none):
        raise core.RouterError("give --run DIR, or --none to route without a gate")
    gate("register", "router:gate")
    out = core.set_gate(".", None if a.none else a.run, a.min_confidence)
    record_action("router.gate", a.run or "none", {"min_confidence": a.min_confidence})
    return out


@_run
def _train_gate(a):
    from aistudio.router import core
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    examples = {}
    for item in a.examples:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise core.RouterError(f"--examples takes NAME=FILE, not {item!r}")
        if name in examples:
            raise core.RouterError(f"{name} is given twice")
        examples[name] = path
    gate("train", f"router:gate:{a.run_dir}")
    gate("register", "router:gate")
    if Path(a.run_dir).exists() and any(Path(a.run_dir).iterdir()):
        raise core.RouterError(f"{a.run_dir} already has files; choose a new folder for the gate")
    out = core.train_gate(".", examples, a.run_dir, seed=a.seed, min_confidence=a.min_confidence)
    record_action("router.train_gate", a.run_dir, {"examples": out["examples"]})
    return out


@_run
def _fallback(a):
    from aistudio.router import core
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    if bool(a.ollama) == bool(a.none):
        raise core.RouterError("give --ollama MODEL, or --none to route without a fallback")
    gate("register", "router:fallback")
    out = core.set_fallback(".", None if a.none else a.ollama, a.votes)
    record_action("router.fallback", a.ollama or "none", {"votes": a.votes})
    return out


@_run
def _ask(a):
    from aistudio.router import core
    from aistudio.security.gate import gate
    gate("classify", "router:ask")
    texts = [" ".join(a.text)] if a.text else [x.strip() for x in sys.stdin if x.strip()]
    if not texts or not texts[0].strip():
        raise core.RouterError("give a question, or pipe questions in one per line")
    res = core.Router.from_project().route_many(texts, use_fallback=not a.no_fallback)
    return res[0] if len(res) == 1 else res


@_run
def _eval(a):
    from aistudio.router import core
    from aistudio.security.gate import gate
    gate("eval", f"router:eval:{a.file}")
    rows = core.read_rows(a.file)
    if a.limit:
        rows = rows[:a.limit]
    report = core.evaluate(core.Router.from_project(), rows, sweep=a.sweep, use_fallback=not a.no_fallback)
    report["test_set"] = str(a.file)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def add_router_commands(sub) -> None:
    r = sub.add_parser("router", help="send each question to the right specialist, with a big-model backup"
                       ).add_subparsers(dest="action", required=True)
    r.add_parser("show", help="the team, its gate and fallback, and any warnings").set_defaults(fn=_show)
    ad = r.add_parser("add", help="add a specialist to the team")
    ad.add_argument("name"); ad.add_argument("--run", help="a trained run in this project")
    ad.add_argument("--ollama", help="a chat model in the Ollama app on this computer")
    ad.add_argument("--min-confidence", type=float, default=0.6,
                    help="below this, the question goes to the fallback (text specialists only)")
    ad.add_argument("--about", help="one line on what it handles"); ad.set_defaults(fn=_add)
    rm = r.add_parser("remove", help="take a specialist out of the team")
    rm.add_argument("name"); rm.set_defaults(fn=_remove)
    g = r.add_parser("gate", help="use a classifier whose labels are specialist names to pick one")
    g.add_argument("--run"); g.add_argument("--none", action="store_true")
    g.add_argument("--min-confidence", type=float, default=0.5); g.set_defaults(fn=_gate)
    tg = r.add_parser("train-gate", help="train a gate from example questions for each specialist")
    tg.add_argument("--examples", action="append", required=True, metavar="NAME=FILE",
                    help="JSONL with a text field; give once per specialist")
    tg.add_argument("--run-dir", required=True); tg.add_argument("--seed", type=int, default=0)
    tg.add_argument("--min-confidence", type=float, default=0.5); tg.set_defaults(fn=_train_gate)
    fb = r.add_parser("fallback", help="a bigger Ollama model for questions no specialist is sure about")
    fb.add_argument("--ollama"); fb.add_argument("--none", action="store_true")
    fb.add_argument("--votes", type=int, default=1, help="ask it this many times and take the majority")
    fb.set_defaults(fn=_fallback)
    ask = r.add_parser("ask", help="route a question (or questions on stdin, one per line)")
    ask.add_argument("text", nargs="*"); ask.add_argument("--no-fallback", action="store_true")
    ask.set_defaults(fn=_ask)
    ev = r.add_parser("eval", help="score the routed team on labelled questions")
    ev.add_argument("file", help="JSONL with text and label")
    ev.add_argument("--sweep", action="store_true",
                    help="also ask the fallback about every question and report other thresholds")
    ev.add_argument("--no-fallback", action="store_true", help="score the specialists alone")
    ev.add_argument("--limit", type=int); ev.add_argument("-o", "--output")
    ev.set_defaults(fn=_eval)

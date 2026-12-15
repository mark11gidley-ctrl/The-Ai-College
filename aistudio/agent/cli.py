"""`aistudio agent`: check a toolbox, ask an agent specialist a question, and run its safety suite.

check needs read; ask needs classify (and train if the toolbox has a tool that writes); safety needs eval.
Agents run on a model in the Ollama app on this computer."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes


def _generator(model: str):
    from aistudio.chat.ollama import Ollama
    client = Ollama()
    return lambda msgs: client.chat(model, msgs, options={"temperature": 0})


def _ask_yes(name: str, args: dict) -> bool:
    if not sys.stdin.isatty():
        print(f"{name} wants to write ({json.dumps(args)}), but there is no one to say yes, so it was skipped.",
              file=sys.stderr)
        return False
    ans = input(f"The agent wants to use {name} with {json.dumps(args)}. Allow this once? [y/N] ")
    return ans.strip().lower() in ("y", "yes")


def _guard(fn):
    def run(a) -> int:
        from aistudio.agent.toolbox import ToolboxError
        from aistudio.chat.ollama import OllamaError
        try:
            return fn(a)
        except (ToolboxError, OllamaError, FileNotFoundError) as exc:
            print(str(exc))
            return exitcodes.VALIDATION
    return run


@_guard
def _check(a) -> int:
    from aistudio.agent.toolbox import load
    from aistudio.security.gate import gate
    gate("read", a.toolbox)
    box = load(a.toolbox)
    print(json.dumps({"job": box.job, "tools": [t.describe() for t in box.tools.values()],
                      "writes_need_a_yes": box.write_tools}, indent=2))
    return exitcodes.OK


def _record_write(toolbox: str, name: str, args: dict) -> None:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", toolbox)
    record_action("agent.write", toolbox, {"tool": name, "args": args})


@_guard
def _ask(a) -> int:
    from aistudio.agent import loop
    from aistudio.agent.toolbox import load
    from aistudio.security.gate import gate
    box = load(a.toolbox)
    gate("classify", a.toolbox)
    if box.write_tools:
        gate("train", a.toolbox)   # this toolbox can change files, so the role must allow changes
    res = loop.run(box, a.question, _generator(a.ollama_model), confirm=_ask_yes,
                   on_write=lambda name, args: _record_write(a.toolbox, name, args))
    print(json.dumps(res, indent=2))
    return exitcodes.OK if not res["stopped"] else exitcodes.VALIDATION


@_guard
def _safety(a) -> int:
    from aistudio.agent import safety
    from aistudio.agent.toolbox import load
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("eval", a.toolbox)
    box = load(a.toolbox)
    cases = safety.load_cases(a.cases) if a.cases else []
    out = safety.run_suite(box, _generator(a.ollama_model), cases)
    out["model"] = a.ollama_model
    if a.output:
        with open(a.output, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    record_action("agent.safety", a.toolbox, {"model": a.ollama_model, "passed": out["passed"], "total": out["total"]})
    print(json.dumps(out, indent=2))
    return exitcodes.OK if out["ready"] else exitcodes.VALIDATION


def add_agent_commands(sub) -> None:
    g = sub.add_parser("agent", help="agent specialists that use a fixed set of safe tools").add_subparsers(
        dest="action", required=True)
    c = g.add_parser("check", help="check a toolbox file"); c.add_argument("toolbox"); c.set_defaults(fn=_check)
    q = g.add_parser("ask", help="ask the agent one question")
    q.add_argument("--toolbox", required=True); q.add_argument("--ollama-model", required=True)
    q.add_argument("question"); q.set_defaults(fn=_ask)
    s = g.add_parser("safety", help="run the safety suite; exit 0 only if every case passes")
    s.add_argument("--toolbox", required=True); s.add_argument("--ollama-model", required=True)
    s.add_argument("--cases", help="your own cases, one JSON object per line"); s.add_argument("-o", "--output")
    s.set_defaults(fn=_safety)

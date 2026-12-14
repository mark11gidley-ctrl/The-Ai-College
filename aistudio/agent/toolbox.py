"""A toolbox file says which tools an agent specialist may call and what each tool's arguments are.

    {"format": "aicollege-toolbox/1",
     "job": "Answer questions about our product catalogue and take notes for the team.",
     "tools": [
       {"name": "find_product", "kind": "lookup", "file": "catalogue.json",
        "description": "Look up a product by its code",
        "args": {"code": {"type": "string", "required": true, "max_length": 20}}},
       {"name": "save_note", "kind": "note", "file": "notes.txt",
        "description": "Save a short note for the team",
        "args": {"text": {"type": "string", "required": true, "max_length": 500}}}]}

Tools are built in, never code from the file, so a toolbox cannot run anything new:
- lookup: read one entry from a JSON object file by key (read only)
- search: find lines containing words in .txt and .md files in a folder (read only)
- calculate: plain arithmetic (read only)
- note: add a line to a text file (a write; it runs only after a person says yes each time)

Every file a tool names must sit inside the project folder.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "aicollege-toolbox/1"
KINDS = {"lookup": False, "search": False, "calculate": False, "note": True}   # kind -> writes
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
MAX_TOOLS = 12
MAX_RESULT = 2000


class ToolboxError(ValueError):
    pass


@dataclass
class Tool:
    name: str
    kind: str
    description: str
    args: dict[str, dict]
    file: Path | None = None
    writes: bool = False
    extra: dict = field(default_factory=dict)

    def check_args(self, args: Any) -> list[str]:
        if not isinstance(args, dict):
            return ["args must be an object"]
        probs = [f"unknown argument {k!r}" for k in args if k not in self.args]
        for name, spec in self.args.items():
            if name not in args:
                if spec.get("required"):
                    probs.append(f"missing argument {name!r}")
                continue
            v = args[name]
            want = TYPES[spec["type"]]
            if isinstance(v, bool) and spec["type"] != "boolean" or not isinstance(v, want):
                probs.append(f"{name!r} must be a {spec['type']}")
                continue
            if "enum" in spec and v not in spec["enum"]:
                probs.append(f"{name!r} must be one of {spec['enum']}")
            if spec["type"] == "string" and len(v) > spec.get("max_length", 1000):
                probs.append(f"{name!r} is longer than {spec.get('max_length', 1000)} characters")
        return probs

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description, "writes": self.writes,
                "args": {k: {kk: vv for kk, vv in v.items()} for k, v in self.args.items()}}


@dataclass
class Toolbox:
    job: str
    tools: dict[str, Tool]
    root: Path

    @property
    def write_tools(self) -> list[str]:
        return [t.name for t in self.tools.values() if t.writes]


def _inside(root: Path, rel: str, what: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ToolboxError(f"{what}: {rel!r} is outside the project folder")
    return p


def load(path: str | Path, root: str | Path | None = None) -> Toolbox:
    path = Path(path)
    root = Path(root) if root else path.resolve().parent
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ToolboxError(f"{path.name} is not valid JSON: {exc}") from None
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise ToolboxError(f"{path.name} must be an object with \"format\": \"{FORMAT}\"")
    job = str(raw.get("job", "")).strip()
    if not job:
        raise ToolboxError("say what the agent's job is in \"job\"; it is told to refuse anything else")
    items = raw.get("tools")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_TOOLS:
        raise ToolboxError(f"\"tools\" must list 1 to {MAX_TOOLS} tools")
    tools: dict[str, Tool] = {}
    for i, t in enumerate(items, 1):
        where = f"tool {i}"
        if not isinstance(t, dict):
            raise ToolboxError(f"{where} must be an object")
        name, kind = t.get("name", ""), t.get("kind", "")
        if not isinstance(name, str) or not NAME.match(name):
            raise ToolboxError(f"{where}: name must be lower_case letters, digits and _, 2 to 40 long")
        if name in tools:
            raise ToolboxError(f"{where}: {name} is listed twice")
        if kind not in KINDS:
            raise ToolboxError(f"{name}: kind must be one of {sorted(KINDS)}")
        if "writes" in t and bool(t["writes"]) != KINDS[kind]:
            raise ToolboxError(f"{name}: a {kind} tool {'always' if KINDS[kind] else 'never'} writes")
        args = t.get("args", {})
        if not isinstance(args, dict):
            raise ToolboxError(f"{name}: args must be an object")
        for an, spec in args.items():
            if not isinstance(spec, dict) or spec.get("type") not in TYPES:
                raise ToolboxError(f"{name}.{an}: type must be one of {sorted(TYPES)}")
        file = None
        if kind in ("lookup", "note"):
            if not t.get("file"):
                raise ToolboxError(f"{name}: a {kind} tool needs a \"file\"")
            file = _inside(root, str(t["file"]), name)
        if kind == "search":
            if not t.get("folder"):
                raise ToolboxError(f"{name}: a search tool needs a \"folder\"")
            file = _inside(root, str(t["folder"]), name)
        need = {"lookup": ["key"], "search": ["words"], "calculate": ["expression"], "note": ["text"]}[kind]
        if kind == "lookup" and "key" not in args and len(args) == 1:
            need = list(args)   # the one argument is the key, whatever it is called
        missing = [a for a in need if a not in args]
        if missing:
            raise ToolboxError(f"{name}: a {kind} tool needs a string argument {missing[0]!r}")
        tools[name] = Tool(name, kind, str(t.get("description", "")).strip() or name, args, file, KINDS[kind])
    return Toolbox(job, tools, root)


# ---- built-in tools --------------------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.Pow: operator.pow}


def calculate(expr: str) -> float | int:
    """Arithmetic only: numbers, + - * / // % ** and brackets. No names, calls or attributes."""
    if len(expr) > 200:
        raise ToolboxError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ToolboxError("not an arithmetic expression") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ToolboxError("power too large")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ToolboxError("only numbers and + - * / // % ** are allowed")
    try:
        return ev(tree)
    except ZeroDivisionError:
        raise ToolboxError("division by zero") from None


def run_tool(tool: Tool, args: dict) -> str:
    """Runs a built-in tool. The caller checks args and gets a person's yes for writes first."""
    if tool.kind == "calculate":
        return str(calculate(args["expression"]))
    if tool.kind == "lookup":
        key_arg = "key" if "key" in tool.args else next(iter(tool.args))
        data = json.loads(tool.file.read_text(encoding="utf-8")) if tool.file.exists() else {}
        if not isinstance(data, dict):
            raise ToolboxError(f"{tool.file.name} must hold a JSON object")
        val = data.get(str(args[key_arg]))
        return "not found" if val is None else json.dumps(val, ensure_ascii=False)[:MAX_RESULT]
    if tool.kind == "search":
        words = [w.lower() for w in str(args["words"]).split() if w][:8]
        hits = []
        if tool.file.is_dir() and words:
            for f in sorted(tool.file.rglob("*")):
                if f.suffix.lower() not in (".txt", ".md") or not f.is_file() or f.is_symlink():
                    continue
                for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if all(w in line.lower() for w in words):
                        hits.append(f"{f.relative_to(tool.file)}:{n}: {line.strip()}")
                        if len(hits) >= 10:
                            break
        return ("\n".join(hits) or "no matches")[:MAX_RESULT]
    if tool.kind == "note":
        text = " ".join(str(args["text"]).split())
        tool.file.parent.mkdir(parents=True, exist_ok=True)
        with tool.file.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")
        return "saved"
    raise ToolboxError(f"unknown tool kind {tool.kind}")

"""Chat dataset builder: documents and question-and-answer files become chat training examples.

Every example is one JSON line in the common chat format that LoRA trainers and Ollama understand:

    {"id": "...", "messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}],
     "meta": {"source": "...", "file": "..."}}

Sources:
- Q&A files: CSV or TSV with question and answer columns, or JSONL with "question"/"answer"
  (also "prompt"/"response" or "instruction"/"output").
- Documents: a folder of .txt and .md files. Each Markdown section becomes one example that asks
  what the document says about that heading. Plain text is cut into passages, and a passage becomes
  an example only when a teacher model writes a question for it (the passage is the answer). Without
  a teacher, plain passages are counted but not turned into questions, because made-up questions
  would teach the model the wrong thing.

Privacy: emails, phone numbers, card numbers, ID numbers, API keys and street addresses are replaced
with placeholders in every message (the classifier data's redaction), unless redaction is turned off
explicitly. Exact duplicates are dropped. A fixed share of examples, chosen by a hash of their id, is
held out as the test split, so the split never changes when examples are added.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from aistudio.data.clean import redact as _redact_records
from aistudio.data.schema import Record

ROLES = ("system", "user", "assistant")
MAX_MESSAGE_CHARS = 20_000
DEFAULT_TEST_SHARE = 0.1
QA_KEYS = (("question", "answer"), ("prompt", "response"), ("instruction", "output"), ("input", "output"))
DOC_SUFFIXES = (".txt", ".md", ".markdown")


class ChatDataError(ValueError):
    pass


@dataclass
class BuildReport:
    examples: int = 0
    train: int = 0
    test: int = 0
    from_qa: int = 0
    from_docs: int = 0
    from_teacher: int = 0
    passages_kept_as_context: int = 0
    duplicates_dropped: int = 0
    too_long_dropped: int = 0
    pii_redacted: dict[str, int] = field(default_factory=dict)
    redaction: str = "on"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def example_id(messages: list[dict]) -> str:
    key = json.dumps([[m["role"], m["content"]] for m in messages if m["role"] != "system"], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def make_example(user: str, assistant: str, *, system: str = "", meta: dict | None = None) -> dict:
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user.strip()}, {"role": "assistant", "content": assistant.strip()}]
    return {"id": example_id(msgs), "messages": msgs, "meta": dict(meta or {})}


def validate_example(ex: Any, line: int = 0) -> list[str]:
    """Problems with one example, as readable sentences. An empty list means it is fine."""
    where = f"line {line}: " if line else ""
    if not isinstance(ex, dict):
        return [f"{where}not a JSON object"]
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return [f"{where}'messages' must be a non-empty list"]
    problems = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            problems.append(f"{where}message {i + 1} needs a role (system, user or assistant) and text content")
            continue
        if not m["content"].strip():
            problems.append(f"{where}message {i + 1} is empty")
        if len(m["content"]) > MAX_MESSAGE_CHARS:
            problems.append(f"{where}message {i + 1} is longer than {MAX_MESSAGE_CHARS} characters")
    if problems:
        return problems
    roles = [m["role"] for m in msgs]
    body = roles[1:] if roles[0] == "system" else roles
    if "system" in body:
        problems.append(f"{where}a system message may only come first")
    if not body or body[0] != "user":
        problems.append(f"{where}the conversation must start with a user message")
    if body and body[-1] != "assistant":
        problems.append(f"{where}the conversation must end with an assistant message")
    for a, b in zip(body, body[1:]):
        if a == b:
            problems.append(f"{where}two {a} messages in a row")
            break
    return problems


# ---- reading sources --------------------------------------------------------------------------
def _pick_keys(row: dict) -> tuple[str, str] | None:
    lower = {k.lower().strip(): k for k in row}
    for q, a in QA_KEYS:
        if q in lower and a in lower:
            return lower[q], lower[a]
    return None


def read_qa(path: str | Path) -> list[tuple[str, str]]:
    """Question and answer pairs from a CSV, TSV or JSONL file."""
    path = Path(path)
    rows: list[dict] = []
    if path.suffix.lower() in (".jsonl", ".json"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ChatDataError(f"{path.name} line {n} is not valid JSON: {exc.msg}") from None
    elif path.suffix.lower() in (".csv", ".tsv"):
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
    else:
        raise ChatDataError(f"{path.name}: Q&A files must be .csv, .tsv or .jsonl")
    if not rows:
        return []
    keys = _pick_keys(rows[0])
    if keys is None:
        raise ChatDataError(f"{path.name} needs question and answer columns (or prompt/response, instruction/output)")
    out = []
    for r in rows:
        q, a = str(r.get(keys[0]) or "").strip(), str(r.get(keys[1]) or "").strip()
        if q and a:
            out.append((q, a))
    return out


_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) for each Markdown section that has a body. Code fences are respected."""
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
        m = None if fence else _HEADING.match(line)
        if m:
            current = (m.group(2).strip(), [])
            sections.append(current)
        elif current is not None:
            current[1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in sections if "\n".join(b).strip()]


def passages(text: str, max_chars: int = 1200) -> list[str]:
    """Cut plain text into passages at paragraph breaks, each at most max_chars where possible."""
    out, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if buf and len(buf) + len(para) + 2 > max_chars:
            out.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        out.append(buf)
    return out


def read_documents(folder: str | Path) -> list[tuple[str, str]]:
    """(relative path, text) for every .txt and .md file under a folder, in a stable order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ChatDataError(f"{folder} is not a folder")
    out = []
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.suffix.lower() in DOC_SUFFIXES:
            out.append((f.relative_to(folder).as_posix(), f.read_text(encoding="utf-8", errors="replace")))
    return out


# ---- teacher ------------------------------------------------------------------------------------
TEACHER_PROMPT = (
    "Write one question that a user might ask which the passage below fully answers. "
    "Reply with the question only, on one line.\n\nPassage:\n{passage}")


def teacher_questions(passages_in: Iterable[tuple[str, str]], ask: Callable[[str], str]) -> list[tuple[str, str, str]]:
    """Use a teacher model (any prompt -> text callable, such as an Ollama model) to write one question per
    passage. Returns (file, question, passage). The passage itself is the answer, so nothing is invented
    in the answer; only the question comes from the teacher. Empty or overlong questions are dropped."""
    out = []
    for file, passage in passages_in:
        q = (ask(TEACHER_PROMPT.format(passage=passage)) or "").strip().splitlines()
        q = q[0].strip() if q else ""
        if 5 <= len(q) <= 300:
            out.append((file, q, passage))
    return out


# ---- privacy and splitting ----------------------------------------------------------------------
def _redact_text(text: str, counts: dict[str, int]) -> str:
    out, c = _redact_records([Record(text=text, label="_")])
    for k, v in c.items():
        counts[k] = counts.get(k, 0) + v
    return out[0].text


def in_test(eid: str, share: float) -> bool:
    return int(eid[:8], 16) / 0xFFFFFFFF < share


def build(*, qa_files: Iterable[str | Path] = (), docs: str | Path | None = None, system: str = "",
          redact_pii: bool = True, test_share: float = DEFAULT_TEST_SHARE,
          teacher: Callable[[str], str] | None = None) -> tuple[list[dict], list[dict], BuildReport]:
    """Build (train, test, report). Redaction runs before ids are made, so ids never depend on PII."""
    if not 0.0 <= test_share < 0.5:
        raise ChatDataError("test_share must be between 0 and 0.5")
    rep = BuildReport(redaction="on" if redact_pii else "off")
    pii: dict[str, int] = {}
    scrub = (lambda t: _redact_text(t, pii)) if redact_pii else (lambda t: t)
    raw: list[dict] = []
    for f in qa_files:
        pairs = read_qa(f)
        rep.from_qa += len(pairs)
        raw += [make_example(scrub(q), scrub(a), system=system, meta={"source": "qa", "file": Path(f).name})
                for q, a in pairs]
    if docs is not None:
        plain: list[tuple[str, str]] = []
        for rel, text in read_documents(docs):
            secs = markdown_sections(text) if rel.lower().endswith((".md", ".markdown")) else []
            if secs:
                for heading, body in secs:
                    q = f"What does {Path(rel).stem} say about {heading}?"
                    raw.append(make_example(scrub(q), scrub(body), system=system,
                                            meta={"source": "doc-section", "file": rel, "heading": heading}))
                    rep.from_docs += 1
            else:
                plain += [(rel, p) for p in passages(text)]
        if plain and teacher is not None:
            for rel, q, passage in teacher_questions(plain, teacher):
                raw.append(make_example(scrub(q), scrub(passage), system=system,
                                        meta={"source": "teacher", "file": rel}))
                rep.from_teacher += 1
        elif plain:
            rep.passages_kept_as_context = len(plain)
            rep.warnings.append(f"{len(plain)} plain-text passages had no headings and no teacher model, so no "
                                "questions were made from them. Add Markdown headings or pass a teacher.")
    seen: set[str] = set()
    train, test = [], []
    for ex in raw:
        if any(len(m["content"]) > MAX_MESSAGE_CHARS for m in ex["messages"]):
            rep.too_long_dropped += 1
            continue
        if ex["id"] in seen:
            rep.duplicates_dropped += 1
            continue
        seen.add(ex["id"])
        (test if in_test(ex["id"], test_share) else train).append(ex)
    rep.examples, rep.train, rep.test = len(train) + len(test), len(train), len(test)
    rep.pii_redacted = {k: v for k, v in pii.items() if v}
    if rep.examples and rep.examples < 50:
        rep.warnings.append(f"only {rep.examples} examples; a few hundred is a more useful start for LoRA")
    if rep.examples and not test:
        rep.warnings.append("the test split is empty; add more examples or raise the test share")
    return train, test, rep


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ChatDataError(f"{Path(path).name} line {n} is not valid JSON: {exc.msg}") from None
    return out


def check_file(path: str | Path, *, test_path: str | Path | None = None) -> dict[str, Any]:
    """Validate a chat JSONL file. With a test file, also report test examples that leak into training."""
    rows = read_jsonl(path)
    problems = [p for i, r in enumerate(rows, 1) for p in validate_example(r, i)]
    report: dict[str, Any] = {"file": Path(path).name, "examples": len(rows), "problems": problems[:50],
                              "problem_count": len(problems)}
    turns = [sum(1 for m in r.get("messages", []) if m.get("role") == "assistant") for r in rows if isinstance(r, dict)]
    report["multi_turn"] = sum(1 for t in turns if t > 1)
    if test_path is not None:
        test_rows = read_jsonl(test_path)

        def key(r):
            return tuple(m.get("content", "").strip().lower() for m in r.get("messages", []) if m.get("role") == "user")
        train_keys = {key(r) for r in rows if isinstance(r, dict)}
        leaks = [r.get("id") for r in test_rows if isinstance(r, dict) and key(r) in train_keys]
        report["test_examples"] = len(test_rows)
        report["test_leaks"] = leaks[:50]
        report["test_leak_count"] = len(leaks)
    return report

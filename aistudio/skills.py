"""Skill packs: a preset-like bundle of label set, profile, guardrails, a data template and a README.

A pack is one JSON file with a schema version, per-file SHA-256 checksums and a manifest checksum.
Install never runs code: packs may contain only the allowed text files and no executable content.
Built-in packs ship with DEMO data, marked in their README and in `data_kind`.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from aistudio.profiles import PROFILES

PACK_FORMAT = 1
ALLOWED_FILES = ("README.md", "data.jsonl", "template.csv")
NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,48}$")
MAX_PACK_BYTES = 5 * 1024 * 1024
SECRET_WORDS = ("secret", "token", "password", "api_key", "apikey", "credential")
EXEC_KEYS = ("code", "script", "hook", "command", "exec", "eval", "entrypoint")
TOP_KEYS = {"pack_format", "name", "version", "description", "labels", "profile", "data_kind",
            "guardrails", "eval_suite", "files", "manifest_sha256"}


class PackError(ValueError):
    pass


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_digest(meta: dict, files: dict) -> str:
    body = {k: meta[k] for k in sorted(meta)}
    body["files"] = {n: f["sha256"] for n, f in sorted(files.items())}
    return _sha(json.dumps(body, sort_keys=True, separators=(",", ":")))


_META_KEYS = ("pack_format", "name", "version", "description", "labels", "profile",
              "data_kind", "guardrails", "eval_suite")


def _meta_of(pack: dict) -> dict:
    return {k: pack[k] for k in _META_KEYS}


def validate_pack(pack: dict) -> list[str]:
    """Returns a list of problems. Empty means the pack is valid."""
    problems = []
    if not isinstance(pack, dict):
        return ["pack must be a JSON object"]
    for k in pack:
        if k not in TOP_KEYS:
            problems.append(f"unknown key {k!r}")
        if any(w in k.lower() for w in SECRET_WORDS):
            problems.append(f"key {k!r} looks like a secret; secrets are never stored in packs")
        if any(k.lower() == e for e in EXEC_KEYS):
            problems.append(f"key {k!r} would carry code; packs must not contain executable content")
    missing = TOP_KEYS - {"manifest_sha256"} - set(pack)
    if missing:
        problems.append(f"missing keys: {sorted(missing)}")
        return problems
    if pack["pack_format"] != PACK_FORMAT:
        problems.append(f"pack_format {pack['pack_format']} is not supported (expected {PACK_FORMAT})")
    if not NAME_RE.match(str(pack["name"])):
        problems.append("name must match ^[a-z][a-z0-9-]{1,48}$")
    labels = pack["labels"]
    if not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels) \
            or not all(isinstance(l, str) and l.strip() for l in labels):
        problems.append("labels must be at least two unique non-empty names")
    if pack["profile"] not in PROFILES:
        problems.append(f"profile {pack['profile']!r} is not a known profile")
    if pack["data_kind"] not in ("demo", "user"):
        problems.append("data_kind must be 'demo' or 'user'")
    if not isinstance(pack["guardrails"], list):
        problems.append("guardrails must be a list of strings")
    files = pack["files"]
    if not isinstance(files, dict):
        return problems + ["files must be an object"]
    for name, f in files.items():
        if name not in ALLOWED_FILES:
            problems.append(f"file {name!r} is not allowed in a pack")
            continue
        if not isinstance(f, dict) or "text" not in f or "sha256" not in f:
            problems.append(f"file {name!r} needs text and sha256")
            continue
        if _sha(f["text"]) != f["sha256"]:
            problems.append(f"checksum mismatch for {name!r}; the pack was changed")
    if pack.get("data_kind") == "demo" and "README.md" in files and "DEMO" not in files["README.md"].get("text", ""):
        problems.append("demo packs must say DEMO in their README")
    if "manifest_sha256" in pack and not problems:
        if pack["manifest_sha256"] != _manifest_digest(_meta_of(pack), files):
            problems.append("manifest checksum mismatch")
    if pack.get("data_kind") == "demo" and pack.get("profile") and not labels:
        problems.append("demo pack has no labels")
    return problems


def build_pack(meta: dict, file_texts: dict[str, str]) -> dict:
    files = {n: {"sha256": _sha(t), "text": t} for n, t in sorted(file_texts.items())}
    pack = {**meta, "files": files}
    pack["manifest_sha256"] = _manifest_digest(_meta_of(pack), files)
    return pack


def write_pack(pack: dict, out: str | Path) -> Path:
    problems = validate_pack(pack)
    if problems:
        raise PackError("; ".join(problems))
    text = json.dumps(pack, indent=2, sort_keys=True)
    if len(text.encode("utf-8")) > MAX_PACK_BYTES:
        raise PackError("pack is larger than 5 MB")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new file")
    out.write_text(text, encoding="utf-8")
    return out


def load_pack(path: str | Path) -> dict:
    p = Path(path)
    if p.stat().st_size > MAX_PACK_BYTES:
        raise PackError("pack is larger than 5 MB")
    try:
        pack = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PackError(f"{p}: not valid JSON (line {exc.lineno}, column {exc.colno})") from exc
    return pack


# ---- built-in packs (demo data only) -------------------------------------
BUILTIN = {
    "support-ticket-router": {
        "description": "Routes support tickets to billing, shipping, technical or account teams.",
        "labels": ["billing", "shipping", "technical", "account"],
        "examples": {
            "billing": ["I was charged twice for my plan this month", "where is my invoice for march",
                        "please refund the extra payment on my card"],
            "shipping": ["my parcel has not arrived after two weeks", "tracking has not updated since monday",
                         "the package was delivered to the wrong address"],
            "technical": ["the app crashes when I open settings", "error code 504 on every upload",
                          "the export button does nothing on my laptop"],
            "account": ["I forgot my password and the reset email never came", "how do I change my login email",
                        "please close my account and delete my profile"],
        },
    },
    "review-sentiment": {
        "description": "Labels short product reviews as positive, negative or neutral.",
        "labels": ["positive", "negative", "neutral"],
        "examples": {
            "positive": ["absolutely love this, works perfectly", "great value and fast delivery",
                         "exceeded my expectations, would buy again"],
            "negative": ["broke after one day, very disappointed", "terrible quality and rude support",
                         "would not recommend, waste of money"],
            "neutral": ["it does what it says, nothing special", "arrived on time, average build quality",
                        "okay for the price, not great not bad"],
        },
    },
    "faq-intent": {
        "description": "Matches customer questions to FAQ intents: opening hours, pricing, returns or contact.",
        "labels": ["hours", "pricing", "returns", "contact"],
        "examples": {
            "hours": ["what time do you open on saturday", "are you open on public holidays",
                      "when does the store close tonight"],
            "pricing": ["how much does the premium plan cost", "is there a discount for students",
                        "what are your monthly prices"],
            "returns": ["can I return an item after thirty days", "how do I send back a faulty product",
                        "is the return shipping free"],
            "contact": ["what is your phone number", "how can I email your support team",
                        "is there a live chat on the website"],
        },
    },
}


def _demo_records(name: str, per_label: int = 40) -> list[dict]:
    spec = BUILTIN[name]
    out = []
    for lab in spec["labels"]:
        base = spec["examples"][lab]
        for i in range(per_label):
            out.append({"text": f"{base[i % len(base)]} ({i})", "label": lab})
    return out


def builtin_pack(name: str) -> dict:
    if name not in BUILTIN:
        raise PackError(f"no built-in pack {name!r}; choose from {sorted(BUILTIN)}")
    spec = BUILTIN[name]
    data = "\n".join(json.dumps(r) for r in _demo_records(name)) + "\n"
    readme = (f"# {name}\n\nDEMO DATA. The examples in data.jsonl are synthetic and exist to show the format. "
              f"Replace them with real, labelled examples before training anything you will rely on.\n\n"
              f"{spec['description']}\n\nLabels: {', '.join(spec['labels'])}\n")
    template = "text,label\n" + "\n".join(f"{t},{l}" for l in spec["labels"] for t in spec["examples"][l][:1]) + "\n"
    meta = {"pack_format": PACK_FORMAT, "name": name, "version": "1.0.0", "description": spec["description"],
            "labels": spec["labels"], "profile": "balanced", "data_kind": "demo",
            "guardrails": ["Demo data only: do not use the trained model for real decisions."],
            "eval_suite": "validation"}
    return build_pack(meta, {"README.md": readme, "data.jsonl": data, "template.csv": template})


def install_pack(source: str, skills_dir: str | Path) -> Path:
    """Verify a pack file (or a built-in) and write it under skills_dir/NAME. Never runs code."""
    pack = builtin_pack(source.split(":", 1)[1]) if source.startswith("builtin:") else load_pack(source)
    problems = validate_pack(pack)
    if problems:
        raise PackError("refusing to install: " + "; ".join(problems))
    dest = Path(skills_dir) / pack["name"]
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; remove it yourself or choose another name")
    dest.mkdir(parents=True)
    (dest / "pack.json").write_text(json.dumps(_meta_of(pack) | {"manifest_sha256": pack["manifest_sha256"],
                                                                  "files": {n: f["sha256"] for n, f in pack["files"].items()}},
                                               indent=2, sort_keys=True), encoding="utf-8")
    for name, f in pack["files"].items():
        (dest / name).write_text(f["text"], encoding="utf-8")
    return dest


def list_skills(skills_dir: str | Path = "skills") -> dict[str, Any]:
    d = Path(skills_dir)
    installed = sorted(p.name for p in d.iterdir() if (p / "pack.json").exists()) if d.exists() else []
    return {"installed": installed, "builtin": sorted(BUILTIN)}


def new_pack_folder(name: str, labels: list[str], out_dir: str | Path) -> Path:
    if not NAME_RE.match(name):
        raise PackError("name must match ^[a-z][a-z0-9-]{1,48}$")
    if len(labels) < 2:
        raise PackError("give at least two labels")
    dest = Path(out_dir) / name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    dest.mkdir(parents=True)
    (dest / "README.md").write_text(f"# {name}\n\nDescribe what this specialist should label.\n\nLabels: {', '.join(labels)}\n",
                                    encoding="utf-8")
    (dest / "template.csv").write_text("text,label\n" + "\n".join(f"<example for {l}>,{l}" for l in labels) + "\n",
                                       encoding="utf-8")
    (dest / "data.jsonl").write_text("", encoding="utf-8")
    meta = {"pack_format": PACK_FORMAT, "name": name, "version": "0.1.0", "description": "",
            "labels": labels, "profile": "balanced", "data_kind": "user", "guardrails": [], "eval_suite": "validation"}
    (dest / "pack.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return dest


def pack_folder(folder: str | Path, out: str | Path) -> Path:
    d = Path(folder)
    meta = json.loads((d / "pack.json").read_text(encoding="utf-8"))
    texts = {n: (d / n).read_text(encoding="utf-8") for n in ALLOWED_FILES if (d / n).exists()}
    extra = [p.name for p in d.iterdir() if p.is_file() and p.name not in ALLOWED_FILES and p.name != "pack.json"]
    if extra:
        raise PackError(f"files not allowed in a pack: {extra}")
    meta = {k: meta[k] for k in ("pack_format", "name", "version", "description", "labels", "profile",
                                 "data_kind", "guardrails", "eval_suite")}
    return write_pack(build_pack(meta, texts), out)

"""Specialist presets: a named label set, a tuned training configuration and a starter dataset.

A preset is a starting point, not a guarantee. Each one has a generated demo dataset so the whole
path (scaffold, train, evaluate) can be run end to end. Replace the demo data with real, labelled
examples before relying on a model. Presets never send data anywhere and never touch the network.
"""
from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from aistudio.config import RunConfig, default_config


@dataclass(frozen=True)
class Preset:
    name: str
    title: str
    description: str
    # label -> keywords used to generate the demo dataset (and as a hint for real data)
    topics: dict[str, tuple[str, ...]]
    train: dict = field(default_factory=dict)
    category: str = "general"
    required_inputs: tuple[str, ...] = ("labelled examples in JSONL: id, text, label",)
    guardrails: tuple[str, ...] = ()
    eval_suite: str = "default"
    version: int = 1
    source: str = "builtin"      # "builtin" | "user"

    @property
    def labels(self) -> list[str]:
        return sorted(self.topics)

    @property
    def is_builtin(self) -> bool:
        return self.source == "builtin"


# Shared starting point, equal to the `balanced` general profile. It is NOT the best setting found:
# on the benchmark, `baseline-fast` scores higher on validation (see `python3 -m aistudio bench`).
# Presets inherit this config and may override it with a one-line reason per override.
_BASE_TRAIN = {"batch_size": 16, "lr": 0.05, "epochs": 10, "ngram_max": 2, "n_features": 2 ** 16,
               "weight_decay": 1e-4, "scheduler": "cosine", "patience": 3}

_COMMON = ("the", "my", "is", "a", "this", "please", "I", "need", "help", "with", "of", "and", "to", "it")

PRESETS: dict[str, Preset] = {p.name: p for p in [
    Preset(
        "support-triage", "Customer support triage",
        "Routes a support message to the team that should handle it.",
        {"billing": ("invoice", "charge", "refund", "payment", "subscription", "fee", "double"),
         "shipping": ("parcel", "tracking", "delivery", "courier", "late", "arrived", "box"),
         "returns": ("return", "exchange", "damaged", "restock", "receipt", "jacket", "size"),
         "account": ("password", "login", "reset", "locked", "verify", "username", "email"),
         "product": ("battery", "screen", "feature", "warranty", "spec", "model", "setup")},
        _BASE_TRAIN),
    Preset(
        "sentiment", "Customer sentiment",
        "Labels a review or message as positive, negative or neutral.",
        {"positive": ("love", "great", "excellent", "happy", "recommend", "fast", "perfect"),
         "negative": ("broken", "terrible", "awful", "angry", "worst", "slow", "refund"),
         "neutral": ("received", "order", "arrived", "today", "box", "standard", "information")},
        _BASE_TRAIN),
    Preset(
        "intake-router", "Intake router",
        "Sends a new request to the right queue: contracts, employment, privacy or general.",
        {"contracts": ("agreement", "clause", "signature", "terms", "vendor", "renewal", "contract"),
         "employment": ("salary", "leave", "hiring", "policy", "employee", "termination", "payroll"),
         "privacy": ("personal", "data", "consent", "delete", "access", "records", "request"),
         "general": ("question", "general", "information", "hours", "contact", "office", "update")},
        _BASE_TRAIN),
    Preset(
        "tutor-topic", "Tutor topic classifier",
        "Tags a student question with its subject so the right tutor or material is used.",
        {"maths": ("equation", "integral", "fraction", "algebra", "solve", "triangle", "prove"),
         "history": ("war", "empire", "century", "treaty", "revolution", "king", "dates"),
         "science": ("cell", "energy", "reaction", "atom", "force", "experiment", "planet"),
         "languages": ("verb", "grammar", "translate", "sentence", "vocabulary", "tense", "accent")},
        _BASE_TRAIN),
    Preset(
        "code-router", "Developer question router",
        "Routes a developer question to the stack it belongs to.",
        {"python": ("pip", "pandas", "def", "list", "decorator", "virtualenv", "import"),
         "javascript": ("npm", "promise", "react", "node", "async", "browser", "callback"),
         "sql": ("join", "index", "query", "table", "select", "postgres", "group"),
         "devops": ("docker", "kubernetes", "deploy", "pipeline", "container", "terraform", "logs")},
        _BASE_TRAIN),
    Preset(
        "recipe-tagger", "Recipe tagger",
        "Tags a recipe as dessert, dinner, breakfast or drink.",
        {"dessert": ("sugar", "cake", "chocolate", "bake", "cream", "vanilla", "sweet"),
         "dinner": ("roast", "chicken", "stew", "rice", "grill", "beef", "dinner"),
         "breakfast": ("egg", "toast", "oats", "pancake", "morning", "milk", "bacon"),
         "drink": ("juice", "shake", "tea", "coffee", "iced", "blend", "smoothie")},
        _BASE_TRAIN),
]}

_NOT_ADVICE = "Not medical advice. A triage category helps route a request; it does not diagnose or recommend treatment."
PRESETS.update({p.name: p for p in [
    Preset(
        "legal-clause-type", "Legal clause type",
        "Labels a contract clause by its type, for review routing. It does not interpret the clause.",
        {"confidentiality": ("confidential", "disclose", "nondisclosure", "secret", "information", "protect"),
         "termination": ("terminate", "notice", "breach", "cure", "expiry", "termination", "period"),
         "liability": ("liability", "damages", "cap", "indemnify", "limit", "consequential", "loss"),
         "payment": ("invoice", "payment", "fees", "late", "net", "currency", "pay")},
        _BASE_TRAIN, category="legal",
        required_inputs=("clauses from your own contracts, labelled by an expert",),
        guardrails=("Output is a routing label, not legal advice.",
                    "Do not send contract text to any provider unless the data is classified for it.")),
    Preset(
        "meeting-action-tagger", "Meeting action tagger",
        "Tags a meeting note line as an action item, a decision, a question or other.",
        {"action": ("will", "owner", "by", "follow", "send", "draft", "deadline"),
         "decision": ("agreed", "decided", "approve", "go", "final", "chosen", "settled"),
         "question": ("should", "how", "why", "could", "whether", "open", "unclear"),
         "other": ("update", "notes", "weather", "lunch", "discussed", "context", "background")},
        _BASE_TRAIN, category="productivity",
        required_inputs=("meeting note lines labelled by the people who attended",),
        guardrails=("Do not attribute an action to a named person unless the note says so.",)),
    Preset(
        "medical-intake-urgency", "Medical intake urgency (triage categories)",
        "Sorts an intake message into triage categories so a clinician reviews the most urgent first.",
        {"urgent": ("chest", "bleeding", "breathing", "unconscious", "severe", "stroke", "collapsed"),
         "soon": ("fever", "infection", "worsening", "pain", "days", "vomiting", "dizzy"),
         "routine": ("refill", "appointment", "form", "checkup", "results", "vaccine", "question"),
         "admin": ("billing", "insurance", "address", "portal", "records", "password", "copy")},
        _BASE_TRAIN, category="health",
        required_inputs=("intake messages labelled by a clinician, under your organisation's data agreement",),
        guardrails=(_NOT_ADVICE,
                    "A message labelled urgent must always go to a human at once; the model must not be the only check.",
                    "Keep patient data on this machine. Do not send it to a provider.")),
    Preset(
        "code-review-severity", "Code review severity",
        "Labels a review comment as info, warning, error or blocker.",
        {"info": ("nit", "consider", "maybe", "style", "rename", "comment", "docs"),
         "warning": ("could", "risk", "edge", "slow", "unclear", "missing", "might"),
         "error": ("bug", "wrong", "fails", "incorrect", "crash", "exception", "regression"),
         "blocker": ("security", "injection", "secret", "leak", "data", "unsafe", "corrupt")},
        _BASE_TRAIN, category="engineering",
        required_inputs=("review comments labelled by your reviewers",),
        guardrails=("A blocker label should always be read by a person before merge.",)),
    Preset(
        "email-intent", "Email intent",
        "Labels an email as request, complaint, sales, spam or other.",
        {"request": ("could", "please", "need", "send", "help", "when", "available"),
         "complaint": ("disappointed", "unacceptable", "again", "worst", "refund", "failed", "never"),
         "sales": ("offer", "discount", "partner", "demo", "pricing", "limited", "book"),
         "spam": ("winner", "click", "free", "prize", "urgent", "crypto", "guarantee"),
         "other": ("thanks", "update", "fyi", "attached", "newsletter", "meeting", "reminder")},
        _BASE_TRAIN, category="communication",
        required_inputs=("emails labelled by the mailbox owner (remove names and addresses first)",),
        guardrails=("Strip personal data before labelling and training.",)),
    Preset(
        "product-review-aspect", "Product review aspect sentiment",
        "Labels the sentiment of a review about one aspect: positive, negative, neutral or mixed.",
        {"positive": ("love", "great", "excellent", "sturdy", "fast", "beautiful", "comfortable"),
         "negative": ("broke", "flimsy", "slow", "ugly", "uncomfortable", "terrible", "noisy"),
         "neutral": ("standard", "average", "expected", "fine", "normal", "typical", "okay"),
         "mixed": ("but", "although", "however", "except", "though", "yet", "despite")},
        _BASE_TRAIN, category="reviews",
        required_inputs=("review sentences labelled per aspect (for example battery, screen, price)",),
        guardrails=("One label per aspect. Do not infer an aspect the review does not mention.",)),
]})


def _user_dir(project_root: str | Path = ".") -> Path:
    return Path(project_root) / "presets"


def _load_user_presets(project_root: str | Path = ".") -> dict[str, Preset]:
    out: dict[str, Preset] = {}
    folder = _user_dir(project_root)
    if not folder.exists():
        return out
    for path in sorted(folder.glob("*.json")):
        try:
            p = preset_from_dict(json.loads(path.read_text(encoding="utf-8")), source="user")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        out[p.name] = p
    return out


_ALLOWED_TRAIN = {"batch_size", "lr", "epochs", "ngram_max", "n_features", "weight_decay", "scheduler", "patience"}
_NAME = re.compile(r"^[a-z][a-z0-9-]{1,48}$")


def validate_preset_dict(d: dict) -> list[str]:
    """Problems with a user preset, one message each. Empty list means valid."""
    problems = []
    if not isinstance(d, dict):
        return ["the preset must be a JSON object"]
    for key in ("name", "title", "description", "labels"):
        if key not in d:
            problems.append(f"missing field {key!r}")
    name = d.get("name", "")
    if not isinstance(name, str) or not _NAME.match(name):
        problems.append(f"name {name!r} must be lowercase letters, digits and hyphens, 2-49 characters")
    labels = d.get("labels", {})
    if not isinstance(labels, dict) or len(labels) < 2:
        problems.append("labels must be an object with at least two labels")
    else:
        for lab, words in labels.items():
            if not isinstance(words, list) or not words or not all(isinstance(w, str) and w for w in words):
                problems.append(f"label {lab!r} needs a non-empty list of keyword strings")
    train = d.get("train", {})
    if not isinstance(train, dict):
        problems.append("train must be an object")
    else:
        for k in train:
            if k not in _ALLOWED_TRAIN:
                problems.append(f"train.{k} is not a trainable setting; allowed: {sorted(_ALLOWED_TRAIN)}")
            if any(h in k.lower() for h in ("secret", "key", "token", "password")):
                problems.append(f"train.{k} looks like a secret; secrets are never stored in presets")
    return problems


def preset_from_dict(d: dict, *, source: str = "user") -> Preset:
    problems = validate_preset_dict(d)
    if problems:
        raise ValueError("; ".join(problems))
    return Preset(
        name=d["name"], title=d["title"], description=d["description"],
        topics={k: tuple(v) for k, v in d["labels"].items()},
        train={**_BASE_TRAIN, **d.get("train", {})},
        category=d.get("category", "custom"),
        required_inputs=tuple(d.get("required_inputs", ("labelled examples in JSONL: id, text, label",))),
        guardrails=tuple(d.get("guardrails", ())),
        eval_suite=d.get("eval_suite", "default"),
        version=int(d.get("version", 1)),
        source=source,
    )


def _all_presets(project_root: str | Path = ".") -> dict[str, Preset]:
    merged = dict(PRESETS)
    merged.update(_load_user_presets(project_root))
    return merged


def list_presets(project_root: str | Path = ".") -> list[Preset]:
    everything = _all_presets(project_root)
    return [everything[k] for k in sorted(everything)]


def get_preset(name: str, project_root: str | Path = ".") -> Preset:
    everything = _all_presets(project_root)
    if name not in everything:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(everything)}")
    return everything[name]


def clone_preset(name: str, new_name: str, project_root: str | Path = ".") -> Path:
    """Write an editable copy of a preset as a user preset file. Refuses to overwrite."""
    src = get_preset(name, project_root)
    problems = validate_preset_dict({"name": new_name, "title": src.title, "description": src.description,
                                     "labels": {k: list(v) for k, v in src.topics.items()}})
    if problems:
        raise ValueError("; ".join(problems))
    folder = _user_dir(project_root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{new_name}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; choose another name")
    body = {"name": new_name, "title": f"{src.title} (copy)", "description": src.description,
            "category": src.category, "labels": {k: list(v) for k, v in src.topics.items()},
            "train": {}, "required_inputs": list(src.required_inputs), "guardrails": list(src.guardrails),
            "eval_suite": src.eval_suite, "version": 1}
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path


SHARE_FORMAT = "aicollege-preset/1"


def _preset_body(p: Preset) -> dict:
    base_train = {k: v for k, v in p.train.items() if _BASE_TRAIN.get(k) != v and k in _ALLOWED_TRAIN}
    return {"name": p.name, "title": p.title, "description": p.description, "category": p.category,
            "labels": {k: list(v) for k, v in p.topics.items()}, "train": base_train,
            "required_inputs": list(p.required_inputs), "guardrails": list(p.guardrails),
            "eval_suite": p.eval_suite, "version": p.version}


def _share_digest(body: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def export_preset(name: str, out: str | Path, project_root: str | Path = ".") -> Path:
    """One shareable file for a preset, built in or your own, with a checksum over its contents."""
    body = _preset_body(get_preset(name, project_root))
    path = Path(out)
    path.write_text(json.dumps({"format": SHARE_FORMAT, "preset": body, "sha256": _share_digest(body)},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def install_preset(file: str | Path, project_root: str | Path = ".") -> Path:
    """Install someone's shared preset as one of your presets. Checks the format, the checksum and every
    field; refuses a built-in name or a different preset that already has the name. Nothing is run."""
    try:
        doc = json.loads(Path(file).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{file}:{exc.lineno}: not valid JSON ({exc.msg})") from None
    if not isinstance(doc, dict) or doc.get("format") != SHARE_FORMAT or not isinstance(doc.get("preset"), dict):
        raise ValueError(f"{file} is not a shared preset (expected format {SHARE_FORMAT})")
    body = doc["preset"]
    if doc.get("sha256") != _share_digest(body):
        raise ValueError(f"{file} was changed after it was exported: its checksum doesn't match")
    problems = validate_preset_dict(body)
    if problems:
        raise ValueError("; ".join(problems))
    name = body["name"]
    if name in PRESETS:
        raise ValueError(f"{name!r} is a built-in preset name; clone it or rename the shared preset")
    folder = _user_dir(project_root)
    path = folder / f"{name}.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if _share_digest(_preset_body(preset_from_dict(current))) == _share_digest(_preset_body(preset_from_dict(body))):
            return path  # already installed, same contents
        raise FileExistsError(f"you already have a different preset named {name!r} ({path})")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def validate_file(path: str | Path) -> list[str]:
    """Per-problem messages for a preset JSON file, with line numbers where JSON reports them."""
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{p}:{exc.lineno}: {exc.msg}. Fix the JSON syntax at that line."]
    return [f"{p}: {m}" for m in validate_preset_dict(d)]


def demo_records(preset: Preset, per_label: int = 200, seed: int = 0) -> list[dict]:
    """Generated demo examples. Each label has its own keywords; some words are shared, and 8% of
    labels are flipped so that accuracy is not trivially 100%."""
    rnd = random.Random(seed)
    labels = preset.labels
    out = []
    for label in labels:
        words = preset.topics[label]
        for i in range(per_label):
            k = rnd.randint(4, 10)
            toks = [rnd.choice(words) if rnd.random() < 0.6 else rnd.choice(_COMMON) for _ in range(k)]
            lab = label if rnd.random() >= 0.08 else rnd.choice(labels)
            out.append({"id": f"{preset.name}-{label}-{i}", "text": " ".join(toks), "label": lab})
    rnd.shuffle(out)
    return out


def preset_config(name: str) -> RunConfig:
    return default_config(name=name, train=dict(get_preset(name).train))


def scaffold(name: str, directory: str | Path, per_label: int = 200) -> Path:
    """Write a folder with a demo dataset, the config, and a README. Refuses to overwrite files."""
    preset = get_preset(name)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    data = root / "data.jsonl"
    cfg = root / "config.json"
    for p in (data, cfg):
        if p.exists():
            raise FileExistsError(f"{p} already exists; choose an empty folder")
    with data.open("w", encoding="utf-8") as fh:
        for r in demo_records(preset, per_label):
            fh.write(json.dumps(r) + "\n")
    cfg.write_text(json.dumps({"name": name, "labels": preset.labels,
                               "config": preset_config(name).to_dict()}, indent=2), encoding="utf-8")
    (root / DEMO_MARKER).write_text("synthetic demo data generated by aistudio; not real labelled examples\n",
                                    encoding="utf-8")
    guard = "\n".join(f"- {g}" for g in preset.guardrails) or "- none beyond the general rules"
    needs = "\n".join(f"- {r}" for r in preset.required_inputs)
    (root / "README.md").write_text(
        f"# {preset.title}\n\n"
        "> **DEMO DATA.** `data.jsonl` is generated and synthetic. Accuracy on it is a demo number, not a\n"
        "> measure of real performance. Replace it with real labelled data before relying on a model.\n\n"
        f"{preset.description}\n\n"
        f"Category: {preset.category}. Labels: {', '.join(preset.labels)}.\n\n"
        f"## What you need for real use\n\n{needs}\n\n"
        f"## Guardrails\n\n{guard}\n\n"
        "## Run it\n\n"
        f"    python3 -m aistudio presets train {name} data.jsonl runs/{name}\n",
        encoding="utf-8")
    return root


DEMO_MARKER = ".demo-data"


def train_preset(name: str, data_path: str | Path, run_dir: str | Path, *, seed: int = 0,
                 project_root: str | Path = ".") -> dict:
    """Train a preset on a labelled file. Labels outside the preset's set are rejected, not guessed.
    Data in a scaffolded demo folder is marked, so its accuracy is reported as demo, not real."""
    import hashlib

    from aistudio.data import read_records, stratified_split
    from aistudio.train import train

    preset = get_preset(name, project_root)
    is_demo = (Path(data_path).parent / DEMO_MARKER).exists()
    recs = read_records(data_path)
    unknown = sorted({r.label for r in recs} - set(preset.labels))
    if unknown:
        raise ValueError(f"labels not in preset {name!r}: {unknown}; expected {preset.labels}")
    digest = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    splits = stratified_split(recs, val=0.15, test=0.15, seed=seed)
    result = train(preset_config(name), splits, run_dir, data_hash=digest)
    return {"status": result.status, "steps": result.steps, "best_val_loss": result.best_val_loss,
            "labels": result.labels, "data_kind": "demo" if is_demo else "user",
            "note": "accuracy on demo data is a demo number, not real performance" if is_demo else ""}


def add_commands(sub) -> None:
    pr = sub.add_parser("presets", help="specialist presets: list, scaffold, train")
    act = pr.add_subparsers(dest="action", required=True)
    act.add_parser("list").set_defaults(fn=_cmd_list)
    show = act.add_parser("show"); show.add_argument("name"); show.set_defaults(fn=_cmd_show)
    cl = act.add_parser("clone"); cl.add_argument("name"); cl.add_argument("new_name"); cl.set_defaults(fn=_cmd_clone)
    va = act.add_parser("validate"); va.add_argument("file"); va.set_defaults(fn=_cmd_validate)
    ex = act.add_parser("export", help="write one preset to a file you can share")
    ex.add_argument("name"); ex.add_argument("-o", "--out", required=True); ex.set_defaults(fn=_cmd_export)
    ins = act.add_parser("install", help="install a shared preset file")
    ins.add_argument("file"); ins.set_defaults(fn=_cmd_install)
    new = act.add_parser("new"); new.add_argument("name"); new.add_argument("directory")
    new.add_argument("--per-label", type=int, default=200); new.set_defaults(fn=_cmd_new)
    tr = act.add_parser("train"); tr.add_argument("name"); tr.add_argument("data"); tr.add_argument("run_dir")
    tr.add_argument("--seed", type=int, default=0); tr.set_defaults(fn=_cmd_train)


def _cmd_list(args) -> int:
    for p in list_presets():
        print(f"{p.name:<16} {p.title}: {', '.join(p.labels)}")
    return 0


def _cmd_show(args) -> int:
    p = get_preset(args.name)
    print(json.dumps({"name": p.name, "title": p.title, "description": p.description,
                      "labels": p.labels, "train": p.train}, indent=2))
    return 0


def _cmd_new(args) -> int:
    root = scaffold(args.name, args.directory, per_label=args.per_label)
    print(f"scaffolded {args.name} in {root}")
    return 0


def _cmd_train(args) -> int:
    print(json.dumps(train_preset(args.name, args.data, args.run_dir, seed=args.seed), indent=2, default=str))
    return 0


def _cmd_clone(args) -> int:
    try:
        path = clone_preset(args.name, args.new_name)
    except (KeyError, ValueError, FileExistsError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"cloned {args.name} to {path}; edit it, then run `presets validate {path}`")
    return 0


def _cmd_validate(args) -> int:
    problems = validate_file(args.file)
    if not problems:
        print("preset ok")
        return 0
    for p in problems:
        print(p, file=sys.stderr)
    return 2


def _cmd_export(args) -> int:
    path = export_preset(args.name, args.out)
    print(f"exported {args.name} to {path}")
    return 0


def _cmd_install(args) -> int:
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("configure", f"preset:{args.file}")
    try:
        path = install_preset(args.file)
    except (ValueError, FileExistsError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    record_action("preset.install", path.stem, {"file": str(args.file)})
    print(f"installed preset {path.stem} at {path}")
    return 0

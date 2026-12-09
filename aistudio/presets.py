"""Specialist presets: a named label set, a tuned training configuration and a starter dataset.

A preset is a starting point, not a guarantee. Each one has a generated demo dataset so the whole
path (scaffold, train, evaluate) can be run end to end. Replace the demo data with real, labelled
examples before relying on a model. Presets never send data anywhere and never touch the network.
"""
from __future__ import annotations

import json
import random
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

    @property
    def labels(self) -> list[str]:
        return sorted(self.topics)


# Shared, tuned starting point. Chosen on a validation split of a synthetic benchmark (not test data):
# batch 16, learning rate 0.05, cosine schedule, 2-gram hashed features, 2**16 features.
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


def list_presets() -> list[Preset]:
    return [PRESETS[k] for k in sorted(PRESETS)]


def get_preset(name: str) -> Preset:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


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
    (root / "README.md").write_text(
        f"# {preset.title}\n\n{preset.description}\n\n"
        f"Labels: {', '.join(preset.labels)}\n\n"
        "`data.jsonl` is a generated demo set. Replace it with real labelled examples (one JSON object\n"
        "per line with `id`, `text`, `label`). Then:\n\n"
        f"    python3 -m aistudio presets train {name} data.jsonl runs/{name}\n",
        encoding="utf-8")
    return root


def train_preset(name: str, data_path: str | Path, run_dir: str | Path, *, seed: int = 0) -> dict:
    """Train a preset on a labelled file. Labels outside the preset's set are rejected, not guessed."""
    import hashlib

    from aistudio.data import read_records, stratified_split
    from aistudio.train import train

    preset = get_preset(name)
    recs = read_records(data_path)
    unknown = sorted({r.label for r in recs} - set(preset.labels))
    if unknown:
        raise ValueError(f"labels not in preset {name!r}: {unknown}; expected {preset.labels}")
    digest = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    splits = stratified_split(recs, val=0.15, test=0.15, seed=seed)
    result = train(preset_config(name), splits, run_dir, data_hash=digest)
    return {"status": result.status, "steps": result.steps, "best_val_loss": result.best_val_loss,
            "labels": result.labels}


def add_commands(sub) -> None:
    pr = sub.add_parser("presets", help="specialist presets: list, scaffold, train")
    act = pr.add_subparsers(dest="action", required=True)
    act.add_parser("list").set_defaults(fn=_cmd_list)
    show = act.add_parser("show"); show.add_argument("name"); show.set_defaults(fn=_cmd_show)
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

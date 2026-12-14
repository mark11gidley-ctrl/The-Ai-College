"""Real-data projects: the roadmap's Phase 1 workflow in one place.

A project is a folder that holds one real task from first example to a written result:

    project.json     name, task description, the label list, goal size; data_kind is always "real"
    pool.jsonl       imported examples waiting for a label (id, text, meta)
    labeled.jsonl    append-only labels; the newest line for an id wins, so relabelling never edits a line
    skipped.txt      ids a person chose to skip
    holdout.json     the locked test ids (see below)
    experiments/     one folder per experiment: summary.json and report.md

Holdout: a record is in the test set when a stable hash of its id falls below the test share. That
rule never moves an existing record, so new labels can be added later without disturbing the locked
test set. holdout.json lists the test ids seen so far; an experiment refuses to run if any of them has
left the test set. Every experiment counts how many times the test set was looked at, because looking
often turns the test set into a second validation set.

Baselines: the result is only worth something if it beats simple alternatives on the same locked
test set. Two are always reported: the most common label, and a multinomial naive Bayes on words.
"""
from __future__ import annotations

import csv
import datetime as _dt
import email
import email.policy
import hashlib
import json
import mailbox
import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from aistudio.data.schema import MAX_TEXT_CHARS, Record
from aistudio.text import normalize, tokens

PROJECT_FILE = "project.json"
POOL = "pool.jsonl"
LABELED = "labeled.jsonl"
SKIPPED = "skipped.txt"
HOLDOUT = "holdout.json"
DEFAULT_TEST_SHARE = 0.2
DEFAULT_GOAL = 300
MIN_PER_LABEL = 5          # below this an experiment refuses: no label can be tested fairly
DEFAULT_PROFILES = ("baseline-fast", "balanced", "balanced-v2")
DEFAULT_SEEDS = (0, 1, 2)


class ProjectError(ValueError):
    """A problem the person can fix; the message says how."""


# ---- project files -------------------------------------------------------------------------------
@dataclass
class Project:
    root: Path
    name: str
    task: str
    labels: list[str]
    goal: int = DEFAULT_GOAL
    test_share: float = DEFAULT_TEST_SHARE

    @property
    def pool_path(self) -> Path:
        return self.root / POOL

    @property
    def labeled_path(self) -> Path:
        return self.root / LABELED

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "task": self.task, "labels": self.labels, "goal": self.goal,
                "test_share": self.test_share, "data_kind": "real"}


def init_project(root: str | Path, name: str, labels: Iterable[str], *, task: str = "",
                 goal: int = DEFAULT_GOAL, test_share: float = DEFAULT_TEST_SHARE) -> Project:
    root = Path(root)
    labels = [l.strip() for l in labels if l and l.strip()]
    if len(labels) < 2:
        raise ProjectError("a project needs at least two labels, e.g. --labels billing,shipping")
    if len(set(labels)) != len(labels):
        raise ProjectError("labels must be unique")
    if not 0.05 <= test_share <= 0.5:
        raise ProjectError("test share must be between 0.05 and 0.5")
    if (root / PROJECT_FILE).exists():
        raise ProjectError(f"{root} already has a project; open it instead of creating a new one")
    root.mkdir(parents=True, exist_ok=True)
    p = Project(root=root, name=name, task=task, labels=labels, goal=goal, test_share=test_share)
    meta = {**p.to_dict(), "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    (root / PROJECT_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    p.pool_path.touch()
    p.labeled_path.touch()
    return p


def open_project(root: str | Path) -> Project:
    root = Path(root)
    f = root / PROJECT_FILE
    if not f.exists():
        raise ProjectError(f"{root} is not a project; create one with `aistudio project init`")
    d = json.loads(f.read_text(encoding="utf-8"))
    return Project(root=root, name=d["name"], task=d.get("task", ""), labels=list(d["labels"]),
                   goal=int(d.get("goal", DEFAULT_GOAL)), test_share=float(d.get("test_share", DEFAULT_TEST_SHARE)))


def add_label_to_project(p: Project, label: str) -> None:
    label = label.strip()
    if not label or label in p.labels:
        raise ProjectError("the new label is empty or already exists")
    p.labels.append(label)
    f = p.root / PROJECT_FILE
    d = json.loads(f.read_text(encoding="utf-8"))
    d["labels"] = p.labels
    f.write_text(json.dumps(d, indent=2), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append_jsonl(path: Path, rows: Iterable[dict]) -> int:
    n = 0
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def pool(p: Project) -> list[dict]:
    return _read_jsonl(p.pool_path)


def labeled(p: Project) -> dict[str, dict]:
    """id -> newest label row. Rows labelled with a label later removed from the project are kept out."""
    out: dict[str, dict] = {}
    for row in _read_jsonl(p.labeled_path):
        out[row["id"]] = row
    return {k: v for k, v in out.items() if v["label"] in p.labels}


def skipped(p: Project) -> set[str]:
    f = p.root / SKIPPED
    return set(f.read_text(encoding="utf-8").split()) if f.exists() else set()


def records(p: Project) -> list[Record]:
    return [Record(text=r["text"], label=r["label"], id=r["id"], meta=dict(r.get("meta") or {}))
            for r in labeled(p).values()]


# ---- importing -----------------------------------------------------------------------------------
def _id_for(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()[:16]


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:MAX_TEXT_CHARS]


def _mail_text(msg: email.message.Message) -> str:
    subject = str(msg.get("subject") or "").strip()
    body = ""
    try:
        part = msg.get_body(preferencelist=("plain",)) if hasattr(msg, "get_body") else None
        if part is not None:
            body = part.get_content()
        elif not msg.is_multipart():
            body = msg.get_payload(decode=True).decode(msg.get_content_charset() or "utf-8", "replace")
    except (KeyError, LookupError, AttributeError, UnicodeError):
        body = ""
    # Drop quoted replies: they repeat older mail and would leak between train and test.
    body = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(">"))
    return _clean_text(f"{subject}\n\n{body}" if subject else body)


def read_mbox(path: str | Path) -> list[tuple[str, dict]]:
    """Mail exported as .mbox (Gmail Takeout, Thunderbird, Apple Mail). Subject plus plain-text body."""
    out = []
    box = mailbox.mbox(str(path), factory=lambda f: email.message_from_binary_file(f, policy=email.policy.default))
    try:
        for i, msg in enumerate(box):
            text = _mail_text(msg)
            if text:
                out.append((text, {"source": "mbox", "file": Path(path).name, "n": i}))
    finally:
        box.close()
    return out


def read_text_folder(path: str | Path, labels: list[str]) -> tuple[list[tuple[str, dict]], list[tuple[str, str, dict]]]:
    """A folder of .txt or .md files. Files inside a sub-folder named after a label are labelled with it;
    all other files go to the pool. Returns (unlabelled, labelled)."""
    root = Path(path)
    unl, lab = [], []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in {".txt", ".md"}:
            continue
        text = _clean_text(f.read_text(encoding="utf-8", errors="replace"))
        if not text:
            continue
        meta = {"source": "folder", "file": f.relative_to(root).as_posix()}
        parent = f.parent.name if f.parent != root else ""
        if parent and parent in labels:
            lab.append((text, parent, meta))
        else:
            unl.append((text, meta))
    return unl, lab


def read_lines(path: str | Path) -> list[tuple[str, dict]]:
    """One example per non-empty line."""
    return [(_clean_text(line), {"source": "lines", "file": Path(path).name, "line": n})
            for n, line in enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1)
            if line.strip()]


def read_table(path: str | Path, text_col: str, label_col: str | None) -> tuple[list[tuple[str, dict]], list[tuple[str, str, dict]]]:
    """CSV or TSV. With a label column, rows with a label go straight to the labelled set."""
    p = Path(path)
    delim = "\t" if p.suffix.lower() == ".tsv" else ","
    unl, lab = [], []
    with p.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if text_col not in (reader.fieldnames or []):
            raise ProjectError(f"{p.name}: no '{text_col}' column; choose one with --text-col")
        for n, row in enumerate(reader, start=2):
            text = _clean_text(row.get(text_col) or "")
            if not text:
                continue
            meta = {"source": "table", "file": p.name, "line": n}
            label = (row.get(label_col) or "").strip() if label_col else ""
            if label:
                lab.append((text, label, meta))
            else:
                unl.append((text, meta))
    return unl, lab


def import_examples(p: Project, source: str | Path, *, kind: str = "auto", redact_pii: bool = True,
                    text_col: str = "text", label_col: str | None = None) -> dict[str, Any]:
    """Add examples to the pool (or straight to labels when the source carries them). Personal details
    are replaced with placeholders unless redact_pii is False. Texts already in the project are skipped."""
    src = Path(source)
    if not src.exists():
        raise ProjectError(f"{src} does not exist")
    if kind == "auto":
        kind = ("folder" if src.is_dir() else "mbox" if src.suffix.lower() == ".mbox"
                else "table" if src.suffix.lower() in {".csv", ".tsv"} else "lines")
    unl: list[tuple[str, dict]] = []
    lab: list[tuple[str, str, dict]] = []
    if kind == "mbox":
        unl = read_mbox(src)
    elif kind == "folder":
        unl, lab = read_text_folder(src, p.labels)
    elif kind == "lines":
        unl = read_lines(src)
    elif kind == "table":
        unl, lab = read_table(src, text_col, label_col)
    else:
        raise ProjectError(f"unknown kind {kind!r}; use mbox, folder, lines or table")
    unknown = sorted({l for _, l, _ in lab if l not in p.labels})
    if unknown:
        raise ProjectError(f"labels not in the project: {', '.join(unknown)}. Add them with "
                           f"`aistudio project add-label` or fix the source")

    pii_counts: Counter = Counter()

    def scrub(text: str) -> str:
        if not redact_pii:
            return text
        from aistudio.data.clean import redact
        out, counts = redact([Record(text=text, label="_")])
        pii_counts.update({k: v for k, v in counts.items() if v})
        return out[0].text

    seen = {_id_for(r["text"]) for r in pool(p)} | set(labeled(p))
    new_pool, new_lab, dupes = [], [], 0
    for text, meta in unl:
        text = scrub(text)
        rid = _id_for(text)
        if rid in seen:
            dupes += 1
            continue
        seen.add(rid)
        new_pool.append({"id": rid, "text": text, "meta": meta})
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    for text, label, meta in lab:
        text = scrub(text)
        rid = _id_for(text)
        if rid in seen:
            dupes += 1
            continue
        seen.add(rid)
        new_lab.append({"id": rid, "text": text, "label": label, "meta": meta, "at": now, "by": "import"})
    _append_jsonl(p.pool_path, new_pool)
    _append_jsonl(p.labeled_path, new_lab)
    return {"kind": kind, "to_pool": len(new_pool), "labelled": len(new_lab), "duplicates_skipped": dupes,
            "pii_redacted": dict(pii_counts), "redaction": "on" if redact_pii else "off"}


# ---- labelling -----------------------------------------------------------------------------------
def to_label(p: Project, n: int = 10, *, run_dir: str | Path | None = None) -> list[dict]:
    """The next examples to label. In import order, or, given a trained run on the same labels,
    the ones that run is least sure about (they teach it the most)."""
    done = set(labeled(p)) | skipped(p)
    rows = [r for r in pool(p) if r["id"] not in done]
    if run_dir and rows:
        from aistudio.data.active import rank
        recs = [Record(text=r["text"], label="_", id=r["id"]) for r in rows]
        ranked = rank(run_dir, recs, n=n)
        by_id = {r["id"]: r for r in rows}
        return [by_id[x["id"]] for x in ranked]
    return rows[:n]


def set_label(p: Project, rid: str, label: str, *, by: str = "owner") -> dict:
    if label not in p.labels:
        raise ProjectError(f"{label!r} is not one of this project's labels: {', '.join(p.labels)}")
    row = next((r for r in pool(p) if r["id"] == rid), None) or labeled(p).get(rid)
    if row is None:
        raise ProjectError(f"no example with id {rid}")
    out = {"id": rid, "text": row["text"], "label": label, "meta": row.get("meta") or {},
           "at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "by": by}
    _append_jsonl(p.labeled_path, [out])
    return out


def skip(p: Project, rid: str) -> None:
    with (p.root / SKIPPED).open("a", encoding="utf-8") as fh:
        fh.write(rid + "\n")


def label_loop(p: Project, *, ask: Callable[[str], str] = input, say: Callable[[str], None] = print,
               limit: int = 50, run_dir: str | Path | None = None) -> int:
    """Terminal labelling: shows one example at a time. Answer with a label's number or name,
    `s` to skip, `q` to stop. Returns how many labels were saved."""
    keys = {str(i): l for i, l in enumerate(p.labels, 1)}
    menu = "  ".join(f"{i}={l}" for i, l in keys.items()) + "  s=skip  q=quit"
    saved = 0
    for row in to_label(p, limit, run_dir=run_dir):
        say("-" * 60)
        say(row["text"][:1500])
        say(menu)
        while True:
            ans = ask("> ").strip()
            if ans.lower() == "q":
                return saved
            if ans.lower() == "s":
                skip(p, row["id"])
                break
            label = keys.get(ans, ans)
            if label in p.labels:
                set_label(p, row["id"], label)
                saved += 1
                break
            say(f"not a label: {ans!r}. {menu}")
    return saved


def status(p: Project) -> dict[str, Any]:
    lab = labeled(p)
    counts = Counter(r["label"] for r in lab.values())
    per_label = {l: counts.get(l, 0) for l in p.labels}
    waiting = len([r for r in pool(p) if r["id"] not in lab and r["id"] not in skipped(p)])
    warnings = []
    for l, c in per_label.items():
        if c < MIN_PER_LABEL:
            warnings.append(f"'{l}' has {c} example(s); an experiment needs at least {MIN_PER_LABEL} per label")
    nonzero = [c for c in per_label.values() if c]
    if nonzero and max(nonzero) > 10 * min(nonzero):
        warnings.append("labels are very unbalanced (more than 10 to 1); label more of the rare ones")
    total = sum(per_label.values())
    return {"name": p.name, "task": p.task, "labelled": total, "goal": p.goal,
            "progress": round(min(1.0, total / p.goal), 3) if p.goal else 1.0,
            "per_label": per_label, "waiting_in_pool": waiting, "skipped": len(skipped(p)),
            "ready_for_experiment": not any("experiment needs" in w for w in warnings),
            "warnings": warnings}


# ---- locked holdout ------------------------------------------------------------------------------
def in_test(rid: str, share: float) -> bool:
    h = int(hashlib.sha256(f"holdout:{rid}".encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < share


def split_holdout(p: Project, recs: list[Record]) -> tuple[list[Record], list[Record], dict[str, Any]]:
    """(dev, test, info). Locks the test ids on first use and refuses if a locked id left the test set."""
    test = [r for r in recs if in_test(str(r.id), p.test_share)]
    dev = [r for r in recs if not in_test(str(r.id), p.test_share)]
    lock_file = p.root / HOLDOUT
    now_ids = {str(r.id) for r in test}
    if lock_file.exists():
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        if lock["test_share"] != p.test_share:
            raise ProjectError("the project's test share changed after the holdout was locked; set it back")
        missing = set(lock["test_ids"]) - now_ids - _relabelled_or_removed(p, lock["test_ids"])
        if missing:
            raise ProjectError(f"{len(missing)} locked test example(s) are no longer in the test set; "
                               "the holdout must not change")
        lock["test_ids"] = sorted(set(lock["test_ids"]) | now_ids)
    else:
        lock = {"test_share": p.test_share, "test_ids": sorted(now_ids), "looks": 0,
                "locked": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    lock_file.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    labels_in_test = Counter(r.label for r in test)
    info = {"test_size": len(test), "dev_size": len(dev), "looks_before": lock.get("looks", 0),
            "labels_missing_from_test": [l for l in p.labels if not labels_in_test.get(l)]}
    return dev, test, info


def _relabelled_or_removed(p: Project, ids: list[str]) -> set[str]:
    """Locked ids that no longer have a usable label (label removed from the project) are not a breach."""
    current = labeled(p)
    return {i for i in ids if i not in current}


def _count_look(p: Project) -> int:
    f = p.root / HOLDOUT
    lock = json.loads(f.read_text(encoding="utf-8"))
    lock["looks"] = int(lock.get("looks", 0)) + 1
    f.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock["looks"]


# ---- baselines -----------------------------------------------------------------------------------
class MajorityBaseline:
    def fit(self, recs: list[Record]) -> "MajorityBaseline":
        self.label = Counter(r.label for r in recs).most_common(1)[0][0]
        return self

    def predict(self, recs: list[Record]) -> list[str]:
        return [self.label] * len(recs)


class NaiveBayesBaseline:
    """Multinomial naive Bayes on words with add-one smoothing. Simple, fast, and often hard to beat
    on small datasets, which is why it is the bar a trained specialist has to clear."""

    def fit(self, recs: list[Record]) -> "NaiveBayesBaseline":
        self.labels = sorted({r.label for r in recs})
        self.counts: dict[str, Counter] = defaultdict(Counter)
        docs = Counter(r.label for r in recs)
        for r in recs:
            self.counts[r.label].update(tokens(r.text))
        self.vocab = set().union(*self.counts.values()) if self.counts else set()
        self.prior = {l: math.log(docs[l] / len(recs)) for l in self.labels}
        self.totals = {l: sum(self.counts[l].values()) for l in self.labels}
        return self

    def predict(self, recs: list[Record]) -> list[str]:
        v = len(self.vocab) or 1
        out = []
        for r in recs:
            toks = [t for t in tokens(r.text) if t in self.vocab]
            best, best_score = self.labels[0], -math.inf
            for l in self.labels:
                c, total = self.counts[l], self.totals[l]
                score = self.prior[l] + sum(math.log((c[t] + 1) / (total + v)) for t in toks)
                if score > best_score:
                    best, best_score = l, score
            out.append(best)
        return out


def _accuracy(gold: list[str], pred: list[str]) -> float:
    return round(sum(a == b for a, b in zip(gold, pred)) / len(gold), 4) if gold else 0.0


def _macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    f1s = []
    for l in labels:
        tp = sum(g == l and q == l for g, q in zip(gold, pred))
        fp = sum(g != l and q == l for g, q in zip(gold, pred))
        fn = sum(g == l and q != l for g, q in zip(gold, pred))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


# ---- experiment ----------------------------------------------------------------------------------
def experiment(p: Project, *, profiles: Iterable[str] = DEFAULT_PROFILES, seeds: Iterable[int] = DEFAULT_SEEDS,
               out_dir: str | Path | None = None, keep_best: bool = True,
               clock: Callable[[], _dt.datetime] = lambda: _dt.datetime.now(_dt.timezone.utc)) -> dict[str, Any]:
    """Check the data, lock the holdout, train each profile over several seeds (choosing on validation
    only), then score the chosen model and both baselines once on the locked test set and write a report."""
    from aistudio.data import stratified_split
    from aistudio.data.quality import quality_flags
    from aistudio.data.split import Splits
    from aistudio.eval import evaluate_run
    from aistudio.eval.advanced import paired_bootstrap
    from aistudio.eval.run import predict_labels
    from aistudio.profiles import get_profile, resolve
    from aistudio.train import train

    profiles, seeds = list(profiles), list(seeds)
    if len(seeds) < 3:
        raise ProjectError("use at least 3 seeds; single-seed differences are within noise")
    st = status(p)
    if not st["ready_for_experiment"]:
        raise ProjectError("not enough labels yet: " + "; ".join(st["warnings"]))
    recs = records(p)
    flags = quality_flags(recs)
    conflicts = [f for f in flags if "label_conflict" in f.get("flags", [])]
    if conflicts:
        raise ProjectError(f"{len(conflicts)} example(s) have the same text with different labels; "
                           "relabel them so each text has one label")
    dev, test, hold = split_holdout(p, recs)
    if len(test) < len(p.labels):
        raise ProjectError(f"the locked test set has only {len(test)} example(s); label more before testing")
    for prof in profiles:
        get_profile(prof)  # fails early on a typo

    stamp = clock().strftime("%Y%m%d-%H%M%S")
    out = Path(out_dir) if out_dir else p.root / "experiments" / stamp
    out.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256("".join(sorted(f"{r.id}{r.label}" for r in recs)).encode()).hexdigest()

    rows, best = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for prof in profiles:
            accs = []
            for seed in seeds:
                sp = stratified_split(dev, val=0.15, test=0.0, seed=seed)
                cfg = resolve(prof, {"seed": seed})
                run = Path(tmp) / f"{prof}-{seed}"
                res = train(cfg, Splits(train=sp.train, val=sp.val, test=[]), run, data_hash=f"{data_hash}:{seed}")
                val = evaluate_run(run, sp.val, use_cache=False)["metrics"]["accuracy"]
                accs.append(val)
                rows.append({"profile": prof, "seed": seed, "val_accuracy": round(val, 4), "status": res.status,
                             "steps": res.steps})
                if best is None or val > best["val"]:
                    best = {"profile": prof, "seed": seed, "val": val, "run": run}
        means = {}
        for prof in profiles:
            xs = [r["val_accuracy"] for r in rows if r["profile"] == prof]
            m = sum(xs) / len(xs)
            sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
            means[prof] = {"val_mean": round(m, 4), "val_sd": round(sd, 4)}
        chosen = max(profiles, key=lambda k: means[k]["val_mean"])
        chosen_run = max((r for r in rows if r["profile"] == chosen), key=lambda r: r["val_accuracy"])
        run_dir = Path(tmp) / f"{chosen}-{chosen_run['seed']}"

        # One look at the locked test set: the chosen model and both baselines on the same examples.
        looks = _count_look(p)
        gold = [r.label for r in test]
        model_pred = [x or "" for x in predict_labels(run_dir, test)]
        majority = MajorityBaseline().fit(dev).predict(test)
        nb = NaiveBayesBaseline().fit(dev).predict(test)
        lid = {l: i for i, l in enumerate(sorted(set(p.labels) | set(gold) | set(model_pred) | set(nb)))}
        y = np.array([lid[g] for g in gold])
        boot = paired_bootstrap(y, np.array([lid[x] for x in model_pred]), np.array([lid[x] for x in nb]))
        if keep_best:
            dest = out / "best_run"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(run_dir, dest)

    test_scores = {
        "model": {"accuracy": _accuracy(gold, model_pred), "macro_f1": _macro_f1(gold, model_pred, p.labels)},
        "naive_bayes": {"accuracy": _accuracy(gold, nb), "macro_f1": _macro_f1(gold, nb, p.labels)},
        "majority": {"accuracy": _accuracy(gold, majority), "macro_f1": _macro_f1(gold, majority, p.labels)},
    }
    beats = (test_scores["model"]["accuracy"] > test_scores["naive_bayes"]["accuracy"]
             and test_scores["model"]["accuracy"] > test_scores["majority"]["accuracy"])
    verdict = ("beats both baselines" + (" (the gain over naive Bayes is significant)" if boot["ci95"][0] > 0
                                          else " (but the gain over naive Bayes is within noise)")
               if beats else "does not beat the baselines yet: label more data or check label quality")
    summary = {
        "project": p.name, "task": p.task, "data_kind": "real", "stamp": stamp, "labels": p.labels,
        "sizes": {"labelled": len(recs), "dev": len(dev), "test": len(test)},
        "holdout": {**hold, "looks_including_this_one": looks},
        "quality_flags": dict(Counter(f for row in flags for f in row.get("flags", []))),
        "validation": {"runs": rows, "by_profile": means, "chosen_profile": chosen,
                       "chosen_seed": chosen_run["seed"]},
        "test": test_scores, "model_vs_naive_bayes": boot, "verdict": verdict,
        "best_run": str(out / "best_run") if keep_best else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_report(summary), encoding="utf-8")
    summary["report"] = str(out / "report.md")
    return summary


def render_report(s: dict[str, Any]) -> str:
    t = s["test"]
    lines = [f"# {s['project']}: experiment {s['stamp']}", "",
             f"Task: {s['task'] or '(not described)'}", "",
             f"Data: **real**, {s['sizes']['labelled']} labelled examples, {len(s['labels'])} labels "
             f"({', '.join(s['labels'])}). Locked test set: {s['sizes']['test']} examples.", "",
             f"**Result: the model {s['verdict']}.**", "",
             "## Locked test set (looked at once for this experiment)", "",
             "| | Accuracy | Macro F1 |", "|---|---|---|",
             f"| Trained model ({s['validation']['chosen_profile']}) | {t['model']['accuracy']:.1%} | {t['model']['macro_f1']:.3f} |",
             f"| Naive Bayes baseline | {t['naive_bayes']['accuracy']:.1%} | {t['naive_bayes']['macro_f1']:.3f} |",
             f"| Most-common-label baseline | {t['majority']['accuracy']:.1%} | {t['majority']['macro_f1']:.3f} |",
             "", f"Model minus naive Bayes: {s['model_vs_naive_bayes']['accuracy_diff']:+.1%}, "
                 f"95% interval {s['model_vs_naive_bayes']['ci95'][0]:+.1%} to {s['model_vs_naive_bayes']['ci95'][1]:+.1%} "
                 "(paired bootstrap on the same test examples).", "",
             "## Choosing the model (validation only)", "", "| Profile | Validation accuracy (mean ± sd over seeds) |",
             "|---|---|"]
    for prof, m in s["validation"]["by_profile"].items():
        lines.append(f"| {prof} | {m['val_mean']:.1%} ± {m['val_sd']:.1%} |")
    looks = s["holdout"]["looks_including_this_one"]
    lines += ["", "## Notes", "",
              f"- The test set has now been looked at {looks} time(s)."
              + (" Each look makes it a little less trustworthy; above about 5, label a fresh test set." if looks > 1 else ""),
              ]
    if s["holdout"]["labels_missing_from_test"]:
        lines.append(f"- No test examples yet for: {', '.join(s['holdout']['labels_missing_from_test'])}. "
                     "Label more so every label is tested.")
    if s["quality_flags"]:
        lines.append("- Data quality flags: " + ", ".join(f"{k} {v}" for k, v in sorted(s["quality_flags"].items())))
    lines.append("- Write down here what went wrong in collecting and labelling, for the next project.")
    return "\n".join(lines) + "\n"


# ---- CLI -----------------------------------------------------------------------------------------
def add_project_commands(sub) -> None:
    pr = sub.add_parser("project", help="real-data projects: import, label, and test against baselines")
    ps = pr.add_subparsers(dest="action", required=True)
    i = ps.add_parser("init", help="start a project for one real task")
    i.add_argument("dir"); i.add_argument("--name"); i.add_argument("--labels", required=True)
    i.add_argument("--task", default=""); i.add_argument("--goal", type=int, default=DEFAULT_GOAL)
    i.add_argument("--test-share", type=float, default=DEFAULT_TEST_SHARE)
    i.set_defaults(fn=_cmd_init)
    im = ps.add_parser("import", help="add examples from an .mbox, a folder, a CSV/TSV or a text file")
    im.add_argument("dir"); im.add_argument("source")
    im.add_argument("--kind", default="auto", choices=["auto", "mbox", "folder", "lines", "table"])
    im.add_argument("--text-col", default="text"); im.add_argument("--label-col")
    im.add_argument("--keep-pii", action="store_true", help="do not replace emails, phones and similar details")
    im.set_defaults(fn=_cmd_import)
    lb = ps.add_parser("label", help="label examples one at a time in the terminal")
    lb.add_argument("dir"); lb.add_argument("--limit", type=int, default=50)
    lb.add_argument("--run", help="a trained run: show the examples it is least sure about first")
    lb.set_defaults(fn=_cmd_label)
    al = ps.add_parser("add-label"); al.add_argument("dir"); al.add_argument("label"); al.set_defaults(fn=_cmd_add_label)
    s = ps.add_parser("status"); s.add_argument("dir"); s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_status)
    ex = ps.add_parser("export", help="write the labelled examples as JSONL for other commands")
    ex.add_argument("dir"); ex.add_argument("-o", "--out", required=True); ex.set_defaults(fn=_cmd_export)
    e = ps.add_parser("experiment", help="train profiles over seeds and compare with baselines on the locked test set")
    e.add_argument("dir"); e.add_argument("--profiles", nargs="+", default=list(DEFAULT_PROFILES))
    e.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    e.add_argument("--json", action="store_true"); e.set_defaults(fn=_cmd_experiment)


def _cmd_init(a) -> int:
    p = init_project(a.dir, a.name or Path(a.dir).name, a.labels.split(","), task=a.task, goal=a.goal,
                     test_share=a.test_share)
    print(f"project '{p.name}' created in {p.root} with labels: {', '.join(p.labels)}")
    print(f"next: aistudio project import {p.root} SOURCE")
    return 0


def _gate(permission: str, target: str) -> None:
    from aistudio.security.gate import gate
    gate(permission, target)


def _cmd_import(a) -> int:
    _gate("train", f"project:{a.dir}")
    res = import_examples(open_project(a.dir), a.source, kind=a.kind, redact_pii=not a.keep_pii,
                          text_col=a.text_col, label_col=a.label_col)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_label(a) -> int:
    _gate("train", f"project:{a.dir}")
    p = open_project(a.dir)
    n = label_loop(p, limit=a.limit, run_dir=a.run)
    st = status(p)
    print(f"saved {n} label(s). {st['labelled']} of {st['goal']} labelled.")
    return 0


def _cmd_add_label(a) -> int:
    add_label_to_project(open_project(a.dir), a.label)
    print(f"added label {a.label}")
    return 0


def _cmd_status(a) -> int:
    st = status(open_project(a.dir))
    if a.json:
        print(json.dumps(st, indent=2))
        return 0
    print(f"{st['name']}: {st['labelled']} of {st['goal']} labelled ({st['progress']:.0%}), "
          f"{st['waiting_in_pool']} waiting, {st['skipped']} skipped")
    for l, c in st["per_label"].items():
        print(f"  {l}: {c}")
    for w in st["warnings"]:
        print(f"warning: {w}")
    return 0


def _cmd_export(a) -> int:
    from aistudio.data.io import write_records
    n = write_records(records(open_project(a.dir)), a.out)
    print(f"wrote {n} labelled example(s) to {a.out}")
    return 0


def _cmd_experiment(a) -> int:
    _gate("train", f"project:{a.dir}")
    s = experiment(open_project(a.dir), profiles=a.profiles, seeds=a.seeds)
    if a.json:
        print(json.dumps(s, indent=2))
        return 0
    t = s["test"]
    print(f"chosen on validation: {s['validation']['chosen_profile']}")
    print(f"locked test set ({s['sizes']['test']} examples): model {t['model']['accuracy']:.1%}, "
          f"naive Bayes {t['naive_bayes']['accuracy']:.1%}, most common label {t['majority']['accuracy']:.1%}")
    print(f"result: the model {s['verdict']}")
    print(f"report: {s['report']}")
    return 0

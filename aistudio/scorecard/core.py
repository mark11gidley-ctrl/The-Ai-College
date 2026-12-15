"""The scorecard: small models, a routed team and a big model, scored side by side on the same test set.

This is the results sheet for the small-versus-big experiment in "Making small AIs match big ones". A
scorecard locks one labelled test set, then each contestant is scored on exactly those questions, one at a
time, as the steps of the experiment come along:

  - a text run in the project (a small specialist, or a baseline such as naive Bayes);
  - a model in the Ollama app on this computer, sorting each question into the test set's labels (the big
    model to beat), optionally with a fair prompt that shows a couple of examples of each label;
  - the router's team, which also gives "the big model alone" and "the specialists alone" for free.

The report puts them side by side: macro-F1 and accuracy with a 95% range from 1,000 resamples of the test
set, each label's F1, size, questions per second and memory, and a plain verdict on whether the small setup
matched the big one.

A scorecard is kept in `<project>/.aistudio/scorecards/NAME.json`. It holds the test set's fingerprint and
its answers (the labels), never the questions themselves, so a test set of private mail stays in its own
file. Each contestant's answers are saved as it goes, so a slow big model can stop and carry on later.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

FORMAT = "aicollege-scorecard/1"
FOLDER = Path(".aistudio") / "scorecards"
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
MAX_LABEL = 60
CHUNK = 20
RESAMPLES = 1000
MIN_QUESTIONS = 10

ROLES = ("small", "big", "team")


class ScorecardError(ValueError):
    """A user-fixable problem with a scorecard, a test set or a contestant."""
    pass


# ---- the scorecard file -------------------------------------------------------------------------
def path_for(root: str | Path, name: str) -> Path:
    if not NAME.match(name or ""):
        raise ScorecardError("a scorecard name uses lower-case letters, digits, - and _ (up to 40)")
    return Path(root) / FOLDER / f"{name}.json"


def load(root: str | Path, name: str) -> dict:
    p = path_for(root, name)
    if not p.exists():
        raise ScorecardError(f"there is no scorecard called {name}; start one with `aistudio scorecard new`")
    try:
        card = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScorecardError(f"{p} is not valid JSON") from exc
    if not isinstance(card, dict) or card.get("format") != FORMAT:
        raise ScorecardError(f"{p} is not a scorecard this version understands (expected {FORMAT})")
    return card


def save(root: str | Path, card: dict) -> Path:
    p = path_for(root, card["name"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def names(root: str | Path = ".") -> list[str]:
    folder = Path(root) / FOLDER
    return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []


def read_test(path: str | Path) -> list[dict]:
    """Labelled questions from a JSONL file with `text` and `label`, in file order."""
    p = Path(path)
    if not p.exists():
        raise ScorecardError(f"{path} doesn't exist")
    rows = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScorecardError(f"{path} line {i} isn't valid JSON") from exc
        if not isinstance(r, dict) or not str(r.get("text", "")).strip() or not str(r.get("label", "")).strip():
            raise ScorecardError(f"{path} line {i} needs a text and a label")
        rows.append({"text": str(r["text"]), "label": str(r["label"])})
    if len(rows) < MIN_QUESTIONS:
        raise ScorecardError(f"{path} has {len(rows)} labelled questions; a fair score needs at least "
                             f"{MIN_QUESTIONS}")
    return rows


def fingerprint(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r["text"], r["label"]], ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _at(root: str | Path, path: str | Path) -> Path:
    """A file named relative to the project, or an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def new(root: str | Path, name: str, test_file: str | Path, *, margin: float = 1.0, speed_goal: float = 10.0,
        note: str = "") -> dict:
    """Start a scorecard and lock its test set. Every contestant is then scored on exactly these questions."""
    p = path_for(root, name)
    if p.exists():
        raise ScorecardError(f"there is already a scorecard called {name}; pick another name or remove it")
    if not 0 <= float(margin) <= 20:
        raise ScorecardError("the margin is in macro-F1 points, between 0 and 20")
    if not 1 <= float(speed_goal) <= 10000:
        raise ScorecardError("the speed goal is how many times faster, between 1 and 10000")
    rows = read_test(_at(root, test_file))
    gold = [r["label"] for r in rows]
    card = {"format": FORMAT, "name": name, "created": _now(), "note": note.strip()[:300],
            "test_set": {"file": str(test_file), "fingerprint": fingerprint(rows), "questions": len(rows),
                         "labels": sorted(set(gold))},
            "gold": gold, "margin_points": float(margin), "speed_goal": float(speed_goal),
            "reference": None, "contestants": []}
    save(root, card)
    return card


def _check_test(root: str | Path, card: dict, test_file: str | Path) -> list[dict]:
    rows = read_test(_at(root, test_file))
    if fingerprint(rows) != card["test_set"]["fingerprint"]:
        raise ScorecardError(f"{test_file} is not the test set this scorecard was started with "
                             f"({card['test_set']['file']}, {card['test_set']['questions']} questions); "
                             "every contestant must be scored on the same questions")
    return rows


def _find(card: dict, label: str) -> dict | None:
    return next((c for c in card["contestants"] if c["label"] == label), None)


def _clean_label(label: str) -> str:
    label = " ".join(str(label or "").split())
    if not label:
        raise ScorecardError("give the contestant a name with --as, such as \"Small transformer, teacher labels\"")
    if len(label) > MAX_LABEL:
        raise ScorecardError(f"keep a contestant's name under {MAX_LABEL} characters")
    return label


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def overlap(rows: list[dict], train_file: str | Path) -> int:
    """How many test questions also appear, word for word, in a training file (JSONL with a `text` field)."""
    if not Path(train_file).exists():
        raise ScorecardError(f"{train_file} doesn't exist")
    seen = set()
    for line in Path(train_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScorecardError(f"{train_file} has a line that isn't valid JSON") from exc
        if isinstance(r, dict) and str(r.get("text", "")).strip():
            seen.add(_normal(str(r["text"])))
    return sum(_normal(r["text"]) in seen for r in rows)


def _start_entry(card: dict, label: str, kind: str, role: str, source: str, *, step: int | None, note: str,
                 resume: bool, replace: bool) -> tuple[dict, bool]:
    """The contestant's entry, new or carried on. Returns (entry, resumed)."""
    old = _find(card, label)
    if old is not None:
        if resume and not old.get("complete") and old["kind"] == kind and old["source"] == source:
            return old, True
        if resume and old.get("complete"):
            raise ScorecardError(f"{label} is already fully scored; use --replace to score it again")
        if resume:
            raise ScorecardError(f"{label} was scored from a different model ({old['source']}); use --replace")
        if not replace:
            raise ScorecardError(f"{label} is already on this scorecard; use --resume to carry on or --replace "
                                 "to score it again")
        drop = {label} | {c["label"] for c in card["contestants"] if c.get("derived_from") == label}
        card["contestants"] = [c for c in card["contestants"] if c["label"] not in drop]
        if card.get("reference") in drop:
            card["reference"] = None
    if step is not None and not 0 <= int(step) <= 99:
        raise ScorecardError("the step is a number from 0 to 99")
    n = card["test_set"]["questions"]
    entry = {"label": label, "kind": kind, "role": role, "source": source,
             "step": None if step is None else int(step), "note": note.strip()[:300],
             "predictions": [None] * n, "done": 0, "complete": False, "seconds": 0.0, "speed_note": None,
             "size_bytes": None, "parameters": None, "memory_bytes": None, "fallback_share": None,
             "overlap_with_training": None, "labels_known": None, "scored_at": None}
    card["contestants"].append(entry)
    return entry, False


def _finish(root, card: dict, entry: dict, train_file, rows: list[dict]) -> None:
    entry["complete"] = entry["done"] >= len(rows)
    entry["scored_at"] = _now()
    if train_file:
        entry["overlap_with_training"] = overlap(rows, _at(root, train_file))
    save(root, card)


# ---- contestants ------------------------------------------------------------------------------------
def _run_facts(root: Path, run: str) -> dict:
    from aistudio.security.model_io import load_model_arrays, model_file
    full = root / run
    facts: dict[str, Any] = {"size_bytes": model_file(full).stat().st_size}
    try:
        facts["parameters"] = int(sum(int(np.asarray(a).size) for a in load_model_arrays(full).values()))
    except Exception:  # noqa: BLE001 - an encrypted run without its key still gets scored without a count
        facts["parameters"] = None
    # Loaded into memory, a small run takes about the size of its weights.
    facts["memory_bytes"] = facts["size_bytes"]
    return facts


def add_run(root: str | Path, name: str, test_file: str | Path, run: str, *, label: str, step: int | None = None,
            note: str = "", train_file: str | Path | None = None, replace: bool = False) -> dict:
    """Score a trained text run in the project on the locked test set."""
    from aistudio.data.schema import Record
    from aistudio.eval.run import predict_probs
    from aistudio.router.core import RouterError, check_run, run_labels
    root = Path(root)
    card = load(root, name)
    rows = _check_test(root, card, test_file)
    label = _clean_label(label)
    try:
        rel = check_run(root, run)
    except RouterError as exc:
        raise ScorecardError(str(exc)) from None
    entry, _ = _start_entry(card, label, "run", "small", rel, step=step, note=note, resume=False, replace=replace)
    recs = [Record(text=r["text"], label="_", id=str(i)) for i, r in enumerate(rows)]
    t0 = time.perf_counter()
    probs, labels = predict_probs(root / rel, recs)
    secs = time.perf_counter() - t0
    probs = np.asarray(probs)
    entry["predictions"] = [labels[int(j)] for j in probs.argmax(axis=1)]
    entry["done"] = len(rows)
    entry["seconds"] = round(secs, 4)
    entry.update(_run_facts(root, rel))
    known = set(run_labels(root, rel))
    entry["labels_known"] = sum(lab in known for lab in card["test_set"]["labels"])
    _finish(root, card, entry, train_file, rows)
    return summary(entry, card)


def examples_guide(examples_file: str | Path, labels: list[str], per_label: int = 2) -> dict[str, str]:
    """A short guide for each label made of example questions, for a fair prompt to the big model. The
    examples come from a training file, never from the test set."""
    if not Path(examples_file).exists():
        raise ScorecardError(f"{examples_file} doesn't exist")
    want = set(labels)
    picked: dict[str, list[str]] = {}
    for line in Path(examples_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScorecardError(f"{examples_file} has a line that isn't valid JSON") from exc
        lab, text = str(r.get("label", "")), " ".join(str(r.get("text", "")).split())
        if lab in want and text and len(picked.setdefault(lab, [])) < per_label:
            picked[lab].append(text[:120].replace('"', "'"))
    return {lab: "for example " + "; ".join(f'"{t}"' for t in ts) for lab, ts in picked.items() if ts}


def add_ollama(root: str | Path, name: str, test_file: str | Path, model: str, *, label: str,
               step: int | None = None, note: str = "", votes: int = 1, examples_file: str | Path | None = None,
               per_label: int = 2, train_file: str | Path | None = None, resume: bool = False,
               replace: bool = False, client=None, limit: int | None = None,
               progress: Callable[[int, int], None] | None = None) -> dict:
    """Have a model in Ollama sort every test question into the test set's labels, with the same prompt as
    `distill label`. Answers are saved every few questions, so `resume` carries on after a stop."""
    from aistudio.chat.ollama import MODEL_NAME, Ollama
    from aistudio.distill import label_one, ollama_teacher
    root = Path(root)
    card = load(root, name)
    rows = _check_test(root, card, test_file)
    label = _clean_label(label)
    if not MODEL_NAME.match(model or ""):
        raise ScorecardError(f"{model!r} is not a valid Ollama model name")
    if not 1 <= int(votes) <= 9:
        raise ScorecardError("votes must be between 1 and 9")
    labels = card["test_set"]["labels"]
    guide = examples_guide(_at(root, examples_file), labels, per_label) if examples_file else None
    if examples_file and overlap(rows, _at(root, examples_file)):
        raise ScorecardError(f"{examples_file} shares questions with the test set; take the examples from the "
                             "training questions only")
    client = client or Ollama()
    if model not in client.models():  # raises OllamaError when Ollama isn't running
        raise ScorecardError(f"{model} is not one of the models in Ollama; pull it with `ollama pull {model}`")
    entry, resumed = _start_entry(card, label, "ollama", "big", model, step=step, note=note, resume=resume,
                                  replace=replace)
    entry["prompt"] = {"votes": int(votes), "examples_per_label": per_label if guide else 0}
    entry["size_bytes"] = client.model_size(model)
    entry["labels_known"] = len(labels)
    save(root, card)
    ask = ollama_teacher(model, votes=int(votes), client=client)
    stop = len(rows) if limit is None else min(len(rows), entry["done"] + int(limit))
    while entry["done"] < stop:
        end = min(stop, entry["done"] + CHUNK)
        t0 = time.perf_counter()
        for i in range(entry["done"], end):
            entry["predictions"][i] = label_one(rows[i]["text"], labels, ask, votes=int(votes), guide=guide)["label"]
        entry["seconds"] = round(entry["seconds"] + time.perf_counter() - t0, 4)
        entry["done"] = end
        if entry["memory_bytes"] is None:
            entry["memory_bytes"] = client.memory_in_use(model)
        save(root, card)
        if progress:
            progress(entry["done"], len(rows))
    _finish(root, card, entry, train_file, rows)
    out = summary(entry, card)
    out["resumed"] = resumed
    return out


def add_router(root: str | Path, name: str, test_file: str | Path, *, label: str, step: int | None = None,
               note: str = "", parts: bool = True, train_file: str | Path | None = None, resume: bool = False,
               replace: bool = False, client=None, limit: int | None = None,
               progress: Callable[[int, int], None] | None = None) -> dict:
    """Score the router's team (see docs/router.md). With `parts` and a fallback model, the fallback is asked
    about every question once, as `router eval --sweep` does, and two more contestants are added for free:
    the big model alone and the specialists alone. Their speeds are then estimates from per-question times."""
    from aistudio.router.core import Router
    root = Path(root)
    card = load(root, name)
    rows = _check_test(root, card, test_file)
    label = _clean_label(label)
    router = Router.from_project(root, client=client)
    fb = router.cfg.get("fallback")
    parts = bool(parts and fb)
    source = "router" + (f" with fallback {fb['ollama']}" if fb else " without a fallback")
    entry, resumed = _start_entry(card, label, "router", "team", source, step=step, note=note, resume=resume,
                                  replace=replace)
    entry.setdefault("parts", {"specialists": [None] * len(rows), "fallback": [None] * len(rows),
                               "used_fallback": [False] * len(rows), "specialists_seconds": 0.0,
                               "fallback_seconds": 0.0, "asked_everything": parts})
    if entry["parts"]["asked_everything"] != parts:
        raise ScorecardError("the router's fallback changed since this was started; use --replace")
    p = entry["parts"]
    entry["labels_known"] = sum(lab in set(router.all_labels()) for lab in card["test_set"]["labels"])
    entry["size_bytes"] = _team_size(root, router.cfg)
    save(root, card)
    stop = len(rows) if limit is None else min(len(rows), entry["done"] + int(limit))
    while entry["done"] < stop:
        end = min(stop, entry["done"] + CHUNK)
        t0 = time.perf_counter()
        got = router.route_many([r["text"] for r in rows[entry["done"]:end]], keep_fallback_label=parts)
        chunk = time.perf_counter() - t0
        each = sum(g["seconds"] for g in got)
        overhead = max(0.0, chunk - each)  # picking a specialist and the specialists' batched scoring
        for i, g in zip(range(entry["done"], end), got):
            entry["predictions"][i] = g["answer"] if g["kind"] == "label" else None
            p["specialists"][i] = g.get("specialist_guess")
            p["fallback"][i] = g.get("fallback_label") if parts else None
            p["used_fallback"][i] = bool(g["used_fallback"])
        if parts:
            # The fallback was asked about every question, so the team's own time counts it only where the team
            # actually used its answer.
            entry["seconds"] += overhead + sum(g["seconds"] for g in got if g["used_fallback"]
                                               or g["kind"] != "label" or g.get("specialist_guess") is None)
            p["fallback_seconds"] += each
            p["specialists_seconds"] += overhead
        else:
            entry["seconds"] += chunk
        entry["seconds"] = round(entry["seconds"], 4)
        entry["done"] = end
        save(root, card)
        if progress:
            progress(entry["done"], len(rows))
    entry["fallback_share"] = round(sum(p["used_fallback"][:entry["done"]]) / max(entry["done"], 1), 4)
    if parts:
        entry["speed_note"] = "estimated: the big model was also asked about every question for the comparison"
    _finish(root, card, entry, train_file, rows)
    if entry["complete"] and parts:
        _add_parts(card, entry, fb["ollama"], router, root)
        save(root, card)
    out = summary(entry, card)
    out["resumed"] = resumed
    return out


def _team_size(root: Path, cfg: dict) -> int | None:
    from aistudio.security.model_io import model_file
    total = 0
    runs = [s["run"] for s in cfg["specialists"] if "run" in s] + ([cfg["gate"]["run"]] if cfg.get("gate") else [])
    for run in runs:
        try:
            total += model_file(root / run).stat().st_size
        except FileNotFoundError:
            return None
    return total or None


def _add_parts(card: dict, team: dict, fallback_model: str, router, root: Path) -> None:
    p = team["parts"]
    n = len(card["gold"])
    base = {"step": team["step"], "note": "", "done": n, "complete": True, "derived_from": team["label"],
            "fallback_share": None, "overlap_with_training": team["overlap_with_training"],
            "scored_at": team["scored_at"], "labels_known": team["labels_known"],
            "speed_note": "estimated from per-question times during the team's run"}
    size = memory = None
    try:
        size = router.client().model_size(fallback_model)
        memory = router.client().memory_in_use(fallback_model)
    except Exception:  # noqa: BLE001 - sizes are nice to have; Ollama may have gone away
        pass
    for suffix, role, preds, secs, sz, mem in (
            ("big model alone", "big", p["fallback"], p["fallback_seconds"], size, memory),
            ("specialists alone", "small", p["specialists"], p["specialists_seconds"], team["size_bytes"],
             team["size_bytes"])):
        lab = f"{team['label']}: {suffix}"[:MAX_LABEL + 30]
        card["contestants"] = [c for c in card["contestants"] if c["label"] != lab]
        card["contestants"].append({**base, "label": lab, "kind": "derived", "role": role,
                                    "source": fallback_model if role == "big" else "the router's specialists",
                                    "predictions": list(preds), "seconds": round(secs, 4), "size_bytes": sz,
                                    "parameters": None, "memory_bytes": mem})


def remove(root: str | Path, name: str, label: str) -> dict:
    card = load(root, name)
    if _find(card, label) is None:
        raise ScorecardError(f"no contestant called {label!r} on {name}")
    card["contestants"] = [c for c in card["contestants"] if c["label"] != label]
    if card.get("reference") == label:
        card["reference"] = None
    save(root, card)
    return {"removed": label, "left": [c["label"] for c in card["contestants"]]}


def set_reference(root: str | Path, name: str, label: str) -> dict:
    """Name the contestant the others must match: the big model."""
    card = load(root, name)
    if _find(card, label) is None:
        raise ScorecardError(f"no contestant called {label!r} on {name}")
    card["reference"] = label
    save(root, card)
    return {"reference": label}


def summary(entry: dict, card: dict) -> dict:
    n = len(card["gold"])
    out = {"label": entry["label"], "kind": entry["kind"], "source": entry["source"],
           "scored": f"{entry['done']} of {n}", "complete": entry["complete"]}
    if entry["complete"]:
        m = point_scores(card["gold"], entry["predictions"])
        out.update(m)
    if entry.get("overlap_with_training"):
        out["warning"] = (f"{entry['overlap_with_training']} test questions are also in the training file; "
                          "its score will look better than it is")
    return out


# ---- scoring ------------------------------------------------------------------------------------
def _encode(gold: list[str], pred: list[str | None]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Gold and predicted label ids. A missing answer, or a label outside the test set, gets id k (always wrong)."""
    labels = sorted(set(gold))
    lid = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    return (np.array([lid[g] for g in gold], dtype=np.int64),
            np.array([lid.get(p, k) if p is not None else k for p in pred], dtype=np.int64), labels)


def _macro_f1_ids(g: np.ndarray, p: np.ndarray, k: int) -> float:
    """Mean F1 over the labels present in g, the same definition `router eval` uses."""
    gold_n = np.bincount(g, minlength=k)
    pred_n = np.bincount(p, minlength=k + 1)[:k]
    tp = np.bincount(g[p == g], minlength=k)
    present = gold_n > 0
    f1 = 2 * tp[present] / (gold_n[present] + pred_n[present])
    return float(f1.mean())


def point_scores(gold: list[str], pred: list[str | None]) -> dict:
    g, p, labels = _encode(gold, pred)
    return {"accuracy": round(float((g == p).mean()), 4), "macro_f1": round(_macro_f1_ids(g, p, len(labels)), 4)}


def per_label(gold: list[str], pred: list[str | None]) -> dict[str, dict]:
    g, p, labels = _encode(gold, pred)
    out = {}
    for i, lab in enumerate(labels):
        tp = int(((g == i) & (p == i)).sum())
        n_pred, n_gold = int((p == i).sum()), int((g == i).sum())
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_gold if n_gold else 0.0
        f1 = 2 * tp / (n_pred + n_gold) if (n_pred + n_gold) else 0.0
        out[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": n_gold}
    return out


def bootstrap(gold: list[str], preds: dict[str, list], resamples: int = RESAMPLES, seed: int = 0) -> dict:
    """Macro-F1 for each contestant on `resamples` resamples of the test set. Every contestant is scored on
    the same resamples, so differences between them are paired."""
    g, _, labels = _encode(gold, gold)
    k = len(labels)
    enc = {name: _encode(gold, pr)[1] for name, pr in preds.items()}
    rng = np.random.default_rng(seed)
    out = {name: np.empty(resamples) for name in preds}
    n = len(g)
    for r in range(resamples):
        idx = rng.integers(0, n, n)
        gi = g[idx]
        for name, p in enc.items():
            out[name][r] = _macro_f1_ids(gi, p[idx], k)
    return out


def _range(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def _status(lo_pts: float, diff_pts: float, margin: float) -> str:
    if lo_pts > 0:
        return "beat"
    if lo_pts >= -margin:
        return "matched"
    if diff_pts >= -margin:
        return "close"
    return "behind"


STATUS_WORDS = {"beat": "beat it", "matched": "matched it", "close": "close, not proven",
                "behind": "behind", "reference": "the model to match"}


def _times(x: float) -> float:
    return round(x, 1) if x < 10 else float(round(x))


def _qps(c: dict) -> float | None:
    return round(c["done"] / c["seconds"], 2) if c.get("seconds") else None


def build(root: str | Path, name: str, *, resamples: int = RESAMPLES, seed: int = 0) -> dict:
    """The side-by-side report: every fully scored contestant on the same test set, with a verdict."""
    card = load(root, name)
    return report(card, resamples=resamples, seed=seed)


def report(card: dict, *, resamples: int = RESAMPLES, seed: int = 0) -> dict:
    if not 50 <= int(resamples) <= 20000:
        raise ScorecardError("resamples must be between 50 and 20000")
    gold = card["gold"]
    n = len(gold)
    margin = card["margin_points"]
    done = [c for c in card["contestants"] if c["complete"]]
    waiting = [{"label": c["label"], "scored": f"{c['done']} of {n}"} for c in card["contestants"]
               if not c["complete"]]
    samples = bootstrap(gold, {c["label"]: c["predictions"] for c in done}, resamples, seed) if done else {}
    ref_label = card.get("reference")
    if ref_label is None:
        bigs = [c["label"] for c in done if c["role"] == "big"]
        ref_label = bigs[0] if len(bigs) == 1 else None
    ref = next((c for c in done if c["label"] == ref_label), None)
    rows = []
    for c in done:
        pts = point_scores(gold, c["predictions"])
        lo, hi = _range(samples[c["label"]])
        row = {"label": c["label"], "step": c["step"], "kind": c["kind"], "role": c["role"], "source": c["source"],
               "macro_f1": pts["macro_f1"], "macro_f1_range": [round(lo, 4), round(hi, 4)],
               "accuracy": pts["accuracy"], "questions_per_second": _qps(c), "speed_note": c.get("speed_note"),
               "size_bytes": c.get("size_bytes"), "parameters": c.get("parameters"),
               "memory_bytes": c.get("memory_bytes"), "fallback_share": c.get("fallback_share"),
               "no_answer": sum(p is None for p in c["predictions"]),
               "labels_known": c.get("labels_known"), "overlap_with_training": c.get("overlap_with_training")}
        if ref is not None and c is not ref:
            diff = samples[c["label"]] - samples[ref["label"]]
            d_lo, d_hi = _range(diff)
            d_pts = (pts["macro_f1"] - point_scores(gold, ref["predictions"])["macro_f1"]) * 100
            row["vs_reference"] = {"points": round(d_pts, 2), "range_points": [round(d_lo * 100, 2),
                                                                               round(d_hi * 100, 2)],
                                   "status": _status(d_lo * 100, d_pts, margin)}
            q, rq = _qps(c), _qps(ref)
            row["vs_reference"]["times_faster"] = _times(q / rq) if q and rq else None
        elif c is ref:
            row["vs_reference"] = {"status": "reference"}
        rows.append(row)
    rows.sort(key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0))
    labels = card["test_set"]["labels"]
    by_label = {c["label"]: per_label(gold, c["predictions"]) for c in done}
    out = {"scorecard": card["name"], "note": card.get("note", ""),
           "test_set": {k: card["test_set"][k] for k in ("file", "questions")} | {"labels": len(labels)},
           "margin_points": margin, "speed_goal": card["speed_goal"], "resamples": resamples,
           "reference": ref["label"] if ref else None, "contestants": rows, "not_finished": waiting,
           "per_label_f1": {lab: {c: by_label[c][lab]["f1"] for c in by_label} for lab in labels},
           "support": {lab: int(sum(g == lab for g in gold)) for lab in labels}}
    out["verdict"] = verdict(out)
    out["warnings"] = _warnings(out)
    if ref is not None:
        out["biggest_gaps"] = _gaps(out, rows, ref["label"])
    return out


def _best(rows: list[dict], roles: tuple[str, ...]) -> dict | None:
    cands = [r for r in rows if r["role"] in roles and "points" in r.get("vs_reference", {})]
    return max(cands, key=lambda r: (r["vs_reference"]["range_points"][0], r["macro_f1"])) if cands else None


def _points(x: float) -> str:
    return f"{x:g} point" + ("" if x == 1 else "s")


def _fmt_pts(x: float) -> str:
    return f"{x:+.1f}"


def verdict(rep: dict) -> dict:
    """A plain answer to "did the small setup match the big one?" and the facts behind it."""
    rows = rep["contestants"]
    margin = rep["margin_points"]
    if not rows:
        return {"answer": "not yet", "text": "Nothing is scored yet."}
    if rep["reference"] is None:
        return {"answer": "not yet", "text": "Name the big model to match with `aistudio scorecard reference`."}
    ref = rep["reference"]
    small = _best(rows, ("small",))
    team = _best(rows, ("team",))
    if small is None and team is None:
        return {"answer": "not yet", "text": f"Score a small model or the router's team against {ref}."}

    def facts(r):
        v = r["vs_reference"]
        lo, hi = v["range_points"]
        speed = (f", and answered {v['times_faster']:g} times as fast" if v.get("times_faster") else "")
        return (f"{r['label']} scored {_fmt_pts(v['points'])} points of macro-F1 against {ref} "
                f"(95% range {_fmt_pts(lo)} to {_fmt_pts(hi)}){speed}")

    def speed_goal(r):
        tf = r["vs_reference"].get("times_faster")
        if tf is None:
            return None
        return tf >= rep["speed_goal"]

    if small and small["vs_reference"]["status"] in ("beat", "matched"):
        word = "beat" if small["vs_reference"]["status"] == "beat" else "matched"
        text = f"Yes. A small model {word} the big one: {facts(small)}."
        goal = speed_goal(small)
        if goal is False:
            text += f" It missed the goal of being {rep['speed_goal']:g} times faster."
        return {"answer": "yes", "best": small["label"], "met_speed_goal": goal, "text": text}
    if team and team["vs_reference"]["status"] in ("beat", "matched"):
        share = team.get("fallback_share")
        sent = f", sending {share * 100:.0f}% of questions to the big model" if share is not None else ""
        text = f"Yes, as a team. {facts(team)}{sent}."
        if small:
            text += f" No small model matched it alone; the closest was {small['label']}."
        return {"answer": "yes, as a team", "best": team["label"], "met_speed_goal": speed_goal(team),
                "text": text}
    best = max((r for r in (small, team) if r), key=lambda r: r["vs_reference"]["points"])
    if best["vs_reference"]["status"] == "close":
        return {"answer": "not proven", "best": best["label"], "met_speed_goal": speed_goal(best),
                "text": f"Not proven yet. {facts(best)}. That is within {_points(margin)}, but the range "
                        "says it could be further behind; more test questions would settle it."}
    return {"answer": "no", "best": best["label"], "met_speed_goal": speed_goal(best),
            "text": f"No. The closest was {facts(best)}."}


def _warnings(rep: dict) -> list[str]:
    out = []
    labels = rep["test_set"]["labels"]
    for r in rep["contestants"]:
        if r.get("overlap_with_training"):
            out.append(f"{r['label']}: {r['overlap_with_training']} test questions are also in its training file, "
                       "so its score is too kind.")
        if r.get("labels_known") is not None and r["labels_known"] < labels:
            out.append(f"{r['label']} knows {r['labels_known']} of the test set's {labels} labels.")
        if r["no_answer"]:
            out.append(f"{r['label']} gave no clear answer to {r['no_answer']} questions; they count as wrong.")
    if rep["test_set"]["questions"] < 300:
        out.append(f"The test set has {rep['test_set']['questions']} questions; ranges are wide below a few hundred.")
    return out


def _gaps(rep: dict, rows: list[dict], ref: str, k: int = 8) -> dict:
    """The labels where the best small setup trails the big model most."""
    best = _best(rows, ("small",)) or _best(rows, ("team",))
    if best is None:
        return {}
    per = rep["per_label_f1"]
    gaps = sorted(((per[lab][best["label"]] - per[lab][ref], lab) for lab in per))
    return {"contestant": best["label"],
            "labels": [{"label": lab, "f1": per[lab][best["label"]], "reference_f1": per[lab][ref],
                        "gap_points": round(d * 100, 1)} for d, lab in gaps[:k] if d < 0]}

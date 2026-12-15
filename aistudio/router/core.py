"""The router: one entry point for a team of specialists.

Each question goes to the specialist that fits it best. A specialist that is sure answers; when it isn't,
or when no specialist fits, the question goes to a bigger "fallback" model in the Ollama app on this
computer. This is the "small model with big-model backup" setup from the small-versus-big experiment.

How a specialist is picked:
  - with a gate (a small classifier whose labels are the specialists' names), the gate picks;
  - with one specialist, it is used for everything;
  - otherwise each text specialist scores the question, and the most confident one wins. Confidence is
    measured above chance, so a specialist with 2 labels doesn't beat one with 77 just by having fewer.

The team is kept in `<project>/.aistudio/router.json`:

    {"format": "aicollege-router/1",
     "specialists": [{"name": "banking", "run": "runs/banking", "min_confidence": 0.6, "about": "..."},
                     {"name": "helpdesk", "ollama": "helpdesk:latest", "about": "..."}],
     "gate": {"run": "runs/router-gate", "min_confidence": 0.5},
     "fallback": {"ollama": "qwen2.5:32b", "votes": 1}}

Text specialists are runs in the project (trained here or installed from the library). Chat specialists
and the fallback are Ollama models; the Ollama client only talks to this computer, so no question leaves it.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "aicollege-router/1"
CONFIG = Path(".aistudio") / "router.json"
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
MAX_TEXT = 8000
SWEEP = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


class RouterError(ValueError):
    """A user-fixable problem with the router's setup or a question."""
    pass


# ---- the team file ------------------------------------------------------------------------------
def empty() -> dict:
    return {"format": FORMAT, "specialists": [], "gate": None, "fallback": None}


def config_path(root: str | Path = ".") -> Path:
    return Path(root) / CONFIG


def load(root: str | Path = ".") -> dict:
    p = config_path(root)
    if not p.exists():
        return empty()
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RouterError(f"{p} is not valid JSON; fix it or delete it to start again") from exc
    if not isinstance(cfg, dict) or cfg.get("format") != FORMAT:
        raise RouterError(f"{p} is not a router file this version understands (expected {FORMAT})")
    for k, v in empty().items():
        cfg.setdefault(k, v)
    return cfg


def save(root: str | Path, cfg: dict) -> Path:
    p = config_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def _confidence(value: float, what: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise RouterError(f"{what} must be between 0 and 1")
    return value


def _ollama_name(model: str) -> str:
    from aistudio.chat.ollama import MODEL_NAME
    if not MODEL_NAME.match(model or ""):
        raise RouterError(f"{model!r} is not a valid Ollama model name")
    return model


def check_run(root: str | Path, run: str | Path) -> str:
    """The run's path relative to the project, after checking it is a finished run inside the project."""
    root_r = Path(root).resolve()
    p = Path(run)
    full = (p if p.is_absolute() else root_r / p).resolve()
    try:
        rel = full.relative_to(root_r)
    except ValueError:
        raise RouterError(f"{run} is outside this project; install or copy it into the project first") from None
    if not (full / "result.json").exists() or not (full / "config.json").exists():
        raise RouterError(f"{run} is not a trained run (no result.json and config.json)")
    status = json.loads((full / "result.json").read_text(encoding="utf-8")).get("status")
    if status not in ("completed", "early_stopped"):
        raise RouterError(f"{run} did not finish training (status {status})")
    return rel.as_posix()


def run_labels(root: str | Path, run: str) -> list[str]:
    return list(json.loads((Path(root) / run / "result.json").read_text(encoding="utf-8"))["labels"])


def add_specialist(root: str | Path, name: str, *, run: str | None = None, ollama: str | None = None,
                   min_confidence: float = 0.6, about: str = "") -> dict:
    if not NAME.match(name or ""):
        raise RouterError("a specialist name uses lower-case letters, digits, - and _ (up to 40)")
    if (run is None) == (ollama is None):
        raise RouterError("give exactly one of --run (a text specialist) or --ollama (a chat specialist)")
    cfg = load(root)
    if any(s["name"] == name for s in cfg["specialists"]):
        raise RouterError(f"the team already has a specialist called {name}; remove it first")
    entry: dict[str, Any] = {"name": name}
    if run is not None:
        entry["run"] = check_run(root, run)
        entry["min_confidence"] = _confidence(min_confidence, "min_confidence")
    else:
        entry["ollama"] = _ollama_name(ollama or "")
    if about:
        entry["about"] = about.strip()[:200]
    cfg["specialists"].append(entry)
    save(root, cfg)
    return {"added": entry, "notes": notes(root, cfg)}


def remove_specialist(root: str | Path, name: str) -> dict:
    cfg = load(root)
    left = [s for s in cfg["specialists"] if s["name"] != name]
    if len(left) == len(cfg["specialists"]):
        raise RouterError(f"no specialist called {name}")
    cfg["specialists"] = left
    save(root, cfg)
    return {"removed": name, "notes": notes(root, cfg)}


def set_gate(root: str | Path, run: str | None, min_confidence: float = 0.5) -> dict:
    cfg = load(root)
    cfg["gate"] = None if run is None else {"run": check_run(root, run),
                                           "min_confidence": _confidence(min_confidence, "min_confidence")}
    save(root, cfg)
    return {"gate": cfg["gate"], "notes": notes(root, cfg)}


def set_fallback(root: str | Path, ollama: str | None, votes: int = 1) -> dict:
    if not 1 <= int(votes) <= 9:
        raise RouterError("votes must be between 1 and 9")
    cfg = load(root)
    cfg["fallback"] = None if ollama is None else {"ollama": _ollama_name(ollama), "votes": int(votes)}
    save(root, cfg)
    return {"fallback": cfg["fallback"], "notes": notes(root, cfg)}


def notes(root: str | Path, cfg: dict) -> list[str]:
    """Plain warnings about a team that will route badly. Empty when the setup is sound."""
    out = []
    names = [s["name"] for s in cfg["specialists"]]
    chat = [s["name"] for s in cfg["specialists"] if "ollama" in s]
    if not names:
        out.append("the team has no specialists yet")
    if cfg.get("gate"):
        gate_labels = set(run_labels(root, cfg["gate"]["run"]))
        missing = [n for n in names if n not in gate_labels]
        extra = sorted(gate_labels - set(names))
        if missing:
            out.append("the gate never picks " + ", ".join(missing) + "; retrain it with examples for them")
        if extra:
            out.append("the gate can pick " + ", ".join(extra) + ", which isn't in the team; those questions "
                       "go to the fallback")
    elif chat and len(names) > 1:
        out.append("chat specialists (" + ", ".join(chat) + ") can't score a question themselves, so without a "
                   "gate they are only used when they are the only specialist; add a gate with `router train-gate`")
    if not cfg.get("fallback"):
        out.append("no fallback model: when a specialist is unsure, its best guess is kept and marked unsure")
    return out


# ---- training a gate ----------------------------------------------------------------------------
def train_gate(root: str | Path, examples: dict[str, str | Path], run_dir: str | Path, *, seed: int = 0,
               min_confidence: float = 0.5) -> dict:
    """Train a small classifier that picks a specialist, from a file of example questions for each one, and
    make it the router's gate. Each file is JSONL with a `text` field (other fields are ignored)."""
    from aistudio.config import RunConfig
    from aistudio.data import stratified_split
    from aistudio.data.schema import Record
    from aistudio.data.versioning import content_hash
    from aistudio.train import train
    if len(examples) < 2:
        raise RouterError("a gate needs example questions for at least two specialists")
    recs = []
    for name, path in examples.items():
        if not NAME.match(name):
            raise RouterError(f"{name!r} is not a valid specialist name")
        texts = [str(r["text"]) for r in read_rows(path) if isinstance(r, dict) and str(r.get("text", "")).strip()]
        if len(texts) < 10:
            raise RouterError(f"{path} has {len(texts)} texts; give at least 10 example questions for {name}")
        recs += [Record(text=t, label=name, id=f"{name}-{i}") for i, t in enumerate(texts)]
    data_hash = content_hash(recs)
    splits = stratified_split(recs, val=0.15, test=0.15, seed=seed)
    result = train(RunConfig(name="router-gate"), splits, run_dir, data_hash=data_hash)
    out = set_gate(root, str(run_dir), min_confidence)
    return {"status": result.status, "labels": result.labels, "examples": dict(Counter(r.label for r in recs)),
            **out}


# ---- routing ------------------------------------------------------------------------------------
def _above_chance(p: float, k: int) -> float:
    """How far a top probability is above guessing, from 0 (no better than chance) to 1 (certain)."""
    if k <= 1:
        return p
    floor = 1.0 / k
    return max(0.0, (p - floor) / (1.0 - floor))


class Router:
    """Routes questions through a team. `client` is an aistudio.chat.ollama.Ollama; one is made when an
    Ollama model is first needed, so a team of text specialists runs without Ollama."""

    def __init__(self, cfg: dict, root: str | Path = ".", client=None):
        self.cfg, self.root, self._client = cfg, Path(root), client
        if not cfg.get("specialists"):
            raise RouterError("the team has no specialists yet; add one with `aistudio router add`")
        self.by_name = {s["name"]: s for s in cfg["specialists"]}
        self._models: list[str] | None = None

    @classmethod
    def from_project(cls, root: str | Path = ".", client=None) -> "Router":
        return cls(load(root), root, client)

    # -- Ollama ------------------------------------------------------------------
    def client(self):
        if self._client is None:
            from aistudio.chat.ollama import Ollama
            self._client = Ollama()
        return self._client

    def _need_model(self, model: str) -> None:
        if self._models is None:
            self._models = self.client().models()  # raises OllamaError when Ollama isn't running
        if model not in self._models:
            raise RouterError(f"{model} is not one of the models in Ollama; pull it with `ollama pull {model}`")

    # -- scoring with text specialists ---------------------------------------------
    def _probs(self, run: str, texts: list[str]):
        from aistudio.data.schema import Record
        from aistudio.eval.run import predict_probs
        recs = [Record(text=t, label="_", id=str(i)) for i, t in enumerate(texts)]
        probs, labels = predict_probs(self.root / run, recs)
        return np.asarray(probs, dtype=np.float64), list(labels)

    def _pick(self, texts: list[str]) -> list[dict]:
        """For each text: the chosen specialist (or None), how it was chosen, and its routing confidence."""
        team = self.cfg["specialists"]
        gate = self.cfg.get("gate")
        if gate:
            probs, labels = self._probs(gate["run"], texts)
            out = []
            for row in probs:
                j = int(np.argmax(row))
                name, p = labels[j], float(row[j])
                if name not in self.by_name:
                    out.append({"specialist": None, "chosen_by": "gate", "routing_confidence": round(p, 4),
                                "reason": f"the gate picked {name}, which isn't in the team"})
                elif p < gate["min_confidence"]:
                    out.append({"specialist": None, "chosen_by": "gate", "routing_confidence": round(p, 4),
                                "reason": f"the gate was unsure ({p:.2f} < {gate['min_confidence']}); "
                                          f"its best guess was {name}"})
                else:
                    out.append({"specialist": name, "chosen_by": "gate", "routing_confidence": round(p, 4)})
            return out
        if len(team) == 1:
            return [{"specialist": team[0]["name"], "chosen_by": "only specialist", "routing_confidence": None}
                    for _ in texts]
        scored = [s for s in team if "run" in s]
        if not scored:
            raise RouterError("several chat specialists and no gate: train one with `aistudio router train-gate`")
        best: list[tuple[float, str]] = [(-1.0, "")] * len(texts)
        self._cache: dict[str, tuple[np.ndarray, list[str]]] = {}
        for s in scored:
            probs, labels = self._probs(s["run"], texts)
            self._cache[s["name"]] = (probs, labels)
            for i, row in enumerate(probs):
                score = _above_chance(float(row.max()), len(labels))
                if score > best[i][0]:
                    best[i] = (score, s["name"])
        return [{"specialist": name, "chosen_by": "most confident", "routing_confidence": round(score, 4)}
                for score, name in best]

    # -- the fallback ---------------------------------------------------------------
    def _fallback_label(self, text: str, labels: list[str]) -> str | None:
        from aistudio.distill import label_one, ollama_teacher
        fb = self.cfg["fallback"]
        self._need_model(fb["ollama"])
        ask = ollama_teacher(fb["ollama"], votes=fb.get("votes", 1), client=self.client())
        return label_one(text, labels, ask, votes=fb.get("votes", 1))["label"]

    def _fallback_answer(self, text: str) -> str:
        fb = self.cfg["fallback"]
        self._need_model(fb["ollama"])
        return self.client().ask(fb["ollama"], text)

    def all_labels(self) -> list[str]:
        seen: dict[str, None] = {}
        for s in self.cfg["specialists"]:
            if "run" in s:
                for lab in run_labels(self.root, s["run"]):
                    seen.setdefault(lab, None)
        return list(seen)

    # -- the whole route ------------------------------------------------------------
    def route_many(self, texts: list[str], *, use_fallback: bool = True, keep_fallback_label: bool = False,
                   min_confidence: float | None = None) -> list[dict[str, Any]]:
        """Route a batch. `use_fallback=False` never calls the fallback (for a specialists-only score).
        `keep_fallback_label=True` also asks the fallback for every question a text specialist answered, so an
        evaluation can try other confidence thresholds without asking again. `min_confidence` overrides each
        specialist's own threshold."""
        from aistudio.chat.ollama import OllamaError
        texts = [str(t) for t in texts]
        for t in texts:
            if not t.strip():
                raise RouterError("a question is empty")
            if len(t) > MAX_TEXT:
                raise RouterError(f"keep each question under {MAX_TEXT} characters")
        self._cache = {}
        picks = self._pick(texts)
        # Batch each text specialist over the questions sent to it.
        per_spec: dict[str, list[int]] = {}
        for i, pk in enumerate(picks):
            if pk["specialist"] and "run" in self.by_name[pk["specialist"]]:
                per_spec.setdefault(pk["specialist"], []).append(i)
        guesses: dict[int, tuple[str, float, list[str]]] = {}
        for name, idx in per_spec.items():
            if name in self._cache:
                probs, labels = self._cache[name]
                probs = probs[idx]
            else:
                probs, labels = self._probs(self.by_name[name]["run"], [texts[i] for i in idx])
            for i, row in zip(idx, probs):
                j = int(np.argmax(row))
                guesses[i] = (labels[j], float(row[j]), labels)
        fb = self.cfg.get("fallback") if use_fallback else None
        fb_name = f"fallback:{fb['ollama']}" if fb else None
        everyone_labels = all("run" in s for s in self.cfg["specialists"])
        out = []
        for i, (text, pk) in enumerate(zip(texts, picks)):
            t0 = time.monotonic()
            res: dict[str, Any] = {**pk, "answered_by": None, "kind": None, "answer": None, "confidence": None,
                                   "used_fallback": False, "unsure": False}
            spec = self.by_name.get(pk["specialist"] or "")
            if spec is not None and "ollama" in spec:
                self._need_model(spec["ollama"])
                res.update(answered_by=spec["name"], kind="answer", answer=self.client().ask(spec["ollama"], text))
            elif spec is not None:
                label, p, labels = guesses[i]
                need = spec["min_confidence"] if min_confidence is None else min_confidence
                res.update(kind="label", confidence=round(p, 4), specialist_guess=label)
                if keep_fallback_label and fb:
                    res["fallback_label"] = self._try_label(text, labels, OllamaError, res)
                if p >= need:
                    res.update(answered_by=spec["name"], answer=label)
                elif fb:
                    got = res["fallback_label"] if "fallback_label" in res else self._try_label(text, labels,
                                                                                                OllamaError, res)
                    res["reason"] = f"{spec['name']} was unsure ({p:.2f} < {need})"
                    if got is None:
                        res.update(answered_by=spec["name"], answer=label, unsure=True)
                        res["reason"] += "; the fallback gave no clear label, so the specialist's guess was kept"
                    else:
                        res.update(answered_by=fb_name, answer=got, used_fallback=True)
                else:
                    res.update(answered_by=spec["name"], answer=label, unsure=True,
                               reason=f"{spec['name']} was unsure ({p:.2f} < {need}) and there is no fallback")
            elif fb and everyone_labels:
                got = self._try_label(text, self.all_labels(), OllamaError, res)
                res.update(kind="label", answered_by=fb_name if got else None, answer=got, used_fallback=bool(got),
                           unsure=got is None)
                if keep_fallback_label:
                    res["fallback_label"] = got
            elif fb:
                self._need_model(fb["ollama"])
                res.update(kind="answer", answered_by=fb_name, answer=self._fallback_answer(text), used_fallback=True)
            else:
                res.update(unsure=True)
                res["reason"] = res.get("reason", "no specialist fits") + "; there is no fallback model"
            res["seconds"] = round(time.monotonic() - t0, 3)
            out.append(res)
        return out

    def _try_label(self, text, labels, err_type, res) -> str | None:
        try:
            return self._fallback_label(text, labels)
        except err_type as exc:
            res["fallback_error"] = str(exc)
            return None

    def route(self, text: str, **kw) -> dict[str, Any]:
        return self.route_many([text], **kw)[0]


# ---- scoring the routed team --------------------------------------------------------------------
def _macro_f1(gold: list[str], pred: list[str | None]) -> float:
    labels = sorted(set(gold))
    f1s = []
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float("nan")


def _score(gold: list[str], pred: list[str | None]) -> dict:
    n = len(gold)
    return {"accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 4) if n else None,
            "macro_f1": round(_macro_f1(gold, pred), 4) if n else None}


def evaluate(router: Router, rows: list[dict], *, sweep: bool = False, use_fallback: bool = True) -> dict:
    """Score the routed team on labelled questions (`text` and `label`). Reports the combined score, how many
    questions went to the fallback, and each specialist's share. With `sweep`, the fallback is asked about
    every question once, and the report adds the score and fallback share at a range of confidence
    thresholds, plus the fallback model alone and the specialists alone."""
    rows = [r for r in rows if isinstance(r, dict) and str(r.get("text", "")).strip() and r.get("label")]
    if len(rows) < 10:
        raise RouterError("give at least 10 labelled questions to score the router")
    if sweep and not router.cfg.get("fallback"):
        raise RouterError("a threshold sweep needs a fallback model; set one with `aistudio router fallback`")
    gold = [str(r["label"]) for r in rows]
    t0 = time.monotonic()
    got = router.route_many([r["text"] for r in rows], use_fallback=use_fallback, keep_fallback_label=sweep)
    secs = time.monotonic() - t0
    pred = [g["answer"] if g["kind"] == "label" else None for g in got]
    to_fb = sum(g["used_fallback"] for g in got)
    per: dict[str, dict] = {}
    for g, gl in zip(got, gold):
        k = g["answered_by"] or "nobody"
        d = per.setdefault(k, {"questions": 0, "right": 0})
        d["questions"] += 1
        d["right"] += int(g["kind"] == "label" and g["answer"] == gl)
    for d in per.values():
        d["accuracy"] = round(d["right"] / d["questions"], 4)
    report = {
        "questions": len(rows), **_score(gold, pred),
        "sent_to_fallback": to_fb, "fallback_share": round(to_fb / len(rows), 4),
        "unsure": sum(g["unsure"] for g in got), "fallback_errors": sum("fallback_error" in g for g in got),
        "not_scorable": sum(g["kind"] != "label" for g in got),
        "by_answerer": dict(sorted(per.items())),
        "routed_to": dict(Counter(g["specialist"] or "no specialist" for g in got)),
        "questions_per_second": round(len(rows) / secs, 2) if secs > 0 else None,
        "fallback": (router.cfg.get("fallback") or {}).get("ollama") if use_fallback else None,
    }
    if sweep:
        fb_pred = [g.get("fallback_label") for g in got]
        spec_pred = [g.get("specialist_guess") for g in got]
        table = []
        for t in SWEEP:
            pr, n_fb = [], 0
            for g, sp, fp in zip(got, spec_pred, fb_pred):
                if sp is not None and g["confidence"] is not None and g["confidence"] >= t:
                    pr.append(sp)
                else:
                    pr.append(fp if fp is not None else sp)
                    n_fb += fp is not None
            table.append({"min_confidence": t, **_score(gold, pr), "fallback_share": round(n_fb / len(rows), 4)})
        report["sweep"] = table
        report["fallback_alone"] = _score(gold, fb_pred)
        report["specialists_alone"] = _score(gold, spec_pred)
    return report


def read_rows(path: str | Path) -> list[dict]:
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RouterError(f"{path} line {i} isn't valid JSON") from exc
    return rows

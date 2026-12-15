"""`aistudio scorecard`: score small models, the router's team and a big model side by side.

  aistudio scorecard new NAME TEST.jsonl [--margin 1] [--speed-goal 10] [--note TEXT]
  aistudio scorecard add NAME TEST.jsonl --as LABEL --run runs/student [--step 4] [--train train.jsonl]
  aistudio scorecard add NAME TEST.jsonl --as LABEL --ollama qwen2.5:32b [--examples train.jsonl] [--votes 1]
                                         [--reference] [--resume] [--limit N]
  aistudio scorecard add NAME TEST.jsonl --as LABEL --router [--no-parts] [--resume] [--limit N]
  aistudio scorecard reference NAME LABEL
  aistudio scorecard remove NAME LABEL
  aistudio scorecard show NAME [--format markdown|html|json] [-o FILE]
  aistudio scorecard list

Every command needs the eval role, and every change is written to the audit log.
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
        from aistudio.scorecard.core import ScorecardError
        try:
            out = fn(a)
        except (ScorecardError, RouterError, OllamaError) as exc:
            print(str(exc), file=sys.stderr)
            return exitcodes.VALIDATION
        if isinstance(out, str):
            print(out)
        else:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        return exitcodes.OK
    return run


def _gate(target: str) -> None:
    from aistudio.security.gate import gate
    gate("eval", f"scorecard:{target}")


@_run
def _list(a):
    from aistudio.scorecard import core
    out = []
    for name in core.names():
        card = core.load(".", name)
        out.append({"name": name, "test_set": card["test_set"]["file"], "questions": card["test_set"]["questions"],
                    "contestants": [c["label"] for c in card["contestants"]], "reference": card.get("reference")})
    return out


@_run
def _new(a):
    from aistudio.scorecard import core
    from aistudio.security.audit import record_action
    _gate(a.name)
    card = core.new(".", a.name, a.test, margin=a.margin, speed_goal=a.speed_goal, note=a.note or "")
    record_action("scorecard.new", a.name, {"test_set": card["test_set"]["file"],
                                            "questions": card["test_set"]["questions"]})
    return {"scorecard": a.name, "file": str(core.path_for(".", a.name)), "test_set": card["test_set"]["file"],
            "questions": card["test_set"]["questions"], "labels": len(card["test_set"]["labels"]),
            "next": "add contestants with `aistudio scorecard add`"}


def _progress(done: int, total: int) -> None:
    print(f"scored {done} of {total}", file=sys.stderr, flush=True)


@_run
def _add(a):
    from aistudio.scorecard import core
    from aistudio.security.audit import record_action
    _gate(a.name)
    chosen = [x for x in (a.run, a.ollama, a.router or None) if x]
    if len(chosen) != 1:
        raise core.ScorecardError("give exactly one of --run DIR, --ollama MODEL or --router")
    if a.resume and a.replace:
        raise core.ScorecardError("give --resume or --replace, not both")
    common = dict(label=a.label, step=a.step, note=a.note or "", train_file=a.train, replace=a.replace)
    if a.run:
        if a.resume:
            raise core.ScorecardError("a run is scored in one go; --resume is for --ollama and --router")
        out = core.add_run(".", a.name, a.test, a.run, **common)
    elif a.ollama:
        out = core.add_ollama(".", a.name, a.test, a.ollama, votes=a.votes, examples_file=a.examples,
                              per_label=a.per_label, resume=a.resume, limit=a.limit, progress=_progress, **common)
    else:
        out = core.add_router(".", a.name, a.test, parts=not a.no_parts, resume=a.resume, limit=a.limit,
                              progress=_progress, **common)
    if a.reference and out["complete"]:
        core.set_reference(".", a.name, out["label"])
        out["reference"] = True
    record_action("scorecard.add", a.name, {"contestant": out["label"], "kind": out["kind"],
                                            "scored": out["scored"]})
    return out


@_run
def _reference(a):
    from aistudio.scorecard import core
    from aistudio.security.audit import record_action
    _gate(a.name)
    out = core.set_reference(".", a.name, a.label)
    record_action("scorecard.reference", a.name, out)
    return out


@_run
def _remove(a):
    from aistudio.scorecard import core
    from aistudio.security.audit import record_action
    _gate(a.name)
    out = core.remove(".", a.name, a.label)
    record_action("scorecard.remove", a.name, {"contestant": a.label})
    return out


@_run
def _show(a):
    from aistudio.scorecard import core, render
    _gate(a.name)
    rep = core.build(".", a.name, resamples=a.resamples)
    if a.format == "json":
        text = json.dumps(rep, indent=2, ensure_ascii=False)
    elif a.format == "html":
        text = render.html_page(rep)
    else:
        text = render.markdown(rep)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(text + "\n", encoding="utf-8")
        return {"wrote": a.output, "verdict": rep["verdict"]["text"]}
    return rep if a.format == "json" else text


def add_scorecard_commands(sub) -> None:
    s = sub.add_parser("scorecard", help="score small models, the router's team and a big model side by side"
                       ).add_subparsers(dest="action", required=True)
    s.add_parser("list", help="the scorecards in this project").set_defaults(fn=_list)
    n = s.add_parser("new", help="start a scorecard and lock its test set")
    n.add_argument("name"); n.add_argument("test", help="JSONL with text and label; nothing may train on it")
    n.add_argument("--margin", type=float, default=1.0,
                   help="how many macro-F1 points behind the big model still counts as matching")
    n.add_argument("--speed-goal", type=float, default=10.0, help="how many times faster the small model should be")
    n.add_argument("--note"); n.set_defaults(fn=_new)
    ad = s.add_parser("add", help="score a contestant on the scorecard's test set")
    ad.add_argument("name"); ad.add_argument("test", help="the same test file the scorecard was started with")
    ad.add_argument("--as", dest="label", required=True, help="the contestant's name in the report")
    ad.add_argument("--run", help="a trained text run in this project")
    ad.add_argument("--ollama", help="a model in the Ollama app on this computer (the big model)")
    ad.add_argument("--router", action="store_true", help="the router's team (see `aistudio router`)")
    ad.add_argument("--step", type=int, help="the experiment step this belongs to, for the results sheet")
    ad.add_argument("--note")
    ad.add_argument("--train", help="the training file, to check none of it is in the test set")
    ad.add_argument("--examples", help="--ollama: training file to show the big model examples of each label")
    ad.add_argument("--per-label", type=int, default=2, help="--ollama: examples of each label (default 2)")
    ad.add_argument("--votes", type=int, default=1, help="--ollama: ask this many times and take the majority")
    ad.add_argument("--no-parts", action="store_true",
                    help="--router: don't ask the big model about every question, so the team's speed is exact "
                         "but the big model alone and the specialists alone aren't added")
    ad.add_argument("--reference", action="store_true", help="make this the model the others must match")
    ad.add_argument("--resume", action="store_true", help="carry on a contestant that stopped part way")
    ad.add_argument("--replace", action="store_true", help="score a contestant again from the start")
    ad.add_argument("--limit", type=int, help="score at most this many more questions now (--ollama, --router)")
    ad.set_defaults(fn=_add)
    rf = s.add_parser("reference", help="name the big model the others must match")
    rf.add_argument("name"); rf.add_argument("label"); rf.set_defaults(fn=_reference)
    rm = s.add_parser("remove", help="take a contestant off a scorecard")
    rm.add_argument("name"); rm.add_argument("label"); rm.set_defaults(fn=_remove)
    sh = s.add_parser("show", help="the side-by-side report and the verdict")
    sh.add_argument("name"); sh.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    sh.add_argument("-o", "--output"); sh.add_argument("--resamples", type=int, default=1000)
    sh.set_defaults(fn=_show)

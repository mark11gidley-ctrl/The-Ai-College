"""`aistudio distill`: a teacher model labels text, and check-teacher measures it first. Needs train."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes


def _teacher(a):
    from aistudio.distill import DistillError, hosted_teacher, ollama_teacher
    if a.ollama_model and a.hosted_url:
        raise DistillError("choose one teacher: --ollama-model or --hosted-url")
    if a.ollama_model:
        return ollama_teacher(a.ollama_model, votes=a.votes), f"ollama:{a.ollama_model}"
    if a.hosted_url:
        missing = [n for n in ("hosted_model", "key_env", "price_in", "price_out", "monthly_tokens")
                   if getattr(a, n) is None]
        if missing:
            raise DistillError("a hosted teacher also needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
        return hosted_teacher(name="teacher", url=a.hosted_url, model=a.hosted_model, key_env=a.key_env,
                              price_in=a.price_in, price_out=a.price_out, monthly_tokens=a.monthly_tokens,
                              data_file=a.input), f"hosted:{a.hosted_model}"
    raise DistillError("choose a teacher: --ollama-model NAME (free, on this computer) or --hosted-url")


def _guide(a) -> dict:
    if not a.guide:
        return {}
    with open(a.guide, encoding="utf-8") as fh:
        g = json.load(fh)
    if not isinstance(g, dict):
        from aistudio.distill import DistillError
        raise DistillError("the guide file must be a JSON object of label: description")
    return {str(k): str(v) for k, v in g.items()}


def _run(fn):
    def run(a) -> int:
        from aistudio.chat.ollama import OllamaError
        from aistudio.distill import DistillError
        from aistudio.provider_http import TransportError
        from aistudio.providers import BudgetExhausted
        from aistudio.security.classify import PolicyError
        try:
            out = fn(a)
        except (DistillError, OllamaError, TransportError, BudgetExhausted, PolicyError) as exc:
            print(str(exc))
            return exitcodes.VALIDATION
        print(json.dumps(out, indent=2))
        return exitcodes.OK
    return run


@_run
def _label(a):
    from aistudio.distill import label_file
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("train", f"distill:{a.input}")
    ask, name = _teacher(a)
    labels = [x.strip() for x in a.labels.split(",") if x.strip()]

    def tick(i, n):
        if i % 25 == 0 or i == n:
            print(f"labelled {i} of {n}", file=sys.stderr)
    res = label_file(a.input, a.output, labels, ask, teacher=name, votes=a.votes, min_agreement=a.min_agreement,
                     limit=a.limit, guide=_guide(a), progress=tick)
    record_action("distill.label", a.output, {"teacher": name, "kept": res["labelled_by_teacher"]})
    return res


@_run
def _check(a):
    from aistudio.distill import check_teacher
    from aistudio.security.gate import gate
    gate("train", f"distill:{a.input}")
    ask, _ = _teacher(a)
    labels = [x.strip() for x in a.labels.split(",") if x.strip()]
    return check_teacher(a.input, labels, ask, votes=a.votes, guide=_guide(a), limit=a.limit or 200)


def _teacher_args(p) -> None:
    p.add_argument("--labels", required=True, help="comma-separated labels")
    p.add_argument("--ollama-model", help="a model in the Ollama app on this computer")
    p.add_argument("--hosted-url"); p.add_argument("--hosted-model"); p.add_argument("--key-env")
    p.add_argument("--price-in", type=float, help="dollars per million input tokens")
    p.add_argument("--price-out", type=float, help="dollars per million output tokens")
    p.add_argument("--monthly-tokens", type=int, help="stop before this many tokens a month")
    p.add_argument("--votes", type=int, default=1, help="ask each text this many times (1 to 9)")
    p.add_argument("--guide", help="JSON file of label: what it means")
    p.add_argument("--limit", type=int)


def add_distill_commands(sub) -> None:
    d = sub.add_parser("distill", help="a teacher model labels data for a small student").add_subparsers(
        dest="action", required=True)
    lab = d.add_parser("label", help="label texts that have no label")
    lab.add_argument("--input", required=True); lab.add_argument("--output", required=True)
    lab.add_argument("--min-agreement", type=float, default=1.0)
    _teacher_args(lab); lab.set_defaults(fn=_label)
    chk = d.add_parser("check-teacher", help="the teacher's accuracy on texts a person labelled")
    chk.add_argument("--input", required=True); _teacher_args(chk); chk.set_defaults(fn=_check)

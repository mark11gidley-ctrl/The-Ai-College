"""`aistudio chat ...`: build chat data, plan a fine-tune, talk to Ollama, and test models."""
from __future__ import annotations

import json
from pathlib import Path


def _gate(permission: str, target: str) -> None:
    from aistudio.security.gate import gate
    gate(permission, target)


def add_chat_commands(sub) -> None:
    ch = sub.add_parser("chat", help="specialist chat models: data, plan, Ollama, tests")
    cs = ch.add_subparsers(dest="action", required=True)

    b = cs.add_parser("build-data", help="turn Q&A files and documents into chat training examples")
    b.add_argument("--qa", nargs="*", default=[], help="CSV, TSV or JSONL files with question and answer columns")
    b.add_argument("--docs", help="a folder of .md and .txt documents")
    b.add_argument("--system", default="", help="a system prompt to put at the start of every example")
    b.add_argument("-o", "--out", required=True, help="folder for train.jsonl, test.jsonl and report.json")
    b.add_argument("--test-share", type=float, default=0.1)
    b.add_argument("--keep-pii", action="store_true", help="do not replace emails, phones and similar details")
    b.add_argument("--teacher", help="an Ollama model that writes questions for plain-text passages")
    b.set_defaults(fn=_cmd_build)

    c = cs.add_parser("check-data", help="validate a chat JSONL file, and check a test file for leaks")
    c.add_argument("file"); c.add_argument("--test"); c.set_defaults(fn=_cmd_check)

    p = cs.add_parser("plan", help="which base model and method fit this computer")
    p.add_argument("--data", help="train.jsonl, to size the plan by its examples")
    p.add_argument("--examples", type=int, default=0)
    p.add_argument("--base", help="a base model key, for example qwen2.5-1.5b")
    p.add_argument("--gpu-gb", type=float, help="graphics memory in GB, instead of detecting it")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_plan)

    m = cs.add_parser("models", help="list the models in the local Ollama app"); m.set_defaults(fn=_cmd_models)

    a = cs.add_parser("ask", help="ask a local Ollama model one question")
    a.add_argument("model"); a.add_argument("prompt"); a.add_argument("--system", default="")
    a.set_defaults(fn=_cmd_ask)

    t = cs.add_parser("test", help="run a test set on a model, and on its base model to compare")
    t.add_argument("--set", required=True, dest="test_set"); t.add_argument("--model", required=True)
    t.add_argument("--base", help="the base model to compare against"); t.add_argument("--judge")
    t.add_argument("--system", default=""); t.add_argument("-o", "--out")
    t.add_argument("--json", action="store_true")
    t.set_defaults(fn=_cmd_test)

    mf = cs.add_parser("modelfile", help="write an Ollama Modelfile for a fine-tuned model")
    src = mf.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", help="an Ollama base model name, for use with --adapter")
    src.add_argument("--gguf", help="a merged model file")
    mf.add_argument("--adapter"); mf.add_argument("--system", default="")
    mf.add_argument("--param", action="append", default=[], help="key=value, for example temperature=0.3")
    mf.add_argument("-o", "--out", default="Modelfile")
    mf.set_defaults(fn=_cmd_modelfile)

    oc = cs.add_parser("ollama-create", help="load a Modelfile into the local Ollama app")
    oc.add_argument("name"); oc.add_argument("--modelfile", default="Modelfile"); oc.set_defaults(fn=_cmd_create)


def _cmd_build(a) -> int:
    from aistudio.chat import dataset
    _gate("train", f"chat-data:{a.out}")
    if not a.qa and not a.docs:
        raise ValueError("give at least one --qa file or a --docs folder")
    teacher = None
    if a.teacher:
        from aistudio.chat.ollama import Ollama
        teacher = Ollama().generator(a.teacher)
    train, test, rep = dataset.build(qa_files=a.qa, docs=a.docs, system=a.system, redact_pii=not a.keep_pii,
                                     test_share=a.test_share, teacher=teacher)
    out = Path(a.out)
    dataset.write_jsonl(out / "train.jsonl", train)
    dataset.write_jsonl(out / "test.jsonl", test)
    (out / "report.json").write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    print(f"{rep.examples} examples: {rep.train} train, {rep.test} test, written to {out}")
    print(f"from Q&A {rep.from_qa}, from document sections {rep.from_docs}, from the teacher {rep.from_teacher}")
    if rep.pii_redacted:
        print("replaced: " + ", ".join(f"{v} {k}" for k, v in rep.pii_redacted.items()))
    if rep.duplicates_dropped:
        print(f"dropped {rep.duplicates_dropped} duplicates")
    for w in rep.warnings:
        print(f"warning: {w}")
    return 0 if rep.examples else 2


def _cmd_check(a) -> int:
    from aistudio.chat.dataset import check_file
    r = check_file(a.file, test_path=a.test)
    print(f"{r['examples']} examples, {r['problem_count']} problems, {r['multi_turn']} multi-turn")
    for p in r["problems"]:
        print(f"  {p}")
    if a.test:
        print(f"{r['test_examples']} test examples, {r['test_leak_count']} also in training")
    return 2 if r["problem_count"] or r.get("test_leak_count") else 0


def _cmd_plan(a) -> int:
    from aistudio.chat.plan import make_plan, render
    examples = a.examples
    if a.data:
        from aistudio.chat.dataset import read_jsonl
        examples = len(read_jsonl(a.data))
    gpu = a.gpu_gb
    if gpu is None:
        from aistudio.hardware import detect
        gpu = detect().best_gpu_memory_gb
    plan = make_plan(gpu, examples, base=a.base, seq_len=a.seq_len)
    print(json.dumps(plan.as_dict(), indent=2) if a.json else render(plan))
    return 0 if plan.fits else 3


def _cmd_models(a) -> int:
    from aistudio.chat.ollama import Ollama
    names = Ollama().models()
    print("\n".join(names) if names else "Ollama has no models yet; try: ollama pull qwen2.5:1.5b")
    return 0


def _cmd_ask(a) -> int:
    from aistudio.chat.ollama import Ollama
    print(Ollama().ask(a.model, a.prompt, system=a.system))
    return 0


def _cmd_test(a) -> int:
    from aistudio.chat import evalset
    from aistudio.chat.ollama import Ollama
    _gate("eval", f"chat-test:{a.test_set}")
    items = evalset.load(a.test_set)
    o = Ollama()
    judge = o.generator(a.judge) if a.judge else None
    res = {"test_set": Path(a.test_set).name,
           "a": evalset.run(items, o.generator(a.model, system=a.system), judge=judge, judge_name=a.judge or "",
                            model_name=a.model)}
    if a.base:
        res["b"] = evalset.run(items, o.generator(a.base, system=a.system), judge=judge,
                               judge_name=a.judge or "", model_name=a.base)
        res["comparison"] = evalset.compare(res["a"], res["b"])
    if a.out:
        evalset.save(res, a.out)
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    for k in ("a", "b"):
        if k in res:
            r = res[k]
            rate = "n/a" if r["pass_rate"] is None else f"{r['pass_rate']:.1%}"
            print(f"{r['model']}: {r['passed']} of {r['decided']} passed ({rate}), {r['undecided']} undecided")
    if "comparison" in res:
        c = res["comparison"]
        print(f"verdict: {c['verdict']}")
        if c.get("n"):
            print(f"difference {c['difference']:+.1%}, 95% interval {c['ci95'][0]:+.1%} to {c['ci95'][1]:+.1%}, "
                  f"{c['a_wins']} wins, {c['b_wins']} losses, {c['ties']} ties")
    return 0


def _cmd_modelfile(a) -> int:
    from aistudio.chat.ollama import modelfile
    params = {}
    for kv in a.param:
        if "=" not in kv:
            raise ValueError(f"--param needs key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        params[k.strip()] = v.strip()
    text = modelfile(base=a.base, gguf=a.gguf, adapter=a.adapter, system=a.system, parameters=params)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"wrote {a.out}; load it with: aistudio chat ollama-create NAME --modelfile {a.out}")
    return 0


def _cmd_create(a) -> int:
    from aistudio.chat.ollama import create
    _gate("register", f"ollama:{a.name}")
    create(a.name, a.modelfile)
    print(f"created {a.name} in Ollama; try it with: ollama run {a.name}")
    return 0

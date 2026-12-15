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

    lt = cs.add_parser("lora-train", help="LoRA fine-tune a base chat model on train.jsonl (needs torch and transformers)")
    lt.add_argument("--base", required=True,
                    help="a model folder on this computer, or with --download a Hugging Face id or a plan key")
    lt.add_argument("--data", required=True, help="train.jsonl from chat build-data")
    lt.add_argument("--test", help="test.jsonl, for a validation loss after each epoch")
    lt.add_argument("-o", "--out", required=True, help="folder for the adapter and training_report.json")
    lt.add_argument("--plan", action="store_true", help="take rank, batch, epochs and length from chat plan")
    lt.add_argument("--rank", type=int); lt.add_argument("--alpha", type=float); lt.add_argument("--lr", type=float)
    lt.add_argument("--epochs", type=int); lt.add_argument("--batch", type=int); lt.add_argument("--grad-accum", type=int)
    lt.add_argument("--max-len", type=int); lt.add_argument("--dropout", type=float)
    lt.add_argument("--targets", help="comma-separated layer names (default: the attention and MLP projections)")
    lt.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    lt.add_argument("--dtype", default="auto", help="auto, fp32, bf16 or fp16")
    lt.add_argument("--download", action="store_true", help="allow a download from the Hugging Face hub "
                    "(also needs privacy.network_allowed)")
    lt.add_argument("--seed", type=int, default=0); lt.add_argument("--force", action="store_true")
    lt.set_defaults(fn=_cmd_lora_train)

    lg = cs.add_parser("lora-gguf", help="convert a LoRA adapter folder to a GGUF file for Ollama and llama.cpp")
    lg.add_argument("adapter"); lg.add_argument("-o", "--out", help="default: ADAPTER/adapter.gguf")
    lg.add_argument("--arch", help="base architecture for llama.cpp, for example llama or qwen2")
    lg.add_argument("--f16", action="store_true", help="store half-precision weights (half the size)")
    lg.add_argument("--force", action="store_true")
    lg.set_defaults(fn=_cmd_lora_gguf)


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


def _cmd_lora_train(a) -> int:
    from aistudio.chat import lora
    from aistudio.chat.plan import BASE_MODELS
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    from aistudio.settings import resolve
    gate("train", f"chat-lora:{a.out}")
    base = a.base
    if a.download and not Path(base).is_dir():
        base = next((m.hf_id for m in BASE_MODELS if m.key == base), base)
    plan = None
    if a.plan:
        from aistudio.chat.dataset import read_jsonl
        from aistudio.chat.plan import make_plan
        from aistudio.hardware import detect
        plan = make_plan(detect().best_gpu_memory_gb, len(read_jsonl(a.data))).as_dict()
    targets = tuple(t.strip() for t in a.targets.split(",") if t.strip()) if a.targets else None
    extra = {"r": a.rank, "alpha": a.alpha, "lr": a.lr, "epochs": a.epochs, "batch_size": a.batch,
             "grad_accum": a.grad_accum, "max_len": a.max_len, "dropout": a.dropout, "targets": targets,
             "seed": a.seed, "force": a.force}
    report = lora.run_training(base, a.data, a.out, test_file=a.test, device=a.device, download=a.download,
                               network_allowed=bool(resolve(".")[0].get("privacy.network_allowed")),
                               dtype=a.dtype, plan=plan,
                               progress=lambda row: print(json.dumps(row), flush=True), **extra)
    record_action("chat.lora_train", str(a.out), {"base": report["base"], "examples": report["examples"],
                                                  "rank": report["rank"], "device": report["device"]})
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    print(f"adapter saved in {a.out}; for Ollama: aistudio chat lora-gguf {a.out}")
    return 0


def _cmd_lora_gguf(a) -> int:
    from aistudio.chat.gguf import adapter_to_gguf
    from aistudio.security.audit import record_action
    from aistudio.security.gate import gate
    gate("register", f"chat-lora:{a.adapter}")
    out = a.out or str(Path(a.adapter) / "adapter.gguf")
    info = adapter_to_gguf(a.adapter, out, architecture=a.arch, f16=a.f16, force=a.force)
    record_action("chat.lora_gguf", str(a.adapter), {"out": info["out"], "tensors": info["tensors"]})
    print(json.dumps(info, indent=2))
    print(f"next: aistudio chat modelfile --base OLLAMA_BASE --adapter {out}, then chat ollama-create NAME")
    return 0

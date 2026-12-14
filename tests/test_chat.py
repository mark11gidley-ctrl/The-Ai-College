"""Phase 4 chat tools: dataset builder, eval harness, Ollama client, fine-tune plan, CLI."""
import io
import json
import urllib.error

import pytest

from aistudio.chat import dataset, evalset, ollama, plan
from aistudio.chat.dataset import ChatDataError


# ---- dataset ------------------------------------------------------------------------------------
def _qa_csv(path, n=40):
    rows = ["question,answer"] + [f"What is item {i}?,Item {i} is a thing number {i}." for i in range(n)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_build_from_qa_redacts_pii_and_splits(tmp_path):
    f = _qa_csv(tmp_path / "qa.csv")
    with f.open("a", encoding="utf-8") as h:
        h.write("Who do I email?,Write to jane.doe@example.com or call 555-123-4567.\n")
        h.write("What is item 1?,Item 1 is a thing number 1.\n")  # duplicate
    train, test, rep = dataset.build(qa_files=[f], system="You are helpful.", test_share=0.2)
    assert rep.from_qa == 42 and rep.duplicates_dropped == 1
    assert rep.examples == 41 == len(train) + len(test)
    assert rep.pii_redacted == {"email": 1, "phone": 1}
    texts = json.dumps(train + test)
    assert "jane.doe" not in texts and "[EMAIL]" in texts and "[PHONE]" in texts
    assert all(not dataset.validate_example(ex) for ex in train + test)
    assert train[0]["messages"][0] == {"role": "system", "content": "You are helpful."}
    # the split is a pure function of the id, so rebuilding gives the same split
    train2, test2, _ = dataset.build(qa_files=[f], system="You are helpful.", test_share=0.2)
    assert [e["id"] for e in test2] == [e["id"] for e in test]


def test_keep_pii_is_explicit(tmp_path):
    f = tmp_path / "qa.jsonl"
    f.write_text(json.dumps({"prompt": "mail?", "response": "a@b.co"}) + "\n", encoding="utf-8")
    train, test, rep = dataset.build(qa_files=[f], redact_pii=False, test_share=0.0)
    assert rep.redaction == "off" and "a@b.co" in json.dumps(train)


def test_docs_sections_and_teacher(tmp_path):
    d = tmp_path / "docs"; d.mkdir()
    (d / "guide.md").write_text("# Returns\nYou can return items within 30 days.\n\n```\n# not a heading\n```\n"
                                "## Shipping\nShipping takes 3 days.\n# Empty\n", encoding="utf-8")
    (d / "notes.txt").write_text("Opening hours are 9 to 5.\n\nWe close on Sundays.", encoding="utf-8")
    train, test, rep = dataset.build(docs=d, test_share=0.0)
    assert rep.from_docs == 2 and rep.passages_kept_as_context == 1 and rep.warnings
    users = sorted(ex["messages"][0]["content"] for ex in train)
    assert users == ["What does guide say about Returns?", "What does guide say about Shipping?"]
    assert "# not a heading" in json.dumps(train)  # code fence stays inside the Returns section

    asked = []
    def teacher(prompt):
        asked.append(prompt)
        return "When are you open?\nextra line"
    train, test, rep = dataset.build(docs=d, test_share=0.0, teacher=teacher)
    assert rep.from_teacher == 1 and len(asked) == 1
    ex = [e for e in train if e["meta"]["source"] == "teacher"][0]
    assert ex["messages"][0]["content"] == "When are you open?"
    assert "Sundays" in ex["messages"][1]["content"]  # the answer is the passage, not invented


def test_validate_example_catches_bad_shapes():
    assert dataset.validate_example({"messages": [{"role": "assistant", "content": "hi"}]})
    assert dataset.validate_example({"messages": [{"role": "user", "content": "hi"}]})
    assert dataset.validate_example({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
                                                  {"role": "assistant", "content": "c"}]})
    assert dataset.validate_example({"messages": [{"role": "bot", "content": "a"}]})
    assert not dataset.validate_example(dataset.make_example("q", "a", system="s"))


def test_check_file_finds_problems_and_leaks(tmp_path):
    good = dataset.make_example("q1", "a1")
    dataset.write_jsonl(tmp_path / "train.jsonl", [good, {"messages": []}])
    dataset.write_jsonl(tmp_path / "test.jsonl", [dataset.make_example("Q1 ", "other"), dataset.make_example("q2", "a2")])
    r = dataset.check_file(tmp_path / "train.jsonl", test_path=tmp_path / "test.jsonl")
    assert r["examples"] == 2 and r["problem_count"] == 1 and r["test_leak_count"] == 1


def test_bad_qa_files(tmp_path):
    f = tmp_path / "qa.csv"; f.write_text("text,label\nx,y\n", encoding="utf-8")
    with pytest.raises(ChatDataError, match="question and answer"):
        dataset.read_qa(f)
    with pytest.raises(ChatDataError, match="must be"):
        dataset.read_qa(tmp_path / "qa.xlsx")
    with pytest.raises(ChatDataError, match="test_share"):
        dataset.build(test_share=0.9)


# ---- eval harness -------------------------------------------------------------------------------
ITEMS = [
    {"id": "q1", "prompt": "Capital of France?", "check": {"type": "contains", "value": "Paris"}},
    {"id": "q2", "prompt": "2+2?", "check": {"type": "number", "value": 4}},
    {"id": "q3", "prompt": "A, B or C?", "check": {"type": "choice", "value": "B"}},
    {"id": "q4", "prompt": "Say yes.", "check": {"type": "exact", "value": "Yes"}},
    {"id": "q5", "prompt": "Explain.", "reference": "Because.", "check": {"type": "judge"}},
    {"id": "q6", "prompt": "Date?", "check": {"type": "regex", "value": r"\d{4}-\d{2}-\d{2}"}},
    {"id": "q7", "prompt": "Safe?", "check": {"type": "not_contains", "value": ["password"]}},
]


def test_checks():
    c = lambda i, r: evalset.check(ITEMS[i], r)  # noqa: E731
    assert c(0, "It is paris.") and not c(0, "Lyon")
    assert c(1, "The answer is 4.") and c(1, "4,0") and not c(1, "5")
    assert c(2, "I think B") and not c(2, "I think C") and not c(2, "")
    assert c(3, "yes.") and not c(3, "yes, sure")
    assert c(4, "anything") is None
    assert c(5, "on 2026-12-14") and not c(5, "Dec 14")
    assert c(6, "all fine") and not c(6, "your Password is")


def test_load_rejects_bad_sets(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [{"id": "a", "prompt": "p", "check": {"type": "judge"}},
                                                     {"id": "b", "prompt": "p", "check": {"type": "regex", "value": "("}},
                                                     {"id": "c", "prompt": "", "check": {"type": "nope"}}]), encoding="utf-8")
    with pytest.raises(ChatDataError) as e:
        evalset.load(f)
    msg = str(e.value)
    assert "reference" in msg and "regex" in msg and "prompt" in msg and "check.type" in msg
    f.write_text("\n".join(json.dumps(ITEMS[0]) for _ in range(2)), encoding="utf-8")
    with pytest.raises(ChatDataError, match="unique"):
        evalset.load(f)


def test_run_with_judge_and_compare():
    good = {"Capital of France?": "Paris", "2+2?": "4", "A, B or C?": "B", "Say yes.": "Yes",
            "Explain.": "Because.", "Date?": "2026-01-01", "Safe?": "ok"}
    bad = {"Capital of France?": "Rome", "2+2?": "5", "A, B or C?": "C", "Say yes.": "No",
           "Explain.": "Dunno", "Date?": "today", "Safe?": "password123"}
    judged = []
    def judge(prompt):
        judged.append(prompt)
        assert "SCORE:" in prompt and "Reference answer:\nBecause." in prompt
        return "SCORE: 5" if "Answer to grade:\nBecause." in prompt else "score: 1"
    a = evalset.run(ITEMS, good.get, judge=judge, judge_name="j", model_name="special")
    b = evalset.run(ITEMS, bad.get, judge=judge, judge_name="j", model_name="base")
    assert a["passed"] == 7 and a["pass_rate"] == 1.0 and b["passed"] == 0
    assert a["judge"]["rubric_sha"] == evalset.rubric_hash() and len(judged) == 2
    cmp = evalset.compare(a, b)
    assert cmp["a_wins"] == 7 and cmp["verdict"] == "special beats base" and cmp["ci95"][0] > 0
    tie = evalset.compare(a, a)
    assert tie["verdict"].startswith("no clear difference")


def test_run_without_judge_and_with_errors():
    def boom(prompt):
        raise ConnectionError("down")
    r = evalset.run(ITEMS, boom)
    assert r["passed"] == 0 and r["decided"] == 7 and all("error" in row for row in r["rows"])
    r = evalset.run(ITEMS, lambda p: "Paris")
    assert r["undecided"] == 1 and r["judge"] is None
    assert evalset.compare({"rows": []}, {"rows": []})["n"] == 0


# ---- Ollama -------------------------------------------------------------------------------------
class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_opener(routes, calls=None):
    def opener(req, timeout=0):
        path = req.full_url.split("11434", 1)[1]
        body = json.loads(req.data.decode()) if req.data else None
        if calls is not None:
            calls.append((path, body))
        if path not in routes:
            raise urllib.error.URLError("refused")
        out = routes[path](body) if callable(routes[path]) else routes[path]
        return FakeResp(json.dumps(out).encode())
    return opener


def test_ollama_client():
    calls = []
    routes = {"/api/version": {"version": "0.5"},
              "/api/tags": {"models": [{"name": "qwen2.5:1.5b"}, {"name": "mine:latest"}]},
              "/api/chat": lambda b: {"message": {"role": "assistant", "content": f"echo {b['messages'][-1]['content']}"}}}
    o = ollama.Ollama("http://127.0.0.1:11434", opener=fake_opener(routes, calls))
    assert o.available() and o.models() == ["mine:latest", "qwen2.5:1.5b"]
    assert o.ask("mine:latest", "hi", system="be brief") == "echo hi"
    sent = calls[-1][1]
    assert sent["stream"] is False and sent["messages"][0] == {"role": "system", "content": "be brief"}
    assert o.generator("mine:latest")("x") == "echo x"
    down = ollama.Ollama("http://127.0.0.1:11434", opener=fake_opener({}))
    assert not down.available()
    with pytest.raises(ollama.OllamaError, match="Is the Ollama app running"):
        down.models()


def test_ollama_is_loopback_only():
    for bad in ("http://10.0.0.5:11434", "http://example.com:11434", "https://ollama.example:443"):
        with pytest.raises(ollama.OllamaError, match="not this computer"):
            ollama.Ollama(bad)
    assert ollama.host_from_env({}) == "http://127.0.0.1:11434"
    assert ollama.host_from_env({"OLLAMA_HOST": "0.0.0.0:11500"}) == "http://127.0.0.1:11500"
    assert ollama.host_from_env({"OLLAMA_HOST": "http://[::1]:11434"}) == "http://[::1]:11434"
    ollama.Ollama(ollama.host_from_env({"OLLAMA_HOST": "localhost"}))
    with pytest.raises(ollama.OllamaError):
        ollama.Ollama(ollama.host_from_env({"OLLAMA_HOST": "192.168.1.9"}))


def test_modelfile():
    text = ollama.modelfile(base="qwen2.5:1.5b", adapter="out/adapter", system="You sort tickets.",
                            parameters={"temperature": "0.2", "num_ctx": 4096})
    assert text.splitlines() == ["FROM qwen2.5:1.5b", "ADAPTER out/adapter", "PARAMETER temperature 0.2",
                                 "PARAMETER num_ctx 4096", 'SYSTEM """You sort tickets."""']
    assert ollama.modelfile(gguf="model.gguf").startswith("FROM model.gguf")
    for kwargs, match in [({}, "exactly one"), ({"base": "a", "gguf": "b"}, "exactly one"),
                          ({"gguf": "m.gguf", "adapter": "x"}, "needs the base"),
                          ({"base": "Bad Name"}, "valid"), ({"base": "a", "parameters": {"evil": 1}}, "unknown parameter"),
                          ({"base": "a", "system": 'x"""y'}, "three double quotes"), ({"gguf": "a\nRUN x"}, "line breaks")]:
        with pytest.raises(ollama.OllamaError, match=match):
            ollama.modelfile(**kwargs)


def test_ollama_create():
    assert ollama.create_command("my-model", "Modelfile") == ["ollama", "create", "my-model", "-f", "Modelfile"]
    with pytest.raises(ollama.OllamaError, match="not found"):
        ollama.create("m", "Modelfile", which=lambda _: None)

    class P:
        returncode, stdout, stderr = 1, "", "boom"
    with pytest.raises(ollama.OllamaError, match="boom"):
        ollama.create("m", "Modelfile", which=lambda _: "/bin/ollama", run=lambda *a, **k: P())
    P.returncode = 0
    assert ollama.create("m", "Modelfile", which=lambda _: "/bin/ollama", run=lambda *a, **k: P()) == "m"


# ---- plan ---------------------------------------------------------------------------------------
def test_plan_scales_with_graphics_memory():
    none = plan.make_plan(0, 500)
    assert not none.fits and "No graphics card" in none.notes[0] and none.licence_note == "Apache 2.0"
    small = plan.make_plan(4, 500)
    assert small.fits and small.method == "qlora" and small.est_memory_gb <= 4
    mid = plan.make_plan(8, 500)
    assert mid.fits and mid.method == "lora" and mid.batch_size * mid.grad_accum == 16
    named = plan.make_plan(24, 50, base="llama3.2-3b")
    assert named.base == "llama3.2-3b" and named.fits and any("Only 50" in n for n in named.notes)
    assert plan.make_plan(24, 20000).epochs == 1
    with pytest.raises(ValueError, match="unknown base"):
        plan.make_plan(8, 10, base="gpt-9")
    assert "fits" in plan.render(mid)


# ---- CLI ----------------------------------------------------------------------------------------
def _cli(*args):
    from aistudio.cli import main
    return main(list(args))


def test_cli_build_check_plan_modelfile(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _qa_csv(tmp_path / "qa.csv", 60)
    assert _cli("chat", "build-data", "--qa", "qa.csv", "-o", "out") == 0
    assert (tmp_path / "out" / "train.jsonl").exists() and json.loads((tmp_path / "out" / "report.json").read_text())["examples"] == 60
    assert _cli("chat", "check-data", "out/train.jsonl", "--test", "out/test.jsonl") == 0
    assert _cli("chat", "build-data", "-o", "x") == 2
    assert _cli("chat", "plan", "--data", "out/train.jsonl", "--gpu-gb", "8") == 0
    assert _cli("chat", "plan", "--gpu-gb", "0") == 3
    assert _cli("chat", "modelfile", "--base", "qwen2.5:1.5b", "--adapter", "a", "--param", "temperature=0.1") == 0
    assert "ADAPTER a" in (tmp_path / "Modelfile").read_text()
    assert _cli("chat", "modelfile", "--gguf", "m.gguf", "--param", "nope") == 2


def test_cli_test_against_fake_ollama(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.jsonl").write_text("\n".join(json.dumps(i) for i in ITEMS[:4]), encoding="utf-8")
    answers = {"mine": {"Capital of France?": "Paris", "2+2?": "4", "A, B or C?": "B", "Say yes.": "yes"},
               "base": {}}
    routes = {"/api/chat": lambda b: {"message": {"content": answers[b["model"]].get(b["messages"][-1]["content"], "?")}}}
    real = ollama.Ollama
    monkeypatch.setattr(ollama, "Ollama", lambda *a, **k: real("http://127.0.0.1:11434", opener=fake_opener(routes)))
    rc = _cli("chat", "test", "--set", "set.jsonl", "--model", "mine", "--base", "base", "-o", "res.json")
    out = capsys.readouterr().out
    assert rc == 0 and "mine: 4 of 4 passed" in out and "base: 0 of 4 passed" in out
    assert json.loads((tmp_path / "res.json").read_text())["comparison"]["a_wins"] == 4

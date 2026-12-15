"""The Studio's Chat page: two models side by side, and a test set run on both."""
import json
import time

from aistudio.chat.ollama import Ollama
from tests.test_chat import ITEMS, fake_opener
from tests.test_phase6_ui import _get, _post, _start

TOKEN = "tok123"
ANSWERS = {"mine:latest": {"Capital of France?": "Paris", "2+2?": "4"}, "qwen2.5:1.5b": {"Capital of France?": "Rome"}}


def _routes():
    return {"/api/version": {"version": "x"},
            "/api/tags": {"models": [{"name": m} for m in ANSWERS]},
            "/api/chat": lambda b: {"message": {"content": ANSWERS[b["model"]].get(b["messages"][-1]["content"], "no idea")}}}


def _server(tmp_path, routes=None, user="owner"):
    httpd, base = _start(tmp_path, TOKEN, user)
    httpd.RequestHandlerClass  # noqa: B018 - server is live
    app = _app(httpd)
    app.ollama = Ollama("http://127.0.0.1:11434", opener=fake_opener(_routes() if routes is None else routes))
    return httpd, base, app


def _app(httpd):
    # make_handler closes over the App; reach it through the handler's closure
    for cell in httpd.RequestHandlerClass.do_GET.__closure__ or ():
        if type(cell.cell_contents).__name__ == "App":
            return cell.cell_contents
    raise AssertionError("no app")


def test_chat_page_when_ollama_is_down(tmp_path):
    httpd, base, app = _server(tmp_path, routes={})
    try:
        code, body, _ = _get(base + "/chat")
        assert code == 200 and "Is the Ollama app running" in body and "ollama pull" in body
        assert "href='/chat'" in body
    finally:
        httpd.shutdown()


def test_ask_both_side_by_side(tmp_path):
    httpd, base, app = _server(tmp_path)
    try:
        code, body, _ = _get(base + "/chat")
        assert code == 200 and "mine:latest" in body and "Ask both" in body
        code, body = _post(base + "/chat", {"csrf": TOKEN, "a": "mine:latest", "b": "qwen2.5:1.5b",
                                            "prompt": "Capital of France?"})
        assert code == 200 and "Paris" in body and "Rome" in body
        code, body = _post(base + "/chat", {"csrf": "wrong", "a": "mine:latest", "prompt": "x"})
        assert code == 403
        code, body = _post(base + "/chat", {"csrf": TOKEN, "a": "mine:latest", "prompt": "x"}, origin="http://evil.test")
        assert code == 403
        code, body = _post(base + "/chat", {"csrf": TOKEN, "a": "not-there", "prompt": "x"})
        assert code == 200 and "is not one of the models" in body
        code, body = _post(base + "/chat", {"csrf": TOKEN, "a": "mine:latest", "prompt": "<script>x</script>"})
        assert "<script>x</script>" not in body and "&lt;script&gt;" in body
    finally:
        httpd.shutdown()


def test_run_test_set_on_both(tmp_path):
    tests = tmp_path / "chat" / "tests"
    tests.mkdir(parents=True)
    (tests / "basics.jsonl").write_text("\n".join(json.dumps(i) for i in ITEMS[:2]), encoding="utf-8")
    httpd, base, app = _server(tmp_path)
    try:
        code, body, _ = _get(base + "/chat")
        assert "basics.jsonl" in body and "Run test" in body
        code, body = _post(base + "/chat/test", {"csrf": TOKEN, "test": "basics.jsonl", "a": "mine:latest",
                                                 "b": "qwen2.5:1.5b"})
        assert code == 200 and "Reload this page" in body
        for _ in range(100):
            with app.lock:
                job = app.jobs.get("chat-basics.jsonl", {})
            if job.get("status") != "running":
                break
            time.sleep(0.05)
        assert job["status"] == "done", job
        code, body, _ = _get(base + "/chat")
        assert "mine:latest 100%" in body and "qwen2.5:1.5b 0%" in body
        saved = list((tmp_path / "chat" / "results").glob("basics-*.json"))
        assert len(saved) == 1 and json.loads(saved[0].read_text())["comparison"]["a_wins"] == 2
        code, body = _post(base + "/chat/test", {"csrf": TOKEN, "test": "../../etc/passwd", "a": "mine:latest",
                                                 "b": "qwen2.5:1.5b"})
        assert "choose a test set" in body
        code, body = _post(base + "/chat/test", {"csrf": TOKEN, "test": "basics.jsonl", "a": "mine:latest",
                                                 "b": "mine:latest"})
        assert "two different models" in body
    finally:
        httpd.shutdown()


def test_viewer_cannot_ask(tmp_path):
    roles = tmp_path / ".aistudio"
    roles.mkdir()
    (roles / "roles.json").write_text(json.dumps({"owner": "viewer"}), encoding="utf-8")
    httpd, base, app = _server(tmp_path)
    try:
        code, body = _post(base + "/chat", {"csrf": TOKEN, "a": "mine:latest", "prompt": "hi"})
        assert "Paris" not in body and "may not classify" in body
    finally:
        httpd.shutdown()

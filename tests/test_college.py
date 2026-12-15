"""Phase 6: lessons that look at your own work, challenges scored on a hidden test set, progress, the
completion page and the Studio's Learn pages."""
import json
import os

import pytest

from aistudio.college import challenges, lessons, progress
from aistudio.college.lessons import LessonError
from aistudio.presets import demo_records, get_preset, train_preset
from tests.test_phase6_ui import _get, _post, _start

TOKEN = "tok123"


def _train(root, preset, run, per_label=100):
    recs = demo_records(get_preset(preset), per_label=per_label, seed=0)
    data = root / f"{preset}.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    train_preset(preset, data, root / "runs" / run, seed=0)
    return data, root / "runs" / run


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("college")
    email_data, email_run = _train(root, "email-intent", "email")
    senti_data, senti_run = _train(root, "sentiment", "senti")
    return {"root": root, "email": email_run, "senti": senti_run, "email_data": email_data, "senti_data": senti_data}


def test_every_course_lesson_exists_and_reads_without_a_run():
    for course in lessons.COURSES.values():
        for lid in course["lessons"]:
            les = lessons.get_lesson(lid)
            assert les.title and les.idea and les.try_it
            assert lessons.look(lid) == []
    with pytest.raises(LessonError):
        lessons.get_lesson("nope")


def test_lessons_look_at_your_own_run_and_data(trained):
    found = lessons.look("overfitting", trained["senti"])
    assert any("epoch" in f for f in found)
    found = lessons.look("evaluation", trained["senti"])
    assert any("check set" in f for f in found)
    found = lessons.look("mistakes", trained["senti"], trained["senti_data"])
    assert any("right" in f for f in found)
    found = lessons.look("data", None, trained["senti_data"])
    assert any("examples" in f for f in found)


def test_data_lesson_spots_imbalance_and_duplicates(tmp_path):
    rows = [{"text": "same text here", "label": "a"}] * 40 + [{"text": f"other {i}", "label": "b"} for i in range(3)]
    f = tmp_path / "d.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    found = " ".join(lessons.look("data", None, f)).lower()
    assert "repeat" in found and "less than a third" in found


def test_challenge_passes_on_the_right_preset_and_beats_the_baseline(trained):
    res = challenges.check("spam-hour", trained["email"])
    assert res["passed"] and res["score"] >= 0.8 and res["score"] > res["baseline"] + 0.1
    assert res["examples"] == len(challenges.hidden_set(challenges.get_challenge("spam-hour")))


def test_challenge_refuses_a_run_with_the_wrong_labels(trained, tmp_path):
    with pytest.raises(LessonError, match="email-intent"):
        challenges.check("spam-hour", trained["senti"])
    with pytest.raises(LessonError, match="no result.json"):
        challenges.check("spam-hour", tmp_path)
    with pytest.raises(LessonError, match="no challenge"):
        challenges.get_challenge("nope")


def test_hidden_set_never_matches_the_scaffolded_demo_data():
    c = challenges.get_challenge("spam-hour")
    hidden = {r["text"] for r in challenges.hidden_set(c)}
    demo = {r["text"] for r in demo_records(get_preset(c.preset), per_label=200, seed=0)}
    assert len(hidden & demo) < len(hidden) * 0.05


def test_failed_check_gives_hints(tmp_path):
    # a barely-trained model: two examples per label
    _, run = _train(tmp_path, "email-intent", "tiny", per_label=2)
    res = challenges.check("spam-hour", run)
    if not res["passed"]:
        assert res["hints"]


def test_progress_and_completion_page(tmp_path, trained):
    root = tmp_path
    with pytest.raises(LessonError, match="isn't finished"):
        progress.completion_page(root, "ana")
    for lid in lessons.COURSES["foundations"]["lessons"]:
        progress.mark_lesson(root, "ana", lid)
    st = progress.course_status(root, "ana")
    assert st["lessons_left"] == [] and not st["complete"]
    fail = {"challenge": "spam-hour", "passed": False, "score": 0.4, "baseline": 0.2}
    progress.record_check(root, "ana", fail, "r1")
    ok = challenges.check("spam-hour", trained["email"])
    progress.record_check(root, "ana", ok, "email")
    progress.record_check(root, "ana", fail, "r2")  # a later failure doesn't undo a pass
    st = progress.course_status(root, "ana")
    assert st["complete"] and st["challenges_passed"]["spam-hour"]["run"] == "email"
    page = progress.completion_page(root, "ana")
    assert "not an accredited qualification" in page and "ana" in page and "spam-hour" in page
    rows = progress.class_view(root)
    assert rows[0]["user"] == "ana" and rows[0]["complete"]
    with pytest.raises(LessonError):
        progress.mark_lesson(root, "ana", "nope")


def test_completion_page_escapes_the_name(tmp_path, trained):
    for lid in lessons.COURSES["foundations"]["lessons"]:
        progress.mark_lesson(tmp_path, "<b>x</b>", lid)
    progress.record_check(tmp_path, "<b>x</b>", challenges.check("spam-hour", trained["email"]), "email")
    page = progress.completion_page(tmp_path, "<b>x</b>")
    assert "<b>x</b>" not in page and "&lt;b&gt;" in page


def _cli(args, cwd):
    from aistudio.cli import main
    old = os.getcwd()
    os.chdir(cwd)
    try:
        return main(args)
    finally:
        os.chdir(old)


def test_learn_cli(trained, capsys):
    root = trained["root"]
    assert _cli(["learn", "list"], root) == 0
    assert _cli(["learn", "lesson", "overfitting", "--run", str(trained["senti"])], root) == 0
    assert "What I see in yours" in capsys.readouterr().out
    assert _cli(["learn", "lesson", "nope"], root) == 2
    assert _cli(["learn", "check", "spam-hour", "--run", str(trained["senti"])], root) == 2
    assert _cli(["learn", "check", "spam-hour", "--run", str(trained["email"])], root) == 0
    for lid in lessons.COURSES["foundations"]["lessons"]:
        assert _cli(["learn", "done", lid], root) == 0
    assert _cli(["learn", "certificate", "-o", "done.html"], root) == 0
    assert "not an accredited qualification" in (root / "done.html").read_text(encoding="utf-8")
    log = (root / ".aistudio" / "audit.log").read_text(encoding="utf-8")
    assert "college.check" in log


def test_class_view_needs_configure(tmp_path):
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "trainer"}))
    assert _cli(["learn", "class"], tmp_path) == 3


def test_studio_learn_pages(trained):
    root = trained["root"]
    httpd, base = _start(root, TOKEN)
    try:
        code, body, _ = _get(base + "/learn")
        assert code == 200 and "href='/learn'" in body and "Challenges" in body
        code, body, _ = _get(base + "/learn?lesson=overfitting&run=senti")
        assert code == 200 and "What I see in yours" in body
        code, body, _ = _get(base + "/learn?lesson=nope")
        assert code == 400
        code, body, _ = _get(base + "/learn?lesson=data&data=../../etc/passwd")
        assert code == 400
        code, body = _post(base + "/learn/check", {"csrf": TOKEN, "challenge": "spam-hour", "run": "email"})
        assert code == 200 and "Passed." in body
        code, body = _post(base + "/learn/check", {"csrf": TOKEN, "challenge": "spam-hour", "run": "senti"})
        assert code == 200 and "email-intent" in body
        code, body = _post(base + "/learn/check", {"csrf": "wrong", "challenge": "spam-hour", "run": "email"})
        assert code == 403
        code, body = _post(base + "/learn/done", {"csrf": TOKEN, "lesson": "data"}, origin="http://evil.test")
        assert code == 403
        code, body = _post(base + "/learn/done", {"csrf": TOKEN, "lesson": "data"})
        assert code == 200 and "Marked as read" in body
        code, body, _ = _get(base + "/learn/class")
        assert code == 200 and "owner" in body
    finally:
        httpd.shutdown()


def test_studio_class_page_refuses_a_trainer(tmp_path):
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "trainer"}))
    httpd, base = _start(tmp_path, TOKEN)
    try:
        code, body, _ = _get(base + "/learn/class")
        assert code == 403
        code, body = _post(base + "/learn/done", {"csrf": TOKEN, "lesson": "data"})
        assert code == 200
    finally:
        httpd.shutdown()

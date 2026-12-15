"""Guided flow in the Studio: new project -> add examples -> label -> train and test -> use it."""
import functools
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pytest

from aistudio import guided
from tests.test_phase6_ui import _get, _post, _start
from tests.test_realproject import WORDS, fake_texts

TOKEN = "tok123"


def _multipart(url, fields, files=None):
    boundary = "----aistudiotest"
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for k, (fname, data) in (files or {}).items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                  "Content-Type: application/octet-stream\r\n\r\n".encode())
        out.write(data + b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(url, data=out.getvalue(), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def _csv(n_per_label=25):
    rows = ["text,label"] + [f"{t},{l}" for l in WORDS for t in fake_texts(l, n_per_label, 1)]
    return "\n".join(rows).encode()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("AISTUDIO_CACHE", str(tmp_path / "cache"))
    from aistudio import realproject
    monkeypatch.setattr(realproject, "experiment",
                        functools.partial(realproject.experiment, profiles=["baseline-fast"], seeds=[0, 1, 2]))
    httpd, base = _start(tmp_path, token=TOKEN)
    yield tmp_path, base, httpd.RequestHandlerClass
    httpd.shutdown()


def _wait_for_experiment(base, name, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, page, _ = _get(f"{base}/start/{name}")
        if "Latest run: done" in page or "Latest run: failed" in page:
            return page
        time.sleep(0.3)
    raise AssertionError("experiment did not finish")


def test_start_page_lists_steps_and_is_first_in_the_menu(studio):
    root, base, _ = studio
    code, page, _ = _get(f"{base}/start")
    assert code == 200 and "Start here" in page and "New project" in page
    assert page.index("href='/start'") < page.index("href='/'")
    code, page, _ = _get(f"{base}/")
    assert "href='/start'" in page


def test_full_guided_flow(studio):
    root, base, _ = studio
    code, page = _post(f"{base}/start/new", {"csrf": TOKEN, "name": "support", "task": "route mail",
                                             "labels": ",".join(WORDS)})
    assert code == 200 and "Project created" in page
    assert (root / "projects" / "support" / "project.json").exists()

    # add labelled examples from a CSV, and unlabelled ones by pasting
    code, page = _multipart(f"{base}/start/support/import", {"csrf": TOKEN, "label_col": "label"},
                            {"file": ("my data.csv", _csv())})
    assert code == 200 and "already labelled" in page, page
    code, page = _multipart(f"{base}/start/support/import",
                            {"csrf": TOKEN, "paste": "please refund my card mail me at a@b.com\nwhere is the parcel"})
    assert code == 200 and "Added 2 example(s) to label" in page and "personal detail(s) replaced" in page
    pool = (root / "projects" / "support" / "pool.jsonl").read_text()
    assert "a@b.com" not in pool

    # label one from the page
    rid = json.loads(pool.splitlines()[0])["id"]
    code, page = _post(f"{base}/start/support/label", {"csrf": TOKEN, "id": rid, "label": "billing"})
    assert code == 200 and "Saved as billing" in page

    # train and test
    code, page = _post(f"{base}/start/support/experiment", {"csrf": TOKEN})
    assert code == 200 and "started" in page
    page = _wait_for_experiment(base, "support")
    assert "Latest run: done" in page and "Result: the model" in page and "naive bayes" in page

    # try it
    code, page = _post(f"{base}/start/support/try", {"csrf": TOKEN, "text": "refund my invoice please"})
    assert code == 200 and "Answer:" in page

    # download the model bundle
    req = urllib.request.Request(f"{base}/start/support/export", method="POST",
                                 data=urllib.parse.urlencode({"csrf": TOKEN}).encode())
    with urllib.request.urlopen(req) as r:
        assert "attachment" in r.headers["Content-Disposition"] and r.headers["Content-Disposition"].endswith('.aisb"')
        assert len(r.read()) > 100

    # make it live, start the API, call it, stop it
    code, page = _post(f"{base}/start/support/live", {"csrf": TOKEN})
    assert code == 200 and "now the live model" in page, page
    code, page = _post(f"{base}/start/support/serve", {"csrf": TOKEN})
    assert code == 200 and "The API is running on http://127.0.0.1:" in page
    port = int(page.split("http://127.0.0.1:")[1].split(")")[0].split("<")[0].split(" ")[0])
    req = urllib.request.Request(f"http://127.0.0.1:{port}/predict", method="POST",
                                 data=json.dumps({"text": "refund my card"}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        assert json.loads(r.read())["model"] == "support"
    code, page = _post(f"{base}/start/support/stop", {"csrf": TOKEN})
    assert "The API is stopped" in page

    # a key is shown once and only its hash is stored
    code, page = _post(f"{base}/start/support/key", {"csrf": TOKEN})
    token = page.split("shown again: <code>")[1].split("</code>")[0]
    assert token and token not in (root / ".aistudio" / "api_keys.json").read_text()

    audit = (root / ".aistudio" / "audit.log").read_text()
    for action in ("project.init", "project.import", "project.experiment", "promote", "serve.start", "apikey.issue"):
        assert action in audit


def test_posts_need_the_form_token(studio):
    root, base, _ = studio
    code, _ = _post(f"{base}/start/new", {"csrf": "wrong", "name": "x", "labels": "a,b"})
    assert code == 403
    code, _ = _multipart(f"{base}/start/new", {"csrf": "wrong", "name": "x", "labels": "a,b"})
    assert code == 403
    assert not (root / "projects").exists()


def test_cross_origin_post_is_refused(studio):
    root, base, _ = studio
    code, _ = _post(f"{base}/start/new", {"csrf": TOKEN, "name": "x", "labels": "a,b"}, origin="http://evil.example")
    assert code == 403


def test_bad_names_and_unknown_projects(studio):
    root, base, _ = studio
    code, page = _post(f"{base}/start/new", {"csrf": TOKEN, "name": "../etc", "labels": "a,b"})
    assert code == 400 and "project name" in page
    code, page, _ = _get(f"{base}/start/nope")
    assert code == 400 and "unknown project" in page


def test_not_ready_and_not_trained_are_explained(studio):
    root, base, _ = studio
    _post(f"{base}/start/new", {"csrf": TOKEN, "name": "tiny", "labels": "a,b"})
    code, page = _post(f"{base}/start/tiny/experiment", {"csrf": TOKEN})
    assert code == 400 and "not ready yet" in page
    code, page = _post(f"{base}/start/tiny/live", {"csrf": TOKEN})
    assert code == 400 and "run the experiment first" in page


def test_viewer_cannot_change_anything(tmp_path, monkeypatch):
    (tmp_path / ".aistudio").mkdir()
    (tmp_path / ".aistudio" / "roles.json").write_text(json.dumps({"owner": "admin", "guest": "viewer"}))
    httpd, base = _start(tmp_path, token=TOKEN, user="guest")
    try:
        code, page = _post(f"{base}/start/new", {"csrf": TOKEN, "name": "x", "labels": "a,b"})
        assert code == 400 and "may not train" in page
    finally:
        httpd.shutdown()


def test_upload_types_and_zip_safety(tmp_path):
    with pytest.raises(guided.GuidedError):
        guided.safe_upload_name("evil.exe")
    assert guided.safe_upload_name("C:\\Users\\me\\My Mail.mbox").endswith("-My-Mail.mbox")
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../outside.txt", "x")
    with pytest.raises(guided.GuidedError, match="outside"):
        guided.unzip_safely(bad, tmp_path / "out")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("mail/billing/1.txt", "refund my card")
        z.writestr("mail/shipping/1.txt", "parcel is late")
    inner = guided.unzip_safely(good, tmp_path / "out2")
    assert inner.name == "mail" and (inner / "billing" / "1.txt").exists()


def test_zip_of_labelled_folders_imports(studio):
    root, base, _ = studio
    _post(f"{base}/start/new", {"csrf": TOKEN, "name": "folders", "labels": "billing,shipping"})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mail/billing/1.txt", "refund my card please")
        z.writestr("mail/shipping/1.txt", "the parcel is late")
    code, page = _multipart(f"{base}/start/folders/import", {"csrf": TOKEN}, {"file": ("mail.zip", buf.getvalue())})
    assert code == 200 and "2 already labelled" in page, page


def test_only_a_model_that_holds_up_goes_live():
    def s(m, nb, maj):
        return {"test": {"model": {"accuracy": m}, "naive_bayes": {"accuracy": nb}, "majority": {"accuracy": maj}}}
    assert guided.can_go_live(s(0.9, 0.8, 0.4))[0]
    assert guided.can_go_live(s(1.0, 1.0, 0.3))[0]          # a tie with naive Bayes is fine
    assert not guided.can_go_live(s(0.7, 0.8, 0.4))[0]
    assert not guided.can_go_live(s(0.4, 0.3, 0.4))[0]

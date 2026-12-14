"""The Studio's new pages: charts, data inspector, train, explain, compare, toolkit."""
import json
import time

from tests.test_phase6_ui import _get, _post, _project, _start


def _data(root):
    lines = [json.dumps({"id": str(i), "text": f"where is my parcel {i}" if i % 2 else f"refund my order {i}",
                         "label": "shipping" if i % 2 else "refund"}) for i in range(40)]
    lines.append(lines[0])  # one duplicate
    (root / "sample.jsonl").write_text("\n".join(lines), encoding="utf-8")


def test_new_pages_render_with_nav_and_no_scripts(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        for path in ["/", "/runs", "/train", "/data", "/predict", "/explain", "/compare", "/toolkit", "/audit"]:
            status, body, _ = _get(base + path)
            assert status == 200, path
            assert "<script" not in body and "Toolkit" in body
        _, body, _ = _get(base + "/runs/demo-run")
        assert "<polyline" in body and "val loss" in body
    finally:
        httpd.shutdown()


def test_data_inspector_reports_duplicates_and_blocks_traversal(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _data(root)
    httpd, base = _start(root)
    try:
        status, body, _ = _get(base + "/data?file=sample.jsonl")
        assert status == 200 and "1</b><span>duplicates" in body and "shipping" in body
        status, _, _ = _get(base + "/data?file=..%2F..%2Fetc%2Fpasswd")
        assert status == 400
    finally:
        httpd.shutdown()


def test_train_needs_token_and_trainer_role_and_runs(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _data(root)
    httpd, base = _start(root)
    try:
        form = {"preset": "support-ticket-router", "data": "sample.jsonl", "run": "ui-run", "seed": "0"}
        assert _post(base + "/train", {**form, "csrf": "bad"}, origin=base)[0] == 403
        assert _post(base + "/train", {**form, "csrf": "tok123"}, origin="http://evil.example")[0] == 403
        status, body = _post(base + "/train", {**form, "run": "../x", "csrf": "tok123"}, origin=base)
        assert status == 400 and "run name" in body
    finally:
        httpd.shutdown()


def test_viewer_cannot_train(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _data(root)
    (root / ".aistudio" / "roles.json").write_text(json.dumps({"viewer1": "viewer"}), encoding="utf-8")
    httpd, base = _start(root, user="viewer1")
    try:
        status, body = _post(base + "/train", {"preset": "x", "data": "sample.jsonl", "run": "r1", "csrf": "tok123"}, origin=base)
        assert status == 400 and "may not train" in body
        assert not (root / "runs" / "r1").exists()
    finally:
        httpd.shutdown()


def test_explain_shows_contributions_and_escapes(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    httpd, base = _start(root)
    try:
        status, body = _post(base + "/explain", {"run": "demo-run", "text": "<script>x</script> parcel", "csrf": "tok123"}, origin=base)
        assert status == 200 and "<script>x</script>" not in body and "predicted" in body
    finally:
        httpd.shutdown()


def test_compare_two_runs(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    import shutil
    shutil.copytree(root / "runs" / "demo-run", root / "runs" / "other")
    httpd, base = _start(root)
    try:
        status, body, _ = _get(base + "/compare?a=demo-run&b=other")
        assert status == 200 and "best val accuracy" in body
        assert _get(base + "/compare?a=..&b=other")[0] == 400
    finally:
        httpd.shutdown()


def test_train_through_the_ui_produces_a_run(tmp_path, monkeypatch):
    from aistudio.presets import scaffold
    root = _project(tmp_path, monkeypatch)
    scaffold("support-triage", root / "demo", per_label=30)
    data = next(p for p in (root / "demo").glob("*.jsonl")).relative_to(root).as_posix()
    httpd, base = _start(root)
    try:
        status, body = _post(base + "/train", {"preset": "support-triage", "data": data, "run": "ui-trained",
                                               "seed": "1", "csrf": "tok123"}, origin=base)
        assert status == 200 and "Training started" in body
        for _ in range(120):
            if (root / "runs" / "ui-trained" / "result.json").exists():
                break
            time.sleep(0.5)
        assert (root / "runs" / "ui-trained" / "result.json").exists()
        _, page, _ = _get(base + "/train")
        assert "ui-trained" in page
        assert "ui:ui-trained" in (root / ".aistudio" / "audit.log").read_text(encoding="utf-8")
    finally:
        httpd.shutdown()


def test_label_queue_saves_to_new_file_and_never_edits_source(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _data(root)
    src_before = (root / "sample.jsonl").read_text(encoding="utf-8")
    httpd, base = _start(root)
    try:
        status, body, _ = _get(base + "/label?run=demo-run&file=sample.jsonl&method=margin")
        assert status == 200 and "uncertainty" in body
        label = json.loads((root / "runs" / "demo-run" / "result.json").read_text(encoding="utf-8"))["labels"][0]
        form = {"file": "sample.jsonl", "run": "demo-run", "id": "3", "label": label, "csrf": "tok123"}
        assert _post(base + "/label", {**form, "csrf": "bad"}, origin=base)[0] == 403
        status, body = _post(base + "/label", form, origin=base)
        assert status == 200 and "Label saved" in body
        saved = (root / "labeled" / "sample.labeled.jsonl").read_text(encoding="utf-8")
        assert '"id": "3"' in saved
        assert _post(base + "/label", form, origin=base)[0] == 400  # no double label
        assert _post(base + "/label", {**form, "id": "4", "label": "not-a-label"}, origin=base)[0] == 400
        assert (root / "sample.jsonl").read_text(encoding="utf-8") == src_before
    finally:
        httpd.shutdown()


def test_sweep_validates_limits_and_runs(tmp_path, monkeypatch):
    from aistudio.presets import scaffold
    root = _project(tmp_path, monkeypatch)
    scaffold("support-triage", root / "demo", per_label=24)
    data = next(p for p in (root / "demo").glob("*.jsonl")).relative_to(root).as_posix()
    httpd, base = _start(root)
    try:
        f = {"preset": "support-triage", "data": data, "run": "t1", "lrs": "0.1, 0.3", "ngrams": "1, 2", "epochs": "2", "csrf": "tok123"}
        too_many = {**f, "lrs": "0.1,0.2,0.3,0.4,0.5,0.6,0.7"}  # 7 x 2 = 14 trials, over the limit of 12
        status, body = _post(base + "/sweep", too_many, origin=base)
        assert status == 400 and "too many" in body
        assert _post(base + "/sweep", {**f, "ngrams": "5"}, origin=base)[0] == 400
        assert _post(base + "/sweep", {**f, "csrf": "bad"}, origin=base)[0] == 403
        status, body = _post(base + "/sweep", f, origin=base)
        assert status == 200 and "Sweep started" in body
        out = root / "runs" / "sweep-t1" / "sweep.json"
        for _ in range(240):
            if out.exists():
                break
            time.sleep(0.5)
        rows = json.loads(out.read_text(encoding="utf-8"))
        assert len(rows) == 4 and rows[0]["best_val_loss"] <= rows[-1]["best_val_loss"]
        _, page, _ = _get(base + "/sweep")
        assert "trial-000" in page
    finally:
        httpd.shutdown()


def _scoreable(root):
    lines = [json.dumps({"id": str(i), "text": "where is my parcel tracking number" if i % 2 else "I want to return this jacket",
                         "label": "tracking" if i % 2 else "returns"}) for i in range(60)]
    (root / "val.jsonl").write_text("\n".join(lines), encoding="utf-8")


def test_calibration_page_shows_ece_and_diagram(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _scoreable(root)
    httpd, base = _start(root)
    try:
        status, body, _ = _get(base + "/calibration?run=demo-run&file=val.jsonl")
        assert status == 200 and "expected calibration error" in body and "reliability diagram" in body
        assert _get(base + "/calibration?run=demo-run&file=..%2Fx.jsonl")[0] == 400
        assert _get(base + "/calibration?run=..&file=val.jsonl")[0] == 400
    finally:
        httpd.shutdown()


def test_drift_reference_then_report(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _scoreable(root)
    httpd, base = _start(root)
    try:
        _, body, _ = _get(base + "/drift?run=demo-run&file=val.jsonl")
        assert "Save as reference" in body
        form = {"run": "demo-run", "file": "val.jsonl", "csrf": "tok123"}
        assert _post(base + "/drift", {**form, "csrf": "bad"}, origin=base)[0] == 403
        status, body = _post(base + "/drift", form, origin=base)
        assert status == 200 and "Reference saved" in body
        assert (root / "runs" / "demo-run" / "monitor_reference.json").exists()
        _, body, _ = _get(base + "/drift?run=demo-run&file=val.jsonl")
        assert "label_distribution" in body and "No alerts" in body
    finally:
        httpd.shutdown()


def test_viewer_cannot_save_reference(tmp_path, monkeypatch):
    root = _project(tmp_path, monkeypatch)
    _scoreable(root)
    (root / ".aistudio" / "roles.json").write_text(json.dumps({"v": "viewer"}), encoding="utf-8")
    httpd, base = _start(root, user="v")
    try:
        status, body = _post(base + "/drift", {"run": "demo-run", "file": "val.jsonl", "csrf": "tok123"}, origin=base)
        assert status == 400 and "may not train" in body
        assert not (root / "runs" / "demo-run" / "monitor_reference.json").exists()
    finally:
        httpd.shutdown()

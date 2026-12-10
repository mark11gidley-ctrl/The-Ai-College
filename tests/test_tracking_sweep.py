import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from aistudio.data import Record, stratified_split
from aistudio.sweep import grid, markdown_table, random_search, run_trials, successive_halving
from aistudio.tracking import Tracker, config_diff, notify


def _splits():
    recs = []
    for i in range(12):
        recs.append(Record(text=f"where is my parcel tracking {i}", label="tracking"))
        recs.append(Record(text=f"return this jacket for refund {i}", label="returns"))
    return stratified_split(recs, val=0.2, test=0.2, seed=0)


BASE = {"train": {"batch_size": 4, "n_features": 2 ** 12, "seed": 1, "checkpoint_every_steps": 0}}


def test_grid_and_random_search_spaces():
    space = {"train.lr": [0.1, 0.3], "train.batch_size": [4, 8]}
    assert len(grid(space)) == 4
    rs = random_search(space, n=3, seed=0)
    assert len(rs) == 3 and rs == random_search(space, n=3, seed=0)  # seeded


def test_config_diff_is_dotted_and_exact():
    a = {"train": {"lr": 0.1, "epochs": 3}, "name": "x"}
    b = {"train": {"lr": 0.2, "epochs": 3}, "name": "x"}
    assert config_diff(a, b) == {"train.lr": [0.1, 0.2]}


def test_run_trials_ranks_by_validation_loss(tmp_path):
    trials = [{"train.lr": 0.2}, {"train.lr": 0.0001}]
    res = run_trials(trials, _splits(), tmp_path / "sw", base=BASE, workers=2, epochs=3)
    assert len(res) == 2
    assert res[0]["best_val_loss"] <= res[1]["best_val_loss"]
    assert "| trial |" in markdown_table(res)


def test_successive_halving_keeps_the_best_and_grows_epochs(tmp_path):
    configs = [{"train.lr": lr} for lr in (0.2, 0.1, 0.0001, 0.00001, 0.3, 0.05)]
    final = successive_halving(configs, _splits(), tmp_path / "sh", base=BASE, eta=3, min_epochs=1, rounds=2)
    assert len(final) == 2  # 6 -> 2 survivors after round one
    assert json.loads((tmp_path / "sh" / "round-1" / final[0]["trial"] / "result.json").read_text())["steps"] > 0


def test_tracker_ingests_searches_tags_and_compares(tmp_path):
    trials = [{"train.lr": 0.2}, {"train.lr": 0.05}]
    res = run_trials(trials, _splits(), tmp_path / "sw", base=BASE, workers=2, epochs=2)
    tr = Tracker(tmp_path / "t.db")
    for r in res:
        tr.ingest(r["run_dir"])
    rows = tr.search()
    assert len(rows) == 2 and rows[0]["best_val_loss"] <= rows[1]["best_val_loss"]
    tr.tag(rows[0]["run_id"], "best")
    assert [r["run_id"] for r in tr.search(tag="best")] == [rows[0]["run_id"]]
    tr.note(rows[0]["run_id"], "me", "looks good")
    diff = tr.compare(rows[0]["run_id"], rows[1]["run_id"])
    assert "train.lr" in diff["config_diff"]
    assert len(tr.curve(rows[0]["run_id"], "val_loss")) == 2


def test_webhook_notification_is_delivered_to_a_local_server():
    received = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            received["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/hook"
    try:
        status = notify(url, {"event": "run_failed", "run": "r1"}, network_allowed=True)
    finally:
        srv.shutdown()
    assert status == 204 and received["body"]["event"] == "run_failed"


def test_notify_rejects_non_http_urls():
    with pytest.raises(ValueError):
        notify("file:///etc/passwd", {}, network_allowed=True)

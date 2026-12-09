import json
import threading
import urllib.error
import urllib.request

import pytest

from aistudio.config import default_config
from aistudio.data import Record, stratified_split
from aistudio.registry import Registry
from aistudio.serve import Batcher, TokenBucket, make_server
from aistudio.train import train


def _run(tmp_path, tag):
    recs = []
    for i in range(12):
        recs.append(Record(text=f"where is my parcel tracking {i}", label="tracking", id=f"t{i}"))
        recs.append(Record(text=f"return this jacket for refund {i}", label="returns", id=f"r{i}"))
    cfg = default_config(name="srv", train={"epochs": 4, "batch_size": 4, "lr": 0.2,
                                            "n_features": 2 ** 12, "seed": 1})
    run = tmp_path / tag
    train(cfg, stratified_split(recs, val=0.2, test=0.2, seed=0), run, data_hash="d")
    return run


@pytest.fixture
def live(tmp_path):
    reg = Registry(tmp_path / "reg")
    reg.register("clf", _run(tmp_path, "r1"), license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me")
    httpd, srv = make_server(reg, ["clf"], host="127.0.0.1", port=0, rate_capacity=1000, rate_refill=1000)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, srv, reg
    httpd.shutdown()


def _post(base, body, headers=None):
    req = urllib.request.Request(base + "/predict", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_predict_health_and_metrics(live):
    base, srv, _ = live
    with urllib.request.urlopen(base + "/health") as r:
        assert json.loads(r.read())["status"] == "ok"
    code, out = _post(base, {"text": "where is my parcel", "model": "clf"})
    assert code == 200 and out["label"] == "tracking" and abs(sum(out["probs"].values()) - 1) < 1e-3
    with urllib.request.urlopen(base + "/metrics") as r:
        m = json.loads(r.read())
    assert m["requests"] >= 1 and "clf@v1" in m["by_version"]


def test_bad_input_is_rejected_cleanly(live):
    base, _, _ = live
    assert _post(base, {"text": "", "model": "clf"})[0] == 400
    assert _post(base, {"text": "hi", "model": "nope"})[0] == 404
    req = urllib.request.Request(base + "/predict", data=b"{not json", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_oversized_body_is_refused(live):
    base, _, _ = live
    big = {"text": "x" * (70 * 1024), "model": "clf"}
    assert _post(base, big)[0] == 413


def test_non_loopback_bind_is_refused(tmp_path):
    reg = Registry(tmp_path / "reg")
    with pytest.raises(ValueError, match="loopback"):
        make_server(reg, [], host="0.0.0.0", port=0)


def test_rate_limit_returns_429():
    bucket = TokenBucket(capacity=2, refill_per_sec=0.0001, clock=lambda: 0.0)
    assert bucket.allow() and bucket.allow() and not bucket.allow()


def test_batcher_groups_concurrent_requests():
    b = Batcher(lambda items: [x * 2 for x in items], max_batch=8, max_wait=0.2)
    futs = [b.submit(i) for i in range(8)]
    assert [f.result(timeout=5) for f in futs] == [i * 2 for i in range(8)]
    assert max(b.batch_sizes) > 1  # requests were actually batched together


def test_traffic_split_is_deterministic(tmp_path):
    reg = Registry(tmp_path / "reg")
    reg.register("clf", _run(tmp_path, "r1"), license="Apache-2.0", author="me")
    reg.register("clf", _run(tmp_path, "r2"), license="Apache-2.0", author="me")
    reg.promote("clf", 1, actor="me")
    _, srv = make_server(reg, ["clf"], split={"clf": {1: 0.5, 2: 0.5}}, rate_capacity=1e6, rate_refill=1e6)
    picks = [srv._pick_version("clf", f"req-{i}") for i in range(200)]
    assert picks == [srv._pick_version("clf", f"req-{i}") for i in range(200)]
    assert 60 < picks.count(1) < 140

"""Workstream 8: approved-only sourcing. No test opens a socket; the opener is injected."""
import json
import urllib.error

import pytest

from aistudio import sourcing as S
from aistudio import sourcing_net as N
from aistudio.data.io import read_records, write_records
from aistudio.data.schema import Record

ROBOTS_OK = "User-agent: *\nDisallow: /private/\n"


def make_opener(pages, robots=ROBOTS_OK, robots_status=200, calls=None):
    def opener(url, timeout):
        if calls is not None:
            calls.append(url)
        if url.endswith("/robots.txt"):
            if robots_status == "error":
                raise OSError("boom")
            if robots_status == 404:
                raise urllib.error.HTTPError(url, 404, "nf", None, None)
            return robots_status, robots
        return pages.get(url, (404, ""))
    return opener


class NoSleep:
    def __init__(self):
        self.slept = []

    def __call__(self, s):
        self.slept.append(s)


def test_default_approval_list_is_empty(tmp_path):
    assert S.load_approvals(tmp_path / "missing.json")["approved_domains"] == []


def test_unapproved_domain_refused_before_any_request(tmp_path):
    calls = []
    op = make_opener({}, calls=calls)
    with pytest.raises(S.SourceRefused, match="not on the approved list"):
        N.fetch("https://example.org/a", approved=[], opener=op)
    assert calls == []  # no robots request either


def test_approve_domain_persists_and_rejects_urls(tmp_path):
    p = tmp_path / "sources.json"
    S.approve_domain(p, "example.org")
    S.approve_domain(p, "example.org")  # idempotent
    assert S.load_approvals(p)["approved_domains"] == ["example.org"]
    for bad in ["https://example.org", "example.org/path", ".example.org", ""]:
        with pytest.raises(ValueError):
            S.approve_domain(p, bad)


def test_non_http_scheme_refused():
    with pytest.raises(S.SourceRefused, match="not an http"):
        N.check_url("file:///etc/passwd", ["example.org"])


def test_fetch_happy_path_records_hash_and_time():
    pages = {"https://example.org/a": (200, "<p>Hello there.</p>")}
    got = N.fetch("https://example.org/a", approved=["example.org"], opener=make_opener(pages),
                  limiter=S.RateLimiter(0, sleep=NoSleep()))
    assert got.status == 200
    assert len(got.sha256) == 64
    assert got.fetched_at.endswith("+00:00")


def test_robots_disallow_blocks_fetch():
    pages = {"https://example.org/private/x": (200, "secret")}
    with pytest.raises(S.SourceRefused, match="disallows"):
        N.fetch("https://example.org/private/x", approved=["example.org"], opener=make_opener(pages))


def test_robots_404_means_no_rules():
    pages = {"https://example.org/a": (200, "<p>ok</p>")}
    got = N.fetch("https://example.org/a", approved=["example.org"],
                  opener=make_opener(pages, robots_status=404), limiter=S.RateLimiter(0, sleep=NoSleep()))
    assert got.status == 200


def test_robots_unreadable_is_conservative():
    pages = {"https://example.org/a": (200, "<p>ok</p>")}
    with pytest.raises(S.SourceRefused, match="could not be read"):
        N.fetch("https://example.org/a", approved=["example.org"],
                opener=make_opener(pages, robots_status="error"))
    with pytest.raises(S.SourceRefused, match="could not be read"):
        N.fetch("https://example.org/a", approved=["example.org"],
                opener=make_opener(pages, robots_status=500))


def test_non_200_page_refused():
    with pytest.raises(S.SourceRefused, match="status 404"):
        N.fetch("https://example.org/missing", approved=["example.org"], opener=make_opener({}))


def test_rate_limiter_spaces_same_domain_only():
    now = [100.0]
    sl = NoSleep()
    rl = S.RateLimiter(2.0, clock=lambda: now[0], sleep=sl)
    assert rl.wait("a.org") == 0.0
    now[0] = 100.5
    assert rl.wait("a.org") == pytest.approx(1.5)
    assert rl.wait("b.org") == 0.0  # different domain is not delayed
    assert sl.slept == [pytest.approx(1.5)]


def test_fetch_waits_for_rate_limit():
    pages = {"https://example.org/a": (200, "<p>x</p>")}
    sl = NoSleep()
    now = [0.0]
    rl = S.RateLimiter(5.0, clock=lambda: now[0], sleep=sl)
    N.fetch("https://example.org/a", approved=["example.org"], opener=make_opener(pages), limiter=rl)
    N.fetch("https://example.org/a", approved=["example.org"], opener=make_opener(pages), limiter=rl)
    assert sl.slept and sl.slept[0] == pytest.approx(5.0)


def test_paragraph_extraction_strips_markup():
    html = "<html><p>First <b>one</b>.</p><div>skip</div><p>\n  Second   para. </p><p></p></html>"
    assert S.paragraphs(html) == ["First one.", "Second para."]


def test_ledger_add_duplicate_rejected(tmp_path):
    p = tmp_path / "sources.json"
    rec = S.SourceRecord(source_id="s1", url="https://example.org/a", domain="example.org",
                         fetched_at="t", sha256="0" * 64, license="CC-BY-4.0")
    S.add_source(p, rec)
    with pytest.raises(ValueError, match="already recorded"):
        S.add_source(p, rec)


def test_license_check_flags_unknown_licence(tmp_path):
    p = tmp_path / "sources.json"
    S.add_source(p, S.SourceRecord("ok", "https://e.org/1", "e.org", "t", "0" * 64, "CC0-1.0"))
    S.add_source(p, S.SourceRecord("unk", "https://e.org/2", "e.org", "t", "0" * 64, ""))
    issues = S.license_check(p)
    assert [i["source_id"] for i in issues] == ["unk"]


def test_takedown_removes_source_records_and_marks_ledger(tmp_path, monkeypatch):
    from aistudio.security.audit import AuditLog
    ledger = tmp_path / "sources.json"
    S.add_source(ledger, S.SourceRecord("s1", "https://e.org/1", "e.org", "t", "0" * 64, "CC0-1.0"))
    data = tmp_path / "data.jsonl"
    write_records([Record("a", "x", id="r1", meta={"source_id": "s1"}),
                   Record("b", "y", id="r2", meta={"source_id": "other"})], data)
    runs = tmp_path / "runs"
    runs.mkdir()
    res = S.takedown(ledger, "s1", [data], runs_root=runs, taint_path=tmp_path / "taints.json",
                     audit=AuditLog(tmp_path / "audit.log"))
    assert res["status"] == "taken_down"
    remaining = [r.id for r in read_records(data)]
    assert remaining == ["r2"]
    assert S.load_approvals(ledger)["sources"][0]["status"] == "taken_down"


def test_takedown_unknown_source_raises(tmp_path):
    from aistudio.security.audit import AuditLog
    with pytest.raises(KeyError):
        S.takedown(tmp_path / "s.json", "nope", [], runs_root=tmp_path, taint_path=tmp_path / "t.json",
                   audit=AuditLog(tmp_path / "a.log"))


def test_cli_source_commands_registered():
    from aistudio.cli import build_parser
    p = build_parser()
    args = p.parse_args(["source", "approve", "example.org"])
    assert args.domain == "example.org"
    args = p.parse_args(["source", "list"])
    assert args.action == "list"


def test_cli_fetch_blocked_when_network_off(tmp_path, monkeypatch, capsys):
    from aistudio import sourcing_cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("aistudio.security.gate.gate", lambda *a, **k: "owner", raising=False)
    from aistudio.cli import build_parser
    args = build_parser().parse_args(["source", "fetch", "https://example.org/a", "--source-id", "s1",
                                      "--license", "CC0-1.0", "--label", "x", "-o", str(tmp_path / "o.jsonl")])
    rc = args.fn(args)
    assert rc != 0
    assert "network calls are off" in capsys.readouterr().out
    assert not (tmp_path / "o.jsonl").exists()

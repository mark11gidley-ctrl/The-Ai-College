import pytest

from aistudio.providers import BudgetExhausted, ProviderClient, TransientError
from aistudio.security.classify import PolicyError


def _client(tmp_path, transport, budget=10_000, sleep=lambda s: None, **kw):
    return ProviderClient("acme", transport, price_in_per_mtok=1.0, price_out_per_mtok=2.0,
                          monthly_token_budget=budget, usage_log=tmp_path / "usage.jsonl",
                          cache_dir=tmp_path / "cache", sleep=sleep, **kw)


def test_usage_and_cost_are_recorded(tmp_path):
    c = _client(tmp_path, lambda p, m: ("hi", 1_000_000, 500_000))
    text, u = c.call("hello")
    assert text == "hi" and u.cost == pytest.approx(1.0 + 1.0)
    row = (tmp_path / "usage.jsonl").read_text().splitlines()[0]
    assert '"tokens_in": 1000000' in row


def test_transient_errors_are_retried_with_backoff(tmp_path):
    calls, waits = {"n": 0}, []
    def flaky(p, m):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("429")
        return ("ok", 10, 5)
    c = _client(tmp_path, flaky, sleep=waits.append)
    assert c.call("x")[0] == "ok"
    assert waits == [0.5, 1.0]  # exponential backoff


def test_retries_give_up_after_the_limit(tmp_path):
    def always(p, m):
        raise TransientError("down")
    c = _client(tmp_path, always, max_retries=2)
    with pytest.raises(TransientError):
        c.call("x")


def test_monthly_budget_blocks_before_the_call(tmp_path):
    seen = []
    c = _client(tmp_path, lambda p, m: seen.append(p) or ("x", 5, 5), budget=50)
    with pytest.raises(BudgetExhausted):
        c.call("a" * 400)
    assert seen == []  # nothing sent when the estimate exceeds the budget


def test_cache_is_opt_in_and_costs_nothing_on_hit(tmp_path):
    n = {"calls": 0}
    def t(p, m):
        n["calls"] += 1
        return ("cached answer", 20, 10)
    c = _client(tmp_path, t)
    c.call("same prompt", use_cache=True)
    text, u = c.call("same prompt", use_cache=True)
    assert text == "cached answer" and u.cached and u.cost == 0 and n["calls"] == 1
    c.call("same prompt")  # not opted in: sends again
    assert n["calls"] == 2


def test_sensitive_data_cannot_be_sent(tmp_path):
    c = _client(tmp_path, lambda p, m: ("x", 1, 1))
    with pytest.raises(PolicyError):
        c.call("secret", dataset_meta={"classification": "sensitive", "allow_remote": False})

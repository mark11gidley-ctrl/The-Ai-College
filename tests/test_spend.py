import json

import pytest

from aistudio.spend import Ledger, estimate_cost


def test_estimate_is_hours_times_rate_plus_tokens_times_price():
    e = estimate_cost(hours=2, hourly_rate=0.5, tokens=2_000_000, price_per_mtok=3.0)
    assert e == {"compute": 1.0, "api": 6.0, "total": 7.0}


def test_negative_inputs_are_rejected():
    with pytest.raises(ValueError):
        estimate_cost(hours=-1)


def test_local_actions_always_allowed(tmp_path):
    led = Ledger(tmp_path / "s.json")
    assert led.check(estimate_cost()).allowed


def test_paid_action_refused_when_it_would_exceed_category_cap(tmp_path):
    led = Ledger(tmp_path / "s.json")
    d = led.check(estimate_cost(hours=10, hourly_rate=3.0))  # $30 > $25 compute cap
    assert not d.allowed and "compute cap" in d.reason


def test_running_total_blocks_next_action_at_cap(tmp_path):
    led = Ledger(tmp_path / "s.json")
    led.record("compute", 25.0, "first job")
    assert not led.check(estimate_cost(hours=1, hourly_rate=0.01)).allowed
    assert led.status()["categories"]["compute"]["blocked"]


@pytest.mark.parametrize("spent, alert", [(12.4, None), (12.5, 0.5), (20.0, 0.8), (25.0, 1.0)])
def test_alert_levels_at_50_80_100_percent(tmp_path, spent, alert):
    led = Ledger(tmp_path / "s.json")
    led.record("compute", spent)
    assert led.status()["categories"]["compute"]["alert_at"] == alert


def test_ledger_persists_and_rejects_unknown_category(tmp_path):
    path = tmp_path / "s.json"
    Ledger(path).record("api", 1.25, "gpt test")
    assert Ledger(path).spent("api") == 1.25
    with pytest.raises(ValueError):
        Ledger(path).record("bitcoin", 1.0)
    assert json.loads(path.read_text())["entries"][0]["note"] == "gpt test"

"""Cost estimates before paid or remote work, a hard stop at the monthly budget, and a fixture-backed
provider so hosted-provider code can be tested without a network or an account.

Token counts are estimated as characters / 4 (the same rule the provider client uses). Estimates are
for planning and for the stop check; the provider's own usage numbers are what get recorded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aistudio.providers import BudgetExhausted, ProviderClient


def estimate(prompts: list[str], *, max_tokens: int, price_in_per_mtok: float,
             price_out_per_mtok: float) -> dict:
    tin = sum(len(p) // 4 for p in prompts)
    tout = max_tokens * len(prompts)
    cost = tin / 1e6 * price_in_per_mtok + tout / 1e6 * price_out_per_mtok
    return {"calls": len(prompts), "tokens_in": tin, "tokens_out_max": tout, "cost_max": round(cost, 6)}


def preflight(client: ProviderClient, prompts: list[str], *, max_tokens: int = 256) -> dict:
    """Refuses before any call if the whole batch would pass the monthly token budget."""
    est = estimate(prompts, max_tokens=max_tokens, price_in_per_mtok=client.price_in,
                   price_out_per_mtok=client.price_out)
    needed = est["tokens_in"] + est["tokens_out_max"]
    used = client._used_this_month()
    if used + needed > client.budget:
        raise BudgetExhausted(f"{client.name}: this batch needs up to {needed} tokens; "
                              f"{client.budget - used} remain this month")
    return {**est, "tokens_budget_remaining": client.budget - used - needed}


def _key(prompt: str, max_tokens: int) -> str:
    return hashlib.sha256(f"{max_tokens}|{prompt}".encode("utf-8")).hexdigest()


def record_fixtures(path: str | Path, pairs: list[tuple[str, str, int, int]], max_tokens: int = 256) -> int:
    """Write recorded responses: (prompt, text, tokens_in, tokens_out) per prompt."""
    fixtures = {_key(p, max_tokens): {"text": t, "tokens_in": ti, "tokens_out": to} for p, t, ti, to in pairs}
    Path(path).write_text(json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(fixtures)


def fixture_transport(path: str | Path):
    """A transport for ProviderClient that replays recorded responses. An unrecorded prompt is an error,
    never a guess, so tests fail loudly if the code asks for something nobody recorded."""
    fixtures = json.loads(Path(path).read_text(encoding="utf-8"))

    def call(prompt: str, max_tokens: int) -> tuple[str, int, int]:
        hit = fixtures.get(_key(prompt, max_tokens))
        if hit is None:
            raise KeyError("prompt has no recorded fixture; record it before running offline")
        return hit["text"], hit["tokens_in"], hit["tokens_out"]

    return call

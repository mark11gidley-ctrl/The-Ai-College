"""Hosted-API adapter: per-provider monthly token budget, retries with backoff, opt-in response cache,
and usage and cost recorded for every call.

The transport is injected: a callable (prompt, max_tokens) -> (text, tokens_in, tokens_out). No
provider is wired in, because this environment has no network and no API account. Data is checked
against its classification before it can leave the machine.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from aistudio.security.classify import check_remote


class TransientError(RuntimeError):
    """Raise from a transport for errors worth retrying (timeouts, 429, 5xx)."""


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class Usage:
    provider: str
    tokens_in: int
    tokens_out: int
    cost: float
    cached: bool


class ProviderClient:
    def __init__(self, name: str, transport: Callable[[str, int], tuple[str, int, int]], *,
                 price_in_per_mtok: float, price_out_per_mtok: float, monthly_token_budget: int,
                 usage_log: str | Path, cache_dir: str | Path | None = None,
                 sleep: Callable[[float], None] = time.sleep, max_retries: int = 3, backoff: float = 0.5):
        self.name = name
        self.transport = transport
        self.price_in = price_in_per_mtok
        self.price_out = price_out_per_mtok
        self.budget = monthly_token_budget
        self.usage_log = Path(usage_log)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.sleep = sleep
        self.max_retries = max_retries
        self.backoff = backoff

    # ---- usage ---------------------------------------------------------
    def _used_this_month(self) -> int:
        if not self.usage_log.exists():
            return 0
        month = time.strftime("%Y-%m")
        total = 0
        for line in self.usage_log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["provider"] == self.name and row["month"] == month:
                total += row["tokens_in"] + row["tokens_out"]
        return total

    def _record(self, u: Usage) -> None:
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        row = {"provider": u.provider, "tokens_in": u.tokens_in, "tokens_out": u.tokens_out,
               "cost": round(u.cost, 6), "cached": u.cached, "month": time.strftime("%Y-%m")}
        with self.usage_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def cost_of(self, tokens_in: int, tokens_out: int) -> float:
        return tokens_in / 1e6 * self.price_in + tokens_out / 1e6 * self.price_out

    # ---- call ----------------------------------------------------------
    def call(self, prompt: str, *, max_tokens: int = 256, use_cache: bool = False,
             dataset_meta: dict | None = None) -> tuple[str, Usage]:
        if dataset_meta is not None:
            check_remote(dataset_meta)  # sensitive or disallowed data never leaves the machine
        key = hashlib.sha256(f"{self.name}|{max_tokens}|{prompt}".encode("utf-8")).hexdigest()
        if use_cache and self.cache_dir:
            hit = self.cache_dir / f"{key}.json"
            if hit.exists():
                text = json.loads(hit.read_text(encoding="utf-8"))["text"]
                usage = Usage(self.name, 0, 0, 0.0, cached=True)
                self._record(usage)
                return text, usage

        estimate = len(prompt) // 4 + max_tokens
        if self._used_this_month() + estimate > self.budget:
            raise BudgetExhausted(f"{self.name}: monthly token budget {self.budget} would be exceeded")

        attempt = 0
        while True:
            try:
                text, tin, tout = self.transport(prompt, max_tokens)
                break
            except TransientError:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                self.sleep(self.backoff * (2 ** (attempt - 1)))

        usage = Usage(self.name, tin, tout, self.cost_of(tin, tout), cached=False)
        self._record(usage)
        if use_cache and self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps({"text": text}), encoding="utf-8")
        return text, usage

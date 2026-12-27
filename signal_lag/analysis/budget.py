"""Hard dollar cap on Claude spend.

Every Claude call RESERVES a pessimistic cost estimate before it is sent and settles to
the real cost (from the API's usage numbers) afterwards. A call whose reservation doesn't
fit under the cap is never sent. Set ``SIGNAL_LAG_SPEND_FILE`` to share one running total
between the steps of a workflow.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger("signal_lag.budget")

DEFAULT_CAP_USD = 4.50

# $ per 1M tokens (input, output). Unknown models are priced as the dearest one here.
PRICES = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
HAIKU_LONG = (0.50, 2.50)       # claude-haiku-5-5 prompts above 100k tokens
SEARCH_FEE = 0.01               # $10 per 1,000 web searches
SEARCH_RESULT_TOKENS = 15_000   # pessimistic size of one search's results


def price(model: str, prompt_tokens: float = 0) -> tuple[float, float]:
    if model == "claude-haiku-5-5" and prompt_tokens > 100_000:
        return HAIKU_LONG
    return PRICES.get(model) or max(PRICES.values())


def estimate(model: str, chars: int, max_tokens: int, searches: int = 0) -> float:
    """Pessimistic cost: 3 chars/token, full output, and every search re-read each step."""
    base = chars / 3
    tokens = base * (searches + 1) + SEARCH_RESULT_TOKENS * searches * (searches + 1) / 2
    pin, pout = price(model, tokens)
    return (tokens * pin + max_tokens * pout) / 1e6 + searches * SEARCH_FEE


def _tokens_cost(u, model: str) -> float:
    def n(k):
        return getattr(u, k, None) or 0
    write, read = n("cache_creation_input_tokens"), n("cache_read_input_tokens")
    pin, pout = price(model, n("input_tokens") + write + read)
    return ((n("input_tokens") + 2 * write + 0.1 * read) * pin
            + n("output_tokens") * pout) / 1e6


def actual(model: str, usage) -> float:
    """Cost of a finished call. Takes the larger of the total and per-iteration sums."""
    cost = max(_tokens_cost(usage, model),
               sum(_tokens_cost(i, model) for i in (getattr(usage, "iterations", None) or [])))
    st = getattr(usage, "server_tool_use", None)
    return cost + (getattr(st, "web_search_requests", None) or 0) * SEARCH_FEE


class Budget:
    def __init__(self, cap: float, path: str | None = None):
        self.cap, self.path = cap, Path(path) if path else None
        self.spent = self.reserved = 0.0
        self.calls = self.refused = self.failed = 0
        self._cv = threading.Condition()
        if self.path and self.path.exists():
            # A corrupt total must not reset the cap, so let a parse error propagate.
            d = json.loads(self.path.read_text())
            self.spent, self.calls = float(d["spent_usd"]), int(d["calls"])

    def reserve(self, amount: float) -> bool:
        """Hold ``amount``; waits for in-flight calls to settle before giving up."""
        with self._cv:
            while self.spent + self.reserved + amount > self.cap:
                if self.reserved <= 1e-9 or self.spent + amount > self.cap:
                    self.refused += 1
                    log.warning("Budget: call skipped (needs up to $%.2f; $%.2f of $%.2f spent)",
                                amount, self.spent, self.cap)
                    return False
                self._cv.wait()
            self.reserved += amount
            return True

    def settle(self, amount: float, cost: float, ok: bool = True) -> None:
        with self._cv:
            self.reserved = max(0.0, self.reserved - amount)
            self.spent += cost
            self.calls += ok
            self.failed += not ok
            if self.path:
                self.path.write_text(json.dumps(
                    {"spent_usd": round(self.spent, 4), "calls": self.calls}))
            self._cv.notify_all()


_budget: Budget | None = None
_lock = threading.Lock()


def get() -> Budget:
    """The process-wide budget. There is always a cap, even when nothing configures one."""
    global _budget
    with _lock:
        if _budget is None:
            _budget = Budget(float(os.getenv("SIGNAL_LAG_CLAUDE_BUDGET_USD") or DEFAULT_CAP_USD),
                             os.getenv("SIGNAL_LAG_SPEND_FILE"))
        return _budget

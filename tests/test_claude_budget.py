import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import pytest

from signal_lag import claude_schedule as cs
from signal_lag.analysis import budget, llm


@pytest.fixture
def api(monkeypatch):
    """A fake anthropic SDK; tests set ``api.reply`` and read ``api.sent``."""
    anthropic = pytest.importorskip("anthropic")
    state = NS(sent=[], reply=None)

    def create(**kw):
        state.sent.append(kw)
        return state.reply(kw)

    class Client:
        def __init__(self, **kw):
            self.messages = NS(create=create)

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    return state


def use(monkeypatch, cap, path=None):
    b = budget.Budget(cap, path)
    monkeypatch.setattr(budget, "_budget", b)
    return b


def reply(inp=1000, out=1000, searches=0, stop="end_turn"):
    return NS(content=[NS(type="text", text="hi")], stop_reason=stop,
              usage=NS(input_tokens=inp, output_tokens=out,
                       server_tool_use=NS(web_search_requests=searches)))


def test_stops_sending_before_cap(api, monkeypatch):
    b = use(monkeypatch, 1.0)
    api.reply = lambda kw: reply(inp=0, out=8000)            # $0.20, the full reservation
    for _ in range(50):
        llm.call_claude("s", "u", "k")
    assert 0 < len(api.sent) < 50 and b.spent <= 1.0 and b.refused


def test_parallel_calls_cannot_overshoot(api, monkeypatch):
    b = use(monkeypatch, 1.0)
    api.reply = lambda kw: reply(inp=0, out=8000)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: llm.call_claude("s", "u", "k"), range(40)))
    assert b.spent <= 1.0 and b.reserved == pytest.approx(0)


def test_search_calls_use_capped_cheaper_model(api, monkeypatch):
    b = use(monkeypatch, 5)
    api.reply = lambda kw: reply(100_000, 1000, searches=3)
    llm.call_claude("s", "u", "k", tools=[{"type": "web_search_20260209", "name": "web_search"}])
    assert api.sent[0]["model"] == llm.SEARCH_MODEL
    assert api.sent[0]["tools"][0]["max_uses"] == llm.MAX_SEARCHES
    assert b.spent == pytest.approx(0.2 + 0.01 + 0.03)


def test_rejected_call_is_free_but_timeout_counts(api, monkeypatch):
    import anthropic
    b = use(monkeypatch, 5)

    def rejected(kw):
        raise ValueError("400")
    api.reply = rejected
    assert llm.call_claude("s", "u", "k") is None and b.spent == 0

    def timeout(kw):
        raise anthropic.APITimeoutError(request=None)
    api.reply = timeout
    assert llm.call_claude("s", "u", "k") is None and b.spent > 0


def test_spend_is_shared_between_processes(tmp_path):
    p = tmp_path / "s.json"
    a = budget.Budget(5, str(p))
    a.reserve(1); a.settle(1, 0.7)
    assert budget.Budget(5, str(p)).spent == pytest.approx(0.7)


def test_monthly_schedule(tmp_path):
    p = tmp_path / "runs.json"
    assert cs.is_due(p, dt.date(2026, 12, 27))
    cs.record_run(p, "2026-12-27", 0.0, 0, 0)                 # no credit: free, retry
    assert cs.is_due(p, dt.date(2026, 12, 28))
    cs.record_run(p, "2026-12-27", 2.5, 30, 0)
    assert [d for d in (dt.date(2026, 12, 28) + dt.timedelta(7 * i) for i in range(6))
            if cs.is_due(p, d)][0] == dt.date(2027, 1, 25)


def test_carry_forward_keeps_original_date():
    full = {"meta": {"refreshed_at": "2026-12-27"}, "analysis": {"headline": {"m": 1}},
            "incidents": {"records": [1]}, "weekly": {"n_papers": 9, "summary": {"summary": "x"}}}
    empty = {"meta": {}, "analysis": None, "incidents": {"records": [], "benchmark": [1]},
             "weekly": {"n_papers": 5, "summary": None}}
    snap = cs.carry_forward(full, None)
    for day in ("2027-01-04", "2027-01-11"):
        raw = {**empty, "meta": {"refreshed_at": day}}
        snap = cs.carry_forward(raw, snap)
        assert raw["analysis"] is None                        # histories see the raw one
    assert snap["analysis"]["headline"] == {"m": 1} and snap["incidents"]["records"] == [1]
    assert snap["weekly"] == {"n_papers": 5, "summary": {"summary": "x"}}
    assert set(snap["meta"]["claude_as_of"].values()) == {"2026-12-27"}

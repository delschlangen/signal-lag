"""Monthly cadence for the Claude layer.

Papers and charts refresh weekly. Claude runs about once a month; in between, its last
output is carried forward and labelled with the date it was written.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path

INTERVAL_DAYS = 27      # 27, not 28: a late run must not push the next one a week further


def load_runs(path: Path) -> list[dict]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def is_due(path: Path, today: dt.date) -> bool:
    runs = load_runs(path)
    if not runs:
        return True
    last = max(dt.date.fromisoformat(r["date"]) for r in runs)
    return (today - last).days >= INTERVAL_DAYS


def record_run(path: Path, date: str, spent_usd: float, calls: int, skipped: int) -> None:
    """Log a paid run. Runs that cost nothing (e.g. no credit) aren't logged, so they retry."""
    if spent_usd <= 0:
        return
    runs = load_runs(path)
    runs.append({"date": date, "spent_usd": round(spent_usd, 2), "calls": calls,
                 "calls_skipped_by_cap": skipped})
    Path(path).write_text(json.dumps(runs, indent=1), encoding="utf-8")


# Claude-written parts of the snapshot: name -> path.
PARTS = {
    "analysis": ("analysis", "headline"),
    "analysis_tabs": ("analysis", "tabs"),
    "analysis_papers": ("analysis", "papers"),
    "foresight": ("analysis", "foresight_gap"),
    "tag_audit": ("tag_audit",),
    "incidents": ("incidents",),
    "weekly_summary": ("weekly", "summary"),
    "weekly_foresight": ("weekly", "foresight_gap"),
}


def _get(snap: dict, path: tuple):
    for k in path:
        snap = (snap or {}).get(k)
    if path == ("incidents",) and not (snap or {}).get("records"):
        return None                     # a benchmark with no incidents is not a result
    return snap


def carry_forward(snapshot: dict, previous: dict | None) -> dict:
    """A copy of ``snapshot`` with missing Claude parts filled from ``previous``.

    ``meta.claude_as_of`` records the date each part was really written.
    """
    out = copy.deepcopy(snapshot)
    today = out["meta"]["refreshed_at"]
    prev_meta = (previous or {}).get("meta") or {}
    prev_dates = prev_meta.get("claude_as_of") or {}
    as_of = {}
    for name, path in PARTS.items():
        if _get(out, path):
            as_of[name] = today
            continue
        old = _get(previous or {}, path)
        if not old:
            continue
        node = out
        for k in path[:-1]:
            if not node.get(k):
                node[k] = {}
            node = node[k]
        node[path[-1]] = copy.deepcopy(old)
        as_of[name] = prev_dates.get(name) or prev_meta.get("refreshed_at")
    out["meta"]["claude_as_of"] = as_of
    return out

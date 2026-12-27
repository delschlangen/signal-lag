"""Pull fresh data and rebuild data/snapshot.json.

Run by the weekly GitHub Action (and usable locally). Pulls real arXiv +
OpenAlex data unless --use-fixtures is passed. Volume caps can be overridden via
env vars so CI runs stay within reasonable time:

  SIGNAL_LAG_MAX_PER_PERIOD  arXiv papers per category per quarter (default: settings.yaml)
  SIGNAL_LAG_OPENALEX_MAX    max papers to enrich via OpenAlex (default: settings.yaml)
  SIGNAL_LAG_YEARS_BACK      rolling window length in years
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

from signal_lag import claude_schedule  # noqa: E402
from signal_lag.analysis import budget, llm  # noqa: E402
from signal_lag.config import load_all  # noqa: E402
from signal_lag.ingest.pipeline import ingest  # noqa: E402
from signal_lag.snapshot import (  # noqa: E402
    append_audit_history, append_benchmark_history, append_citation_history,
    append_history, append_risk_register, augment_foresight, build_snapshot,
    load_snapshot, save_snapshot,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("refresh")


def _apply_env_overrides(settings) -> None:
    ing = settings.raw["ingestion"]
    if os.getenv("SIGNAL_LAG_MAX_PER_PERIOD"):
        ing["max_per_period"] = int(os.environ["SIGNAL_LAG_MAX_PER_PERIOD"])
    if os.getenv("SIGNAL_LAG_OPENALEX_MAX"):
        ing["openalex_max_enrich"] = int(os.environ["SIGNAL_LAG_OPENALEX_MAX"])
    if os.getenv("SIGNAL_LAG_YEARS_BACK"):
        ing["date_range"]["years_back"] = int(os.environ["SIGNAL_LAG_YEARS_BACK"])
    # Optional Semantic Scholar API key (greatly improves enrichment reliability).
    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if key:
        ing.setdefault("semantic_scholar", {})["api_key"] = key
    # Optional Anthropic key enables the weekly Claude analysis layer.
    akey = os.getenv("ANTHROPIC_API_KEY")
    if akey:
        settings.raw.setdefault("analysis", {})["api_key"] = akey


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--use-fixtures", action="store_true",
                    help="build from bundled fixtures instead of live data")
    ap.add_argument("--fresh", action="store_true",
                    help="delete the cache before ingesting")
    ap.add_argument("--foresight-only", action="store_true",
                    help="re-run ONLY the Foresight Gap pass against the existing "
                         "snapshot + current config/context.md (no data pull)")
    args = ap.parse_args(argv)

    settings, taxonomy = load_all()
    _apply_env_overrides(settings)
    llm.configure(settings.analysis or {})

    out = ROOT / "data" / "snapshot.json"
    history_path = ROOT / "data" / "history.json"
    register_path = ROOT / "data" / "risk_register.json"
    benchmark_path = ROOT / "data" / "benchmark_history.json"

    if args.foresight_only:
        snap = load_snapshot(out)
        if snap is None:
            log.error("No snapshot at %s — run a full refresh first.", out)
            return 1
        prev = load_snapshot(out.with_name("snapshot_prev.json"))
        snap = augment_foresight(settings, snap, prev)
        fg = (snap.get("analysis") or {}).get("foresight_gap")
        # Write in place WITHOUT archiving (don't disturb snapshot_prev.json).
        out.write_text(json.dumps(snap, indent=1, ensure_ascii=False), encoding="utf-8")
        append_history(snap, history_path, prev)
        append_risk_register(snap, register_path)
        append_benchmark_history(snap, benchmark_path)
        n = len(fg.get("risks", [])) if fg else 0
        log.info("Foresight-only refresh wrote %s (%d risks, %d context chars)",
                 out, n, fg.get("n_context_chars", 0) if fg else 0)
        return 0 if fg else 1

    if args.fresh:
        db = settings.path("db_path")
        if db.exists():
            db.unlink()
            log.info("Removed existing cache %s", db)

    log.info("Ingesting (%s)...", "fixtures" if args.use_fixtures else "live arXiv+OpenAlex")
    total = ingest(settings, use_fixtures=args.use_fixtures, enrich=not args.use_fixtures)
    log.info("Cache holds %d papers", total)

    # Corpus sanity gate (fail-LOUD): fail-soft ingestion can survive a source outage,
    # but a COLLAPSED corpus must never become the published snapshot — on 2026-09-15
    # arXiv was down, one window of 78 succeeded, and a 150-paper "refresh" (1% of
    # normal) shipped distorted analysis to the live site. Better stale than wrong:
    # refuse to build, keep the last good snapshot, exit nonzero so the failure is
    # visible and the Tuesday catch-up / a re-run retries when the source recovers.
    if not args.use_fixtures:
        rcfg = settings.section("refresh")
        floor = int(rcfg.get("min_corpus_papers", 2000))
        ratio = float(rcfg.get("min_corpus_ratio", 0.5))
        prev_snap = load_snapshot(out)
        prev_n = (prev_snap or {}).get("meta", {}).get("n_papers") or 0
        required = max(floor, int(prev_n * ratio))
        if total < required:
            log.error(
                "Corpus sanity gate: only %d papers ingested (need >= %d: max of floor "
                "%d and %.0f%% of previous %d). Sources are likely down — keeping the "
                "last good snapshot and failing loudly.",
                total, required, floor, ratio * 100, prev_n)
            return 1

    mode = "fixtures" if args.use_fixtures else "live"
    snapshot = build_snapshot(settings, taxonomy, mode=mode)

    # A fixtures run must NOT touch the published data. It used to write straight over
    # data/snapshot.json with mode="fixtures", which the dashboard then refuses outright
    # (it only ever renders mode="live"), and it appended synthetic rows to every history
    # file. In a checkout that is someone's only copy -- a release tarball, say -- running
    # the documented offline command therefore destroyed the one dataset that made the
    # dashboard work. Fixtures now go to their own file and append to no history.
    if args.use_fixtures:
        fixtures_out = out.with_name("snapshot_fixtures.json")
        save_snapshot(snapshot, fixtures_out)
        m = snapshot["meta"]
        log.info("Wrote FIXTURE snapshot %s: %d papers, backend=%s", fixtures_out,
                 m["n_papers"], m["backend"])
        log.info("Left %s and all history files untouched. The dashboard renders only "
                 "mode=\"live\" snapshots, so this file is for pipeline testing, not the "
                 "dashboard.", out)
        return 0

    # Publish with any missing Claude parts carried over from the last run that had them.
    # The histories below get the raw ``snapshot``, so old analysis is never re-counted.
    save_snapshot(claude_schedule.carry_forward(snapshot, load_snapshot(out)), out)
    spend = budget.get()
    claude_schedule.record_run(ROOT / "data" / "claude_runs.json",
                               snapshot["meta"]["refreshed_at"], spend.spent, spend.calls,
                               spend.refused)
    log.info("Claude spend this run: $%.2f of $%.2f cap (%d calls, %d skipped by cap, %d failed)",
             spend.spent, spend.cap, spend.calls, spend.refused, spend.failed)
    # After save_snapshot, snapshot_prev.json is the prior week — diff against it.
    append_history(snapshot, history_path, load_snapshot(out.with_name("snapshot_prev.json")))
    append_risk_register(snapshot, register_path)
    append_benchmark_history(snapshot, benchmark_path)
    append_audit_history(snapshot, ROOT / "data" / "audit_history.json")
    # Citation-velocity history (#37): snapshot per-paper citation totals so
    # week-over-week deltas (adoption velocity) are computable next refresh.
    from signal_lag.ingest.store import Store
    _store = Store(settings.path("db_path"))
    _counts = {p.arxiv_id: p.cited_by_count for p in _store.get_papers()
               if p.cited_by_count is not None}
    _store.close()
    append_citation_history(_counts, snapshot["meta"]["refreshed_at"],
                            ROOT / "data" / "citation_history.json")
    m = snapshot["meta"]
    log.info("Wrote %s: %d papers, %s..%s, %d/%d pairings flagged, backend=%s",
             out, m["n_papers"], m["date_start"], m["date_end"],
             m["n_flagged"], m["n_pairings"], m["backend"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The run record must carry an explicit, internally consistent history.

`"runs": 2` was ambiguous: three full runs occurred, and two of them were both labelled "Run 1". These tests
require the record to state attempts, successes, failures and every attempt individually - and to keep the
failed one.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "data" / "experiments" / "phase-03.5" / "qualification" / "final_test_run.json"


@pytest.fixture(scope="module")
def record() -> dict:
    assert RUN.exists(), "the run record is missing; it is tracked in Git, so absence is a defect"
    return json.loads(RUN.read_text(encoding="utf-8"))


class TestRunHistoryIsExplicit:

    def test_history_block_exists(self, record):
        assert "run_history" in record, (
            "the record must state an explicit run history, not a bare run count")
        h = record["run_history"]
        for key in ("total_attempts", "successful_runs", "failed_runs", "attempts"):
            assert key in h, f"run_history omits {key!r}"

    def test_counts_agree_with_the_attempt_list(self, record):
        h = record["run_history"]
        attempts = h["attempts"]
        assert h["total_attempts"] == len(attempts), (
            f"total_attempts={h['total_attempts']} but {len(attempts)} attempts are listed")
        assert h["successful_runs"] == sum(a["outcome"] == "passed" for a in attempts)
        assert h["failed_runs"] == sum(a["outcome"] == "failed" for a in attempts)
        assert h["total_attempts"] == h["successful_runs"] + h["failed_runs"], (
            "every attempt must be classified as passed or failed")

    def test_a_failed_attempt_is_recorded_not_deleted(self, record):
        failed = [a for a in record["run_history"]["attempts"] if a["outcome"] == "failed"]
        assert failed, (
            "the record omits a known failed run; removing it would make the process look cleaner "
            "than it was")
        for a in failed:
            assert a.get("reason"), "a failed attempt must state why"

    def test_final_run_matches_the_attempt_list(self, record):
        last = record["run_history"]["attempts"][-1]
        assert last["outcome"] == "passed", "the last attempt must be the successful final run"
        for key in ("passed", "skipped", "failed"):
            assert record[key] == last[key], (
                f"top-level {key}={record[key]} disagrees with the final attempt {last[key]}")

    def test_every_attempt_names_a_commit(self, record):
        for a in record["run_history"]["attempts"]:
            assert len(a.get("commit", "")) >= 7, f"attempt {a.get('attempt')} names no SHA"

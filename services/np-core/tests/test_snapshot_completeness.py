"""Completeness predicate: under-fetch, exact, and over-fetch must be distinguishable.

D-33 was a latent defect found in review: the difference was clamped with
`max(0, declared - cached)`, so a target holding MORE rows than declared produced `missing == 0`
and was reported as reaching "its declared total exactly". A completeness claim must never absorb an
over-fetch — that is precisely the failure it exists to detect.

These tests exercise the predicate directly with synthetic per-target records.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def freeze():
    spec = importlib.util.spec_from_file_location(
        "freeze_snapshot_tests", ROOT / "scripts" / "audit" / "freeze_chembl_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _target(declared, cached, *, gaps=None, conflict=False):
    return {
        "declared_total": declared,
        "cached_entries": cached,
        "balance": cached - declared,
        "missing": max(0, declared - cached),
        "excess": max(0, cached - declared),
        "ladder_gaps": gaps or [],
        "declared_conflict": conflict,
        "offsets": [0],
        "page_sizes": [cached],
        "n_pages": 1,
        "declared_conflicts": [],
    }


def _judge(freeze, per_target, **kw):
    total_d = sum((r["declared_total"] or 0) for r in per_target.values())
    total_c = sum(r["cached_entries"] for r in per_target.values())
    return freeze._completeness(
        per_target,
        kw.get("corrupt", []),
        kw.get("bad_names", []),
        kw.get("dup_ids", {}),
        total_d,
        total_c,
    )


def test_exact_fetch_is_complete(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 100)})
    assert status == "complete_for_declared_scope"
    assert "exactly" in reasons[0]


def test_under_fetch_is_partial_and_names_the_shortfall(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 60)})
    assert status == "partial"
    assert any("SHORT" in r for r in reasons)
    assert any("40" in r for r in reasons)


def test_over_fetch_is_inconsistent_not_complete(freeze):
    """The D-33 regression. A target holding more than declared must never read as exact."""
    status, reasons = _judge(freeze, {"T1": _target(100, 140)})
    assert status == "inconsistent", reasons
    assert any("OVER" in r for r in reasons)
    assert not any("exactly" in r for r in reasons)


def test_over_fetch_by_one_row_is_detected(freeze):
    status, _ = _judge(freeze, {"T1": _target(100, 101)})
    assert status == "inconsistent"


def test_a_zero_declared_target_holding_records_is_inconsistent(freeze):
    status, reasons = _judge(freeze, {"T1": _target(0, 5)})
    assert status == "inconsistent"
    assert any("declared zero" in r for r in reasons)


def test_a_zero_declared_target_holding_nothing_is_complete(freeze):
    status, _ = _judge(freeze, {"T1": _target(0, 0)})
    assert status == "complete_for_declared_scope"


def test_a_ladder_gap_is_partial(freeze):
    status, reasons = _judge(
        freeze, {"T1": _target(100, 100, gaps=[{"expected": 1000, "found": 2000}])}
    )
    assert status == "partial"
    assert any("gaps" in r for r in reasons)


def test_a_changed_declared_total_is_inconsistent(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 100, conflict=True)})
    assert status == "inconsistent"
    assert any("changed between pages" in r for r in reasons)


def test_duplicate_activity_ids_are_partial(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 100)}, dup_ids={"42": ["a.json", "b.json"]})
    assert status == "partial"
    assert any("more than one page file" in r for r in reasons)


def test_a_corrupt_file_is_inconsistent(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 100)}, corrupt=["bad.json"])
    assert status == "inconsistent"
    assert any("corrupt" in r for r in reasons)


def test_an_unparsable_filename_is_partial(freeze):
    status, reasons = _judge(freeze, {"T1": _target(100, 100)}, bad_names=["weird.json"])
    assert status == "partial"
    assert any("unparsable" in r for r in reasons)


def test_the_balance_and_its_sign_are_preserved():
    """The manifest must carry a signed balance, so an over-fetch is inspectable rather than
    silently zeroed by a clamp."""
    import inspect

    spec = importlib.util.spec_from_file_location(
        "freeze_snapshot_src", ROOT / "scripts" / "audit" / "freeze_chembl_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    src = inspect.getsource(module.main)
    assert 'rec["balance"] = rec["cached_entries"] - (rec["declared_total"] or 0)' in src
    # and the clamp must be confined to the display fields, never applied to balance
    balance_line = [ln for ln in src.splitlines() if 'rec["balance"]' in ln][0]
    assert 'max(0' not in balance_line

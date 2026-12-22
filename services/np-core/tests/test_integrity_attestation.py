"""D-36 tamper tests: the attestation must change when the verdict changes.

Each test mutates a COPY of the snapshot manifest (never the frozen snapshot) and asserts the
attestation digest changes. This is the specific failure the previous aggregate had: an independent
reviewer edited `completeness.status`, `completeness.reasons` and `integrity.corrupt_files` and the
hash stayed identical.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "audit"))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "attest_snapshot", ROOT / "scripts" / "audit" / "attest_snapshot.py"
)
attest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attest)

SNAPSHOT = ROOT / "data" / "experiments" / "phase-03.3.10" / "chembl_snapshot"


@pytest.fixture
def snap_copy(tmp_path):
    """A manifest-only copy: the attestation reads page hashes from disk, so copy those too."""
    dst = tmp_path / "snap"
    (dst / "pages").mkdir(parents=True)
    shutil.copy2(SNAPSHOT / "snapshot_manifest.json", dst / "snapshot_manifest.json")
    # Copy only two pages: enough to distinguish "page set changed" from "verdict changed",
    # while keeping the fixture cheap.
    for p in sorted((SNAPSHOT / "pages").glob("chembl_act_*.json"))[:2]:
        shutil.copy2(p, dst / "pages" / p.name)
    return dst


def _digest(snap: Path) -> str:
    _, d = attest.compute(snap)
    return d


def _patch(snap: Path, fn):
    p = snap / "snapshot_manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    fn(m)
    p.write_text(json.dumps(m, indent=2), encoding="utf-8")


def test_baseline_is_stable(snap_copy):
    assert _digest(snap_copy) == _digest(snap_copy)


def test_changing_completeness_status_changes_the_digest(snap_copy):
    """The exact tamper the previous aggregate failed to detect."""
    before = _digest(snap_copy)
    _patch(snap_copy, lambda m: m["completeness"].__setitem__("status", "partial"))
    assert _digest(snap_copy) != before


def test_changing_completeness_reasons_changes_the_digest(snap_copy):
    before = _digest(snap_copy)
    _patch(snap_copy, lambda m: m["completeness"].__setitem__("reasons", ["fabricated reason"]))
    assert _digest(snap_copy) != before


def test_inserting_a_corrupt_file_changes_the_digest(snap_copy):
    before = _digest(snap_copy)
    _patch(snap_copy, lambda m: m["integrity"]["corrupt_files"].append("invented.json"))
    assert _digest(snap_copy) != before


def test_removing_a_corrupt_file_changes_the_digest(snap_copy):
    _patch(snap_copy, lambda m: m["integrity"]["corrupt_files"].append("real.json"))
    before = _digest(snap_copy)
    _patch(snap_copy, lambda m: m["integrity"]["corrupt_files"].clear())
    assert _digest(snap_copy) != before


def test_changing_a_declared_total_changes_the_digest(snap_copy):
    before = _digest(snap_copy)

    def bump(m):
        t = sorted(m["per_target"])[0]
        m["per_target"][t]["declared_total"] = (m["per_target"][t]["declared_total"] or 0) + 1

    _patch(snap_copy, bump)
    assert _digest(snap_copy) != before


def test_changing_a_cached_count_changes_the_digest(snap_copy):
    before = _digest(snap_copy)

    def bump(m):
        t = sorted(m["per_target"])[0]
        m["per_target"][t]["cached_entries"] = (m["per_target"][t]["cached_entries"] or 0) + 1

    _patch(snap_copy, bump)
    assert _digest(snap_copy) != before


def test_changing_a_page_byte_changes_the_digest(snap_copy):
    before = _digest(snap_copy)
    page = sorted((snap_copy / "pages").glob("chembl_act_*.json"))[0]
    page.write_bytes(page.read_bytes() + b" ")
    assert _digest(snap_copy) != before


def test_the_verdict_is_inside_the_hashed_payload(snap_copy):
    """Structural assertion, not just behavioural: status must be a field of the payload."""
    payload, _ = attest.compute(snap_copy)
    assert "completeness" in payload
    assert "status" in payload["completeness"]
    assert "reasons" in payload["completeness"]

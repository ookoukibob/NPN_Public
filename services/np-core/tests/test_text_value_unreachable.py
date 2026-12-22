"""Pin the fact that text_value cannot reach a built record.

An independent review found that the first version of this work claimed `text_value` retains
outcome direction for 27,091 records. It does not: the text channel is perfectly exclusive with a
numeric value, and the parser drops every record with a null `standard_value` before an
`ExperimentalEvidence` exists. The field is structurally unreachable.

This test documents the limitation so nobody re-adds the false claim, and so the day it stops being
true is noticed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "cache" / "chembl_activities"


def _v1_scope():
    sys.path.insert(0, str(ROOT / "services" / "np-core"))
    manifest = json.loads(
        (ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    per_target = {
        str(r.get("chembl_target_id") or ""): int(r.get("fetched") or 0)
        for r in (manifest.get("ingestion_reports") or [])
    }
    by_target: dict[str, list[dict]] = {}
    for p in sorted(CACHE.glob("chembl_act_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for a in d.get("activities") or []:
            by_target.setdefault(str(a.get("target_chembl_id") or ""), []).append(a)
    out = []
    for tid, n in per_target.items():
        rows = by_target.get(tid, [])
        if n and len(rows) < n:
            pytest.skip(f"cache lost records for {tid}")
        out.extend(rows[:n] if len(rows) > n else rows)
    return out


def test_text_value_and_numeric_value_are_perfectly_exclusive():
    records = _v1_scope()
    text = [a for a in records if a.get("text_value") not in (None, "")]
    both = [a for a in text if a.get("standard_value") not in (None, "")]
    assert len(text) > 0, "expected some text_value records"
    assert both == [], (
        "text_value and standard_value were expected to be mutually exclusive; "
        f"found {len(both)} records with both"
    )


def test_every_text_value_record_is_dropped_as_no_value():
    """This is why the field can never be populated."""
    from np_core.data.chembl import parse_measurement

    records = _v1_scope()
    text = [a for a in records if a.get("text_value") not in (None, "")]
    reasons = {}
    for a in text:
        r = parse_measurement(a).reason or "kept"
        reasons[r] = reasons.get(r, 0) + 1
    assert set(reasons) == {"no_value"}, (
        f"some text_value records survive parsing: {reasons}. If this changes, the field becomes "
        "reachable and the documentation in evidence/model.py must be updated."
    )


def test_the_model_documents_that_text_value_is_unreachable():
    src = (ROOT / "services" / "np-core" / "np_core" / "evidence" / "model.py").read_text(
        encoding="utf-8"
    )
    assert "unreachable" in src.lower()
    assert "activity_comment" in src

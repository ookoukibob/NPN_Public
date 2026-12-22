"""Regression tests for independent per-target evidence limits."""

from __future__ import annotations

from dataclasses import dataclass

from np_core.api.main import _limit_experimental_per_target


@dataclass(frozen=True)
class EvidenceStub:
    target_id: str
    evidence_id: str


def test_evidence_cap_is_independent_of_requested_target_count():
    records = [
        EvidenceStub("T1", f"T1-{i}") for i in range(5)
    ] + [
        EvidenceStub("T2", f"T2-{i}") for i in range(5)
    ] + [
        EvidenceStub("T3", f"T3-{i}") for i in range(5)
    ]

    single = _limit_experimental_per_target(records, ["T1"], 2)
    multiple = _limit_experimental_per_target(records, ["T1", "T2", "T3"], 2)

    single_ids = [row.evidence_id for row in single]
    multiple_t1_ids = [row.evidence_id for row in multiple if row.target_id == "T1"]
    assert multiple_t1_ids == single_ids
    assert len(multiple) == 6
    assert {
        target: sum(row.target_id == target for row in multiple)
        for target in ("T1", "T2", "T3")
    } == {"T1": 2, "T2": 2, "T3": 2}


def test_evidence_cap_preserves_requested_target_order_and_deduplicates_targets():
    records = [
        EvidenceStub("T1", "a"),
        EvidenceStub("T2", "b"),
        EvidenceStub("T3", "c"),
    ]
    selected = _limit_experimental_per_target(records, ["T3", "T1", "T3"], 1)
    assert [(row.target_id, row.evidence_id) for row in selected] == [
        ("T3", "c"), ("T1", "a")
    ]


def test_zero_evidence_cap_returns_no_records():
    records = [EvidenceStub("T1", "a")]
    assert _limit_experimental_per_target(records, ["T1"], 0) == []

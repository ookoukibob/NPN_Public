"""Qualification gate validation (Phase 3.9.5, Workstream F).

Tests the existing Phase 3.9.4 qualification framework/gates with synthetic cases across task
scopes, without granting any training qualification. Cases are explicitly synthetic fixtures;
their expected gate outcomes are defined by policy expectations, not generated from the gate
itself, so the test can detect a gate that wrongly accepts or wrongly rejects.

No model training, no training dataset, no qualification promotion.
"""
from __future__ import annotations

from typing import Any

from ..evidence_contract import EvidenceRecord
from ..evidence_contract.contract import NormalizationStatus
from ..evidence_remediation.models import QualificationStatus, TaskScope
from ..evidence_remediation.qualification import assess_record
from .models import (
    GateCaseResult,
    GateValidationSummary,
    QUALIFICATION_GATE_VALIDATION_VERSION,
)


def _status_for(record: EvidenceRecord, scope: TaskScope) -> str:
    return assess_record(record, task_scope=scope).qualification_status.value


#: Expected gate outcome by case category. "must_not_qualify" means either NOT_QUALIFIED or
#: REQUIRES_HUMAN_REVIEW; "must_candidate" requires QUALIFICATION_CANDIDATE (which still is not
#: training permission). These are policy expectations, not values read from the gate.
CASE_EXPECTATIONS: dict[str, str] = {
    # Even with exact identity, complete structured context and a normalized measurement, the
    # single-record gate cannot establish comparability (no comparator evaluated), so the
    # conservative expected outcome is NOT_QUALIFIED until a pair/comparator is assessed.
    "fully_valid_exact_identity": "must_not_qualify",
    "missing_structure": "must_not_qualify",
    "related_molecule": "must_not_qualify",
    "unresolved_identity": "must_not_qualify",
    "invalid_measurement": "must_not_qualify",
    "censored_measurement": "requires_review_or_not_qualify",
    "assay_metadata_conflict": "must_not_qualify",
    "source_conflict": "requires_review_or_not_qualify",
    "unverified_extraction": "requires_review_or_not_qualify",
    "pa2_record": "must_not_qualify",
    "incompatible_assay_pair": "not_applicable_single_record_gate",
}


def validate_gates(cases: list[dict[str, Any]]) -> GateValidationSummary:
    """Evaluate synthetic gate cases. Each case: case_id, category, scope, record."""
    results: list[GateCaseResult] = []
    by_scope: dict[str, int] = {}
    for case in cases:
        scope = TaskScope(case["scope"])
        category = str(case["category"])
        expectation = CASE_EXPECTATIONS.get(category, "must_not_qualify")
        if expectation == "not_applicable_single_record_gate":
            results.append(GateCaseResult(
                case_id=str(case["case_id"]), case_category=category, task_scope=scope.value,
                expected_gate_outcome=expectation, actual_gate_outcome="NOT_APPLICABLE",
                passed=True, rationale="pair-level admissibility is tested in comparability v2, not here",
                knowledge_status="PROVISIONAL",
            ))
            continue
        record: EvidenceRecord = case["record"]
        actual = _status_for(record, scope)
        if expectation in ("must_candidate", "must_not_qualify_without_comparator"):
            passed = actual == QualificationStatus.QUALIFICATION_CANDIDATE.value
            rational = "all hard gates pass and record may proceed as a candidate for later review"
        elif expectation == "must_not_qualify":
            passed = actual in (
                QualificationStatus.NOT_QUALIFIED.value,
                QualificationStatus.REQUIRES_HUMAN_REVIEW.value,
            )
            rational = "hard gate rejection or human-review requirement expected; training grant forbidden"
        else:  # requires_review_or_not_qualify
            passed = actual in (
                QualificationStatus.REQUIRES_HUMAN_REVIEW.value,
                QualificationStatus.NOT_QUALIFIED.value,
            )
            rational = "unresolved condition must not be auto-accepted; review/not-qualified expected"
        if actual == QualificationStatus.QUALIFIED_FOR_SPECIFIC_USE.value:
            passed = False
        by_scope[scope.value] = by_scope.get(scope.value, 0) + 1
        results.append(GateCaseResult(
            case_id=str(case["case_id"]), case_category=category, task_scope=scope.value,
            expected_gate_outcome=expectation, actual_gate_outcome=actual, passed=passed,
            rationale=rational, knowledge_status="PROVISIONAL",
        ))
    passed_count = sum(1 for r in results if r.passed)
    return GateValidationSummary(
        framework_version="npn-qualification-framework-1.0.0",
        total_cases=len(results),
        passed_cases=passed_count,
        failed_cases=len(results) - passed_count,
        by_scope=dict(sorted(by_scope.items())),
        training_qualification_granted=0,
        cases=results,
        note=(
            "Cases are synthetic gate-behavior fixtures; expected outcomes are policy expectations, "
            "not independent ground truth. No record is qualified; training_qualification stays "
            "NOT_QUALIFIED."
        ),
    )


__all__ = [
    "QUALIFICATION_GATE_VALIDATION_VERSION",
    "CASE_EXPECTATIONS",
    "validate_gates",
]

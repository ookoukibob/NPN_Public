"""Workstream E — task-specific training qualification framework (no qualification granted).

The framework separates evidence validity from training suitability. It never sets
``training_qualification`` above ``NOT_QUALIFIED`` and never grants training permission. A
qualification candidate is a record that *may* proceed to a later, human-approved qualification
decision for a specific task scope; it is not qualified.
"""
from __future__ import annotations

from typing import Any

from ..evidence_contract import EvidenceRecord
from ..evidence_contract.contract import NormalizationStatus
from .models import (
    DimensionAssessment,
    QualificationDimension,
    QualificationFramework,
    QualificationReadinessRecord,
    QualificationStatus,
    QUALIFICATION_FRAMEWORK_VERSION,
    TaskRequirement,
    TaskScope,
)

STATE_DEFINITIONS = {
    "SOURCE_RECORD_RETRIEVED": "The source activity record was retrieved from the frozen cache.",
    "EVIDENCE_CONTRACT_VALID": "The record satisfies Evidence Contract v1 structural/semantic rules.",
    "MEASUREMENT_SEMANTICS_VALID": "The measurement normalized with supported semantics and no unresolved measurement conflict.",
    "MOLECULAR_IDENTITY_SUFFICIENT": "Chemical identity is exact for the task or the task explicitly allows source-ID-only identity.",
    "ASSAY_CONTEXT_SUFFICIENT": "Structured assay context sufficient for the task exists.",
    "COMPARABILITY_ESTABLISHED": "Required pairwise comparability is established for the task scope.",
    "SCIENTIFIC_VALIDATION_COMPLETED": "Independent scientific validation has been completed.",
    "TRAINING_QUALIFICATION_GRANTED": "A later, explicitly authorized phase has granted qualification for a specific use.",
}

DIMENSION_DEFINITIONS = {
    "PROVENANCE": "Immutable raw payload, source completeness, field traceability, transformation lineage, duplicate/conflict handling.",
    "MOLECULAR_IDENTITY": "Source identifier resolution, structure availability, parse validity, stereochemical completeness, exact identity confidence, related segregation.",
    "MEASUREMENT_SEMANTICS": "Endpoint validity, unit validity, relation preservation, conversion validity, text/comment semantics, pA2 special handling.",
    "ASSAY_CONTEXT": "Species, target, construct/isoform, assay type, experimental system, readout, critical conditions.",
    "SCIENTIFIC_COMPARABILITY": "Measurement compatibility, assay compatibility, context compatibility, conflicts and required review status.",
}


def task_requirements() -> list[TaskRequirement]:
    return [
        TaskRequirement(
            task_scope=TaskScope.TARGET_SPECIFIC_AFFINITY,
            required_dimensions=["PROVENANCE", "MOLECULAR_IDENTITY", "MEASUREMENT_SEMANTICS",
                                 "ASSAY_CONTEXT", "SCIENTIFIC_COMPARABILITY"],
            hard_rejection_rules=[
                "normalized measurement is QUARANTINED or endpoint is not a binding affinity "
                "(Ki/Kd or apparent binding constants)",
                "chemical identity is related/ambiguous/conflict/unavailable",
                "endpoint is pA2 or another functional potency class",
                "unresolved candidate/source conflict on endpoint, value, text or pA2",
            ],
            abstention_rules=[
                "assay context is insufficient/RAW_TEXT_ONLY for a target-specific affinity "
                "model that requires a defined assay system",
                "censored measurement when the task requires point-estimate labels",
                "provisional identity policy flag present",
            ],
            human_review_required=True,
            rationale=(
                "Target-specific affinity modelling requires a defined endpoint, a verified "
                "compound identity and a characterized assay system; binding vs functional "
                "mechanism cannot be inferred from a potency number alone."
            ),
        ),
        TaskRequirement(
            task_scope=TaskScope.FUNCTIONAL_ACTIVITY,
            required_dimensions=["PROVENANCE", "MOLECULAR_IDENTITY", "MEASUREMENT_SEMANTICS",
                                 "ASSAY_CONTEXT", "SCIENTIFIC_COMPARABILITY"],
            hard_rejection_rules=[
                "no functional assay context or functional_effect is unknown/absent",
                "chemical identity is related/ambiguous/conflict/unavailable",
                "pA2 is treated as a generic functional activity without Schild context review",
                "unresolved measurement or pA2 conflict",
            ],
            abstention_rules=[
                "functional effect is unknown or only a source action annotation",
                "assay context insufficient for the functional readout",
                "censored values when point labels are required",
            ],
            human_review_required=True,
            rationale=(
                "Functional modelling requires an explicit functional readout and effect; a "
                "binding observation or source action annotation is not functional efficacy."
            ),
        ),
        TaskRequirement(
            task_scope=TaskScope.ASSAY_SPECIFIC,
            required_dimensions=["PROVENANCE", "MOLECULAR_IDENTITY", "MEASUREMENT_SEMANTICS",
                                 "ASSAY_CONTEXT", "SCIENTIFIC_COMPARABILITY"],
            hard_rejection_rules=[
                "normalized measurement is QUARANTINED",
                "chemical identity is related/ambiguous/conflict/unavailable",
                "assay context is missing or not structured for the specified assay",
            ],
            abstention_rules=[
                "assay context is only partially extracted or rule-derived and not independently validated",
                "provisional identity or pA2 review flags",
            ],
            human_review_required=True,
            rationale=(
                "Assay-specific modelling requires the exact assay context and cannot treat "
                "different assays as equivalent."
            ),
        ),
        TaskRequirement(
            task_scope=TaskScope.CROSS_ASSAY_PREDICTION,
            required_dimensions=["PROVENANCE", "MOLECULAR_IDENTITY", "MEASUREMENT_SEMANTICS",
                                 "ASSAY_CONTEXT", "SCIENTIFIC_COMPARABILITY"],
            hard_rejection_rules=[
                "any record has insufficient structured assay context",
                "pairwise comparability is not established for the cross-assay scope",
                "chemical identity is not exact",
                "endpoint semantics differ without an explicit approved mapping",
            ],
            abstention_rules=[
                "comparability state is REQUIRES_REVIEW/INSUFFICIENT_INFORMATION/CONDITIONALLY_COMPARABLE",
                "provisional identity policy flags",
            ],
            human_review_required=True,
            rationale=(
                "Cross-assay prediction requires established comparability and context; it is "
                "the most demanding scope and is currently blocked by missing structured context."
            ),
        ),
        TaskRequirement(
            task_scope=TaskScope.MECHANISTIC_INFERENCE,
            required_dimensions=["PROVENANCE", "MOLECULAR_IDENTITY", "MEASUREMENT_SEMANTICS",
                                 "ASSAY_CONTEXT", "SCIENTIFIC_COMPARABILITY"],
            hard_rejection_rules=[
                "mechanism_scope is binding_observation, source_action_annotation_only or unclassified",
                "functional_effect is unknown or absent",
                "chemical identity is not exact",
                "pA2 or any functional potency is interpreted as binding affinity",
            ],
            abstention_rules=[
                "assay context insufficient",
                "provisional identity policy flags",
            ],
            human_review_required=True,
            rationale=(
                "Mechanistic inference requires functional-effect-supported evidence and exact "
                "identity; binding observations and source annotations cannot support it."
            ),
        ),
    ]


def assess_record(
    record: EvidenceRecord,
    *,
    task_scope: TaskScope = TaskScope.TARGET_SPECIFIC_AFFINITY,
) -> QualificationReadinessRecord:
    """Assess one contract record for a specific task. Never grants qualification.

    Returns ``NOT_ASSESSED`` when the evidence itself has unresolved blocking conditions, or
    ``QUALIFICATION_CANDIDATE`` when a later authorized phase could consider it for the specific
    scope. ``REQUIRES_HUMAN_REVIEW`` is used for records needing scientific adjudication.
    Every output keeps ``training_qualification='NOT_QUALIFIED'``.
    """
    norm = record.normalized_measurement
    chem = record.identity_references.chemical
    ann = record.scientific_annotation
    ctx = record.assay_context
    dims: list[DimensionAssessment] = []

    provenance_ok = (
        record.validation_status in (
            "VALID", "VALID_WITH_ABSTENTION", "VALID_WITH_UNRESOLVED_CONFLICTS",
            "VALID_WITH_ABSTENTION_AND_CONFLICTS",
        )
        and record.source_provenance.raw_payload_sha256 == record.raw_observation.payload_sha256
        and record.record_id.startswith("ec1:")
    )
    dims.append(DimensionAssessment(
        dimension=QualificationDimension.PROVENANCE,
        status="PASS" if provenance_ok else "FAIL",
        reason="immutable raw payload hash and deterministic record identity verified",
        blocking=not provenance_ok,
    ))

    identity_ok = chem.status.value == "EXACT_STRUCTURE_IDENTITY" and bool(chem.exact_molecule_ids)
    identity_blocking = not identity_ok
    dims.append(DimensionAssessment(
        dimension=QualificationDimension.MOLECULAR_IDENTITY,
        status="PASS" if identity_ok else "NOT_MET",
        reason=(
            "exact structure identity with exact molecule IDs"
            if identity_ok else
            f"identity status {chem.status.value}; exact structure identity not established"
        ),
        blocking=identity_blocking,
    ))

    if norm.normalization_status != NormalizationStatus.NORMALIZED:
        meas_status = "FAIL"
        meas_reason = f"measurement normalization status {norm.normalization_status.value}"
        meas_blocking = True
    elif norm.endpoint is not None and norm.endpoint.value == "pa2":
        meas_status = "REQUIRES_REVIEW"
        meas_reason = "pA2 requires pA2 scientific review before any task use"
        meas_blocking = True
    elif record.conflicts:
        meas_status = "REQUIRES_REVIEW"
        meas_reason = "unresolved source/candidate contract conflicts present"
        meas_blocking = True
    else:
        meas_status = "PASS"
        meas_reason = "normalized measurement with supported semantics and no unresolved conflict"
        meas_blocking = False
    dims.append(DimensionAssessment(
        dimension=QualificationDimension.MEASUREMENT_SEMANTICS,
        status=meas_status,
        reason=meas_reason,
        blocking=meas_blocking,
    ))

    if ctx.metadata_status != "COMPLETE":
        context_status = "NOT_MET"
        context_reason = "structured assay context is incomplete or RAW_TEXT_ONLY"
        context_blocking = True
    else:
        context_status = "PASS"
        context_reason = "structured critical assay dimensions present"
        context_blocking = False
    dims.append(DimensionAssessment(
        dimension=QualificationDimension.ASSAY_CONTEXT,
        status=context_status,
        reason=context_reason,
        blocking=context_blocking,
    ))

    comp_state = record.comparability.state.value
    comparability_status = "NOT_ASSESSED" if record.comparability.dimensions == [] else "REVIEW"
    dims.append(DimensionAssessment(
        dimension=QualificationDimension.SCIENTIFIC_COMPARABILITY,
        status=comparability_status,
        reason=(
            "no comparator evaluated for this record; comparability is not established ("
            f"{comp_state})"
        ),
        blocking=True,
    ))

    blocking_reasons = [d.reason for d in dims if d.blocking]
    if any(d.dimension == QualificationDimension.PROVENANCE and d.blocking for d in dims):
        status = QualificationStatus.NOT_QUALIFIED
    elif any(d.status == "REQUIRES_REVIEW" for d in dims):
        status = QualificationStatus.REQUIRES_HUMAN_REVIEW
    elif all(d.status == "PASS" for d in dims):
        # Every criterion satisfied. Even then v1 never auto-grants qualification; a later
        # authorized phase would still decide. Represent as a candidate only.
        status = QualificationStatus.QUALIFICATION_CANDIDATE
    else:
        status = QualificationStatus.NOT_QUALIFIED
    human_review = status in (QualificationStatus.REQUIRES_HUMAN_REVIEW, QualificationStatus.NOT_QUALIFIED)

    return QualificationReadinessRecord(
        activity_id=record.parsed_observation.activity_id,
        contract_version=record.contract_version,
        evidence_validation_status=record.validation_status,
        task_scope=task_scope,
        qualification_status=status,
        training_qualification="NOT_QUALIFIED",
        dimensions=dims,
        blocking_reasons=blocking_reasons,
        human_review_required=human_review,
        note=(
            "Framework assessment only. Evidence validity is not training suitability. "
            "No record is qualified for training; any future qualification requires a separate "
            "authorized phase and human review."
        ),
    )


def build_framework(current_data_assessment: dict[str, Any] | None = None) -> QualificationFramework:
    return QualificationFramework(
        framework_version=QUALIFICATION_FRAMEWORK_VERSION,
        contract_version="npn-evidence-contract-v1.0.0",
        state_definitions=STATE_DEFINITIONS,
        dimension_definitions=DIMENSION_DEFINITIONS,
        task_requirements=task_requirements(),
        current_data_assessment=current_data_assessment or {},
        never_automatically_granted=[
            "TRAINING_QUALIFICATION_GRANTED",
            "QUALIFIED_FOR_SPECIFIC_USE",
            "CANDIDATE_TRAINING_QUALIFIED",
        ],
    )


__all__ = [
    "STATE_DEFINITIONS",
    "DIMENSION_DEFINITIONS",
    "task_requirements",
    "assess_record",
    "build_framework",
]

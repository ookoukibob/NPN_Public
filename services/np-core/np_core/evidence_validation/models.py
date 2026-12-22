"""Typed models and version constants for Phase 3.9.5 Evidence Validation.

All models are versioned independently from Evidence Contract v1. No model grants training
qualification or asserts expert review that has not happened.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

VALIDATION_VERSION: str = "npn-evidence-validation-1.0.0"
COMPARABILITY_V2_RULE_VERSION: str = "npn-comparability-v2.0.0"
IDENTITY_RESOLUTION_V1_VERSION: str = "npn-identity-resolution-full-1.0.0"
EXTRACTION_VALIDATION_VERSION: str = "npn-assay-extraction-validation-1.0.0"
QUALIFICATION_GATE_VALIDATION_VERSION: str = "npn-qualification-gate-validation-1.0.0"
PA2_ADJUDICATION_VERSION: str = "npn-pa2-adjudication-1.0.0"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Comparability v2 — three independent axes
# ---------------------------------------------------------------------------


class ContextComparabilityState(str, Enum):
    CONTEXT_COMPARABLE = "CONTEXT_COMPARABLE"
    CONTEXT_CONDITIONALLY_COMPARABLE = "CONTEXT_CONDITIONALLY_COMPARABLE"
    CONTEXT_INCOMPATIBLE = "CONTEXT_INCOMPATIBLE"
    CONTEXT_INSUFFICIENT_INFORMATION = "CONTEXT_INSUFFICIENT_INFORMATION"
    CONTEXT_REQUIRES_REVIEW = "CONTEXT_REQUIRES_REVIEW"


class IdentityCompatibilityState(str, Enum):
    IDENTITY_EXACT_MATCH = "IDENTITY_EXACT_MATCH"
    IDENTITY_SAME_SOURCE_RECORD_ONLY = "IDENTITY_SAME_SOURCE_RECORD_ONLY"
    IDENTITY_RELATED_ONLY = "IDENTITY_RELATED_ONLY"
    IDENTITY_COMPATIBLE_FOR_SCOPE = "IDENTITY_COMPATIBLE_FOR_SCOPE"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    IDENTITY_UNRESOLVED = "IDENTITY_UNRESOLVED"
    IDENTITY_REQUIRES_REVIEW = "IDENTITY_REQUIRES_REVIEW"


class PairAdmissibilityState(str, Enum):
    ADMISSIBLE_FOR_SCOPE = "ADMISSIBLE_FOR_SCOPE"
    CONDITIONALLY_ADMISSIBLE_FOR_SCOPE = "CONDITIONALLY_ADMISSIBLE_FOR_SCOPE"
    INADMISSIBLE = "INADMISSIBLE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class AnalysisUse(str, Enum):
    DESCRIPTIVE_CONTEXT_LISTING = "DESCRIPTIVE_CONTEXT_LISTING"
    DESCRIPTIVE_PAIRWISE_REVIEW = "DESCRIPTIVE_PAIRWISE_REVIEW"
    TARGET_AFFINITY_LABEL_COMBINATION = "TARGET_AFFINITY_LABEL_COMBINATION"
    FUNCTIONAL_LABEL_COMBINATION = "FUNCTIONAL_LABEL_COMBINATION"
    CROSS_ASSAY_POOLING = "CROSS_ASSAY_POOLING"
    MECHANISTIC_EVIDENCE_SYNTHESIS = "MECHANISTIC_EVIDENCE_SYNTHESIS"


class AxisDimension(_Base):
    dimension: str
    left_value: Any = None
    right_value: Any = None
    relation: Literal["MATCH", "MISMATCH", "UNKNOWN"]
    critical: bool
    effect: Literal["NONE", "CONDITIONAL", "INCOMPATIBLE", "INSUFFICIENT", "REVIEW"]
    reason: str


class AxisAssessment(_Base):
    state: str
    rule_version: str
    dimensions: list[AxisDimension] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ComparabilityV2Decision(_Base):
    """Three independent judgments for a pair, plus a use-scoped admissibility conclusion."""

    decision_version: str = COMPARABILITY_V2_RULE_VERSION
    pair_id: str
    left_activity_id: str
    right_activity_id: str
    case_category: str
    analysis_use: AnalysisUse
    assay_context: AxisAssessment
    molecular_identity: AxisAssessment
    measurement: AxisAssessment
    provenance: AxisAssessment
    admissibility: AxisAssessment
    assay_context_state: str
    molecular_identity_state: str
    measurement_compatibility_state: str
    provenance_state: str
    admissibility_state: str
    reasons: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    knowledge_status: Literal["RULE_BASED", "INDEPENDENTLY_REVIEWED", "PROVISIONAL"] = "RULE_BASED"
    v1_rule_version: str = "npn-assay-comparability-1.0.0"
    v1_state: str | None = None
    v1_reasons: list[str] = Field(default_factory=list)
    note: str | None = None


# ---------------------------------------------------------------------------
# Identity full-resolution audit
# ---------------------------------------------------------------------------


class ResolverOutcome(str, Enum):
    EXACT_IDENTITY_ESTABLISHED = "EXACT_IDENTITY_ESTABLISHED"
    RELATED_IDENTITY_ESTABLISHED = "RELATED_IDENTITY_ESTABLISHED"
    IDENTITY_AMBIGUOUS = "IDENTITY_AMBIGUOUS"
    NO_MATCH_WITHIN_POPULATION = "NO_MATCH_WITHIN_POPULATION"
    IDENTITY_UNAVAILABLE = "IDENTITY_UNAVAILABLE"
    PARSE_FAILED = "PARSE_FAILED"
    REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"


class IdentityResolutionRecord(_Base):
    molecule_id: str
    resolution_version: str = IDENTITY_RESOLUTION_V1_VERSION
    identity_policy_version: str
    identity_index_version: str
    source_status: str
    query_source: str
    raw_structure_smiles: str | None = None
    raw_structure_sha256: str | None = None
    resolver_state: str
    outcome: ResolverOutcome
    abstained: bool
    abstention_reason: str | None = None
    exact_candidate_ids: list[str] = Field(default_factory=list)
    related_candidates: list[dict[str, Any]] = Field(default_factory=list)
    self_is_exact_candidate: bool | None = None
    multi_fragment: bool = False
    isotope_flagged: bool = False
    parent_differs: bool = False
    notes: list[str] = Field(default_factory=list)


class IdentityFullResolutionManifest(_Base):
    audit_version: str = IDENTITY_RESOLUTION_V1_VERSION
    identity_policy_version: str
    identity_index_version: str
    input_index_sha256: str
    total_molecules: int
    processed_molecules: int
    outcome_counts: dict[str, int]
    resolver_state_counts: dict[str, int]
    edge_case_counts: dict[str, int]
    exact_self_matched_count: int
    exact_multi_candidate_count: int
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Extraction validation
# ---------------------------------------------------------------------------


class LabelStatus(str, Enum):
    PENDING_INDEPENDENT_ANNOTATION = "PENDING_INDEPENDENT_ANNOTATION"
    INDEPENDENTLY_ANNOTATED = "INDEPENDENTLY_ANNOTATED"
    ADJUDICATED = "ADJUDICATED"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"


class BlindAnnotationItem(_Base):
    annotation_item_id: str
    activity_id: str
    source_field: str
    original_text: str
    stratum: str
    annotation_status: LabelStatus = LabelStatus.PENDING_INDEPENDENT_ANNOTATION
    annotator_id: str | None = None
    annotation_version: str | None = None
    annotated_fields: list[dict[str, Any]] = Field(default_factory=list)
    rationale: str | None = None
    review_status: str | None = None
    adjudication_status: str | None = None


class FieldMetric(_Base):
    field: str
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    exact_span_correct: int
    exact_span_total: int
    exact_span_accuracy: float | None = None
    validation_status: Literal[
        "INSUFFICIENT_VALIDATION_DATA", "COMPUTED_FROM_INDEPENDENT_LABELS"
    ]
    n_records: int


class ExtractionValidationSummary(_Base):
    validation_version: str = EXTRACTION_VALIDATION_VERSION
    extraction_rule_version: str
    annotation_protocol_version: str
    sample_size: int
    sample_seed: int
    label_status_counts: dict[str, int]
    metrics: list[FieldMetric] = Field(default_factory=list)
    overall_validation_status: str
    false_extraction_rate: float | None = None
    unsupported_extraction_rate: float | None = None
    abstention_rate: float | None = None
    note: str


# ---------------------------------------------------------------------------
# pA2 adjudication
# ---------------------------------------------------------------------------


class PA2ReviewQueueItem(_Base):
    activity_id: str
    priority: int
    priority_group: str
    current_disposition: str
    source_file: str
    source_payload_sha256: str
    raw_type: str | None
    raw_standard_type: str | None
    raw_relation: str | None
    raw_exponent_value: str | None
    raw_standard_value: str | None
    raw_standard_units: str | None
    assay_type: str | None
    assay_description: str | None
    data_validity_comment: str | None
    activity_comment: str | None
    adjudication_question: str
    recommended_response_schema: list[str]
    scientific_reference_keys: list[str]
    review_status: Literal["NOT_EXPERT_REVIEWED"] = "NOT_EXPERT_REVIEWED"
    reviewer: str | None = None
    review_date: str | None = None
    decision: str | None = None
    rationale: str | None = None
    disagreement: str | None = None
    final_adjudication_status: str | None = None


class PA2AdjudicationManifest(_Base):
    version: str = PA2_ADJUDICATION_VERSION
    source_review_version: str
    total_records: int
    priority_counts: dict[str, int]
    queue_file: str
    queue_sha256: str
    expert_reviewed_count: int
    note: str


# ---------------------------------------------------------------------------
# Qualification gate validation
# ---------------------------------------------------------------------------


class GateCaseResult(_Base):
    case_id: str
    case_category: str
    task_scope: str
    expected_gate_outcome: str
    actual_gate_outcome: str
    passed: bool
    rationale: str
    knowledge_status: Literal["RULE_BASED", "INDEPENDENTLY_REVIEWED", "PROVISIONAL"] = "PROVISIONAL"


class GateValidationSummary(_Base):
    version: str = QUALIFICATION_GATE_VALIDATION_VERSION
    framework_version: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    by_scope: dict[str, int]
    training_qualification_granted: int = 0
    cases: list[GateCaseResult] = Field(default_factory=list)
    note: str


__all__ = [
    "VALIDATION_VERSION",
    "COMPARABILITY_V2_RULE_VERSION",
    "IDENTITY_RESOLUTION_V1_VERSION",
    "EXTRACTION_VALIDATION_VERSION",
    "QUALIFICATION_GATE_VALIDATION_VERSION",
    "PA2_ADJUDICATION_VERSION",
    "ContextComparabilityState",
    "IdentityCompatibilityState",
    "PairAdmissibilityState",
    "AnalysisUse",
    "AxisDimension",
    "AxisAssessment",
    "ComparabilityV2Decision",
    "ResolverOutcome",
    "IdentityResolutionRecord",
    "IdentityFullResolutionManifest",
    "LabelStatus",
    "BlindAnnotationItem",
    "FieldMetric",
    "ExtractionValidationSummary",
    "PA2ReviewQueueItem",
    "PA2AdjudicationManifest",
    "GateCaseResult",
    "GateValidationSummary",
]

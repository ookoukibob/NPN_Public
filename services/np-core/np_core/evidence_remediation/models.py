"""Typed models and version constants for Phase 3.9.4 evidence semantic remediation.

Epistemic axes are kept separate: a value may be source-reported, rule-derived, curated,
computationally inferred or unresolved; extraction status is separate from validation status.
No model here asserts training qualification.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REMEDIATION_VERSION: str = "npn-evidence-remediation-1.0.0"
ENDPOINT_CLASSIFICATION_VERSION: str = "npn-endpoint-classification-1.0.0"
TEXT_SEMANTICS_VERSION: str = "npn-text-semantics-1.0.0"
PA2_REVIEW_VERSION: str = "npn-pa2-review-1.0.0"
IDENTITY_REMEDIATION_VERSION: str = "npn-identity-remediation-1.0.0"
ASSAY_EXTRACTION_VERSION: str = "npn-assay-extraction-1.0.0"
COMPARABILITY_EVAL_VERSION: str = "npn-comparability-eval-1.0.0"
QUALIFICATION_FRAMEWORK_VERSION: str = "npn-qualification-framework-1.0.0"


class EpistemicStatus(str, Enum):
    SOURCE_REPORTED = "SOURCE_REPORTED"
    RULE_DERIVED = "RULE_DERIVED"
    CURATED = "CURATED"
    COMPUTATIONALLY_INFERRED = "COMPUTATIONALLY_INFERRED"
    UNRESOLVED = "UNRESOLVED"


class ExtractionStatus(str, Enum):
    EXTRACTED = "EXTRACTED"
    AMBIGUOUS = "AMBIGUOUS"
    MISSING = "MISSING"
    CONFLICTING = "CONFLICTING"
    UNSUPPORTED = "UNSUPPORTED"


class ValidationStatus(str, Enum):
    NOT_VALIDATED = "NOT_VALIDATED"
    RULE_VALIDATED = "RULE_VALIDATED"
    INDEPENDENTLY_VALIDATED = "INDEPENDENTLY_VALIDATED"
    REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"


class EndpointClassification(str, Enum):
    CANONICAL_EXPLICIT = "CANONICAL_EXPLICIT"
    CASE_NORMALIZABLE = "CASE_NORMALIZABLE"
    TYPE_OVERRIDE = "TYPE_OVERRIDE"
    MULTI_INTERPRETATION = "MULTI_INTERPRETATION"
    MISSING_OR_UNSUPPORTED = "MISSING_OR_UNSUPPORTED"
    RAW_TEXT_ONLY = "RAW_TEXT_ONLY"


class EndpointRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activity_id: str
    raw_standard_type: str | None = None
    raw_type: str | None = None
    raw_standard_relation: str | None = None
    raw_standard_units: str | None = None
    raw_standard_value: str | None = None
    raw_value: str | None = None
    raw_relation: str | None = None
    raw_units: str | None = None
    parser_endpoint: str | None = None
    parser_status: str
    parser_reason: str
    parser_quarantined: bool
    classification: EndpointClassification
    canonical_endpoint: str | None = None
    candidate_endpoint: str | None = None
    candidate_measurement_present: bool | None = None
    candidate_conflict: bool = False
    scientific_confirmation_status: Literal["NOT_CONFIRMED_BY_RULE"] = (
        "NOT_CONFIRMED_BY_RULE"
    )
    requires_human_review: bool = False
    rationale: str


class TextRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activity_id: str
    field_name: Literal["standard_text_value", "text_value", "activity_comment", "data_validity_comment"]
    field_origin: Literal["STANDARD_TEXT_VALUE", "TEXT_VALUE", "ACTIVITY_COMMENT", "DATA_VALIDITY_COMMENT"]
    raw_text: str
    text_semantic_role: str
    candidate_projection_status: Literal["PRESERVED", "LOST", "NOT_APPLICABLE"]
    extraction_status: ExtractionStatus
    epistemic_status: EpistemicStatus
    validation_status: ValidationStatus
    source_span: dict[str, Any] | None = None
    extraction_rule_id: str | None = None
    extraction_rule_version: str | None = None
    extracted_value: Any = None
    requires_human_review: bool = False
    note: str | None = None


class PA2ReviewDisposition(str, Enum):
    SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED = "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED"
    SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED = "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED"
    CONTEXT_DESCRIPTION_CONFLICT = "CONTEXT_DESCRIPTION_CONFLICT"
    SOURCE_ANNOTATION_TENSION = "SOURCE_ANNOTATION_TENSION"
    NON_EXACT_RELATION_REQUIRES_REVIEW = "NON_EXACT_RELATION_REQUIRES_REVIEW"
    PARSER_QUARANTINED_REQUIRES_REVIEW = "PARSER_QUARANTINED_REQUIRES_REVIEW"
    SOURCE_VALIDITY_FLAGGED = "SOURCE_VALIDITY_FLAGGED"
    REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"


class PA2ReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activity_id: str
    audit_phase: str = "phase_3_9_4"
    review_version: str = PA2_REVIEW_VERSION
    raw_source_sha256: str
    source_file: str
    raw_payload_keys: list[str]
    raw_type: str | None
    raw_standard_type: str | None
    raw_standard_value: str | None
    raw_standard_units: str | None
    raw_value: str | None
    raw_value_units: str | None
    raw_relation: str | None
    raw_exponent_value: str | None
    assay_type: str | None
    assay_chembl_id: str | None
    assay_description: str | None
    target_chembl_id: str | None
    target_pref_name: str | None
    target_organism: str | None
    data_validity_comment: str | None
    activity_comment: str | None
    raw_standard_text_value: str | None
    raw_text_value: str | None
    description_has_schild_term: bool
    description_has_antagonist_term: bool
    description_has_agonist_only_term: bool
    description_neither_term: bool
    source_annotation_tension: Literal["PRESERVED"] = "PRESERVED"
    exponent_plausibility: Literal["WITHIN_COMMON_RANGE", "OUTSIDE_COMMON_RANGE", "NOT_PARSEABLE"]
    relation_is_exact: bool
    parser_endpoint: str | None
    parser_parse_status: str
    parser_reason: str
    parser_quarantined: bool
    parser_exponent: str | None
    parser_derived_concentration_nm: str | None
    parser_log_form: str | None
    candidate_endpoint: str | None
    candidate_value: str | None
    candidate_unit: str | None
    candidate_measurement_present: bool | None
    contract_representation: dict[str, Any]
    disposition: PA2ReviewDisposition
    disposition_basis: list[str]
    requires_human_review: bool
    review_status: Literal["NOT_EXPERT_REVIEWED"] = "NOT_EXPERT_REVIEWED"
    note: str


class MoleculeIdentityState(str, Enum):
    IDENTIFIER_RESOLVED = "IDENTIFIER_RESOLVED"
    STRUCTURE_RETRIEVED = "STRUCTURE_RETRIEVED"
    STRUCTURE_PARSED = "STRUCTURE_PARSED"
    STRUCTURE_NOT_AVAILABLE = "STRUCTURE_NOT_AVAILABLE"
    STRUCTURE_PARSE_FAILED = "STRUCTURE_PARSE_FAILED"
    SOURCE_STRUCTURE_CONFLICT = "SOURCE_STRUCTURE_CONFLICT"
    SOURCE_PARENT_CONFLICT = "SOURCE_PARENT_CONFLICT"
    EXACT_IDENTITY_ESTABLISHED = "EXACT_IDENTITY_ESTABLISHED"
    RELATED_IDENTITY_ESTABLISHED = "RELATED_IDENTITY_ESTABLISHED"
    IDENTITY_AMBIGUOUS = "IDENTITY_AMBIGUOUS"
    IDENTITY_UNSUPPORTED = "IDENTITY_UNSUPPORTED"


class MoleculeIdentityAuditRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    molecule_id: str
    identity_index_version: str
    identity_policy_version: str
    source_molecule_id_status: MoleculeIdentityState
    source_structure_present: bool
    source_structure_sha256: str | None = None
    structure_raw_smiles: str | None = None
    index_status: str
    error_code: str | None = None
    parent_molecule_id: str | None = None
    parent_differs: bool = False
    multi_fragment: bool = False
    isotope_flagged: bool = False
    full_inchikey: str | None = None
    parent_inchikey: str | None = None
    full_smiles: str | None = None
    full_formal_charge: int | None = None
    full_specified_stereo: int | None = None
    full_unspecified_stereo: int | None = None
    provisional_policy_flags: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    activity_count: int = 0
    note: str


class IdentityResolutionAudit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audit_version: str
    identity_index_version: str
    identity_policy_version: str
    molecule_states: dict[str, int]
    source_molecule_id_coverage: dict[str, Any]
    exact_vs_related_note: str
    resolver_reuse: str
    static_benchmark: dict[str, Any]
    unresolved_policy_questions: list[str]


class ExtractedField(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field_name: str
    value: Any
    original_text: str
    source_field: str
    source_span: dict[str, int] | None = None
    extraction_method: Literal["DETERMINISTIC_PATTERN", "CONTROLLED_VOCABULARY", "EXPLICIT_SOURCE_FIELD"]
    parser_version: str
    extraction_status: ExtractionStatus
    epistemic_status: EpistemicStatus
    validation_status: ValidationStatus
    confidence: None = None
    uncertainty_note: str | None = None
    conflicts: list[str] = Field(default_factory=list)


class AssayExtractionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activity_id: str
    assay_chembl_id: str | None = None
    source_file: str
    extraction_version: str = ASSAY_EXTRACTION_VERSION
    raw_assay_type: str | None = None
    raw_assay_description: str | None = None
    fields: list[ExtractedField] = Field(default_factory=list)
    unresolved_fields: list[str] = Field(default_factory=list)
    conflicting_fields: list[str] = Field(default_factory=list)
    field_count: int
    extraction_status: ExtractionStatus
    requires_human_review: bool = True


class ComparabilityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pair_id: str
    left_activity_id: str
    right_activity_id: str
    case_category: str
    state: str
    rule_version: str
    reasons: list[str]
    base_contract_state: str | None = None
    base_contract_reasons: list[str] = Field(default_factory=list)
    dimensions: list[dict[str, Any]]
    knowledge_status: Literal["RULE_BASED", "INDEPENDENTLY_REVIEWED", "PROVISIONAL"] = "RULE_BASED"
    reviewer_note: str | None = None


class QualificationDimension(str, Enum):
    PROVENANCE = "PROVENANCE"
    MOLECULAR_IDENTITY = "MOLECULAR_IDENTITY"
    MEASUREMENT_SEMANTICS = "MEASUREMENT_SEMANTICS"
    ASSAY_CONTEXT = "ASSAY_CONTEXT"
    SCIENTIFIC_COMPARABILITY = "SCIENTIFIC_COMPARABILITY"


class TaskScope(str, Enum):
    TARGET_SPECIFIC_AFFINITY = "TARGET_SPECIFIC_AFFINITY"
    FUNCTIONAL_ACTIVITY = "FUNCTIONAL_ACTIVITY"
    ASSAY_SPECIFIC = "ASSAY_SPECIFIC"
    CROSS_ASSAY_PREDICTION = "CROSS_ASSAY_PREDICTION"
    MECHANISTIC_INFERENCE = "MECHANISTIC_INFERENCE"


class QualificationStatus(str, Enum):
    NOT_ASSESSED = "NOT_ASSESSED"
    QUALIFICATION_CANDIDATE = "QUALIFICATION_CANDIDATE"
    REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"
    NOT_QUALIFIED = "NOT_QUALIFIED"
    QUALIFIED_FOR_SPECIFIC_USE = "QUALIFIED_FOR_SPECIFIC_USE"


class DimensionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: QualificationDimension
    status: str
    reason: str
    blocking: bool


class QualificationReadinessRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    activity_id: str
    framework_version: str = QUALIFICATION_FRAMEWORK_VERSION
    contract_version: str
    evidence_validation_status: str
    task_scope: TaskScope = TaskScope.TARGET_SPECIFIC_AFFINITY
    qualification_status: QualificationStatus = QualificationStatus.NOT_ASSESSED
    training_qualification: Literal["NOT_QUALIFIED"] = "NOT_QUALIFIED"
    dimensions: list[DimensionAssessment]
    blocking_reasons: list[str]
    human_review_required: bool
    note: str


class TaskRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_scope: TaskScope
    required_dimensions: list[str]
    hard_rejection_rules: list[str]
    abstention_rules: list[str]
    human_review_required: bool
    rationale: str


class QualificationFramework(BaseModel):
    model_config = ConfigDict(extra="forbid")
    framework_version: str = QUALIFICATION_FRAMEWORK_VERSION
    contract_version: str
    state_definitions: dict[str, str]
    dimension_definitions: dict[str, str]
    task_requirements: list[TaskRequirement]
    current_data_assessment: dict[str, Any]
    never_automatically_granted: list[str]


__all__ = [
    "REMEDIATION_VERSION",
    "ENDPOINT_CLASSIFICATION_VERSION",
    "TEXT_SEMANTICS_VERSION",
    "PA2_REVIEW_VERSION",
    "IDENTITY_REMEDIATION_VERSION",
    "ASSAY_EXTRACTION_VERSION",
    "COMPARABILITY_EVAL_VERSION",
    "QUALIFICATION_FRAMEWORK_VERSION",
    "EpistemicStatus",
    "ExtractionStatus",
    "ValidationStatus",
    "EndpointClassification",
    "EndpointRecord",
    "TextRecord",
    "PA2ReviewDisposition",
    "PA2ReviewRecord",
    "MoleculeIdentityState",
    "MoleculeIdentityAuditRecord",
    "IdentityResolutionAudit",
    "ExtractedField",
    "AssayExtractionRecord",
    "ComparabilityDecision",
    "QualificationDimension",
    "TaskScope",
    "QualificationStatus",
    "DimensionAssessment",
    "QualificationReadinessRecord",
    "TaskRequirement",
    "QualificationFramework",
]

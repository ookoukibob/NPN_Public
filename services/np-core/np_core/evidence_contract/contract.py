"""Evidence Contract v1 — typed, versioned, auditable scientific evidence semantics.

The contract is a read-only representation layer over frozen source evidence. It does not
rebuild, overwrite or migrate the frozen cache, candidate artifact or identity index, and it
does not train a model or qualify data for training.

Layers (kept as separate nested objects, never merged):

* Layer 0 ``raw_observation`` — the complete source payload, verbatim.
* Layer 1 ``parsed_observation`` — what the parser read, before normalisation.
* Layer 2 ``normalized_measurement`` — normalised quantity, unit, qualifier, censoring and
  normalisation steps, with an explicit refusal status.
* Layer 3 ``scientific_annotation`` / ``assay_context`` / ``identity_references`` /
  ``comparability`` — source-supported annotations, context, identity and comparability.
* Layer 4 is **not** part of an experimental record. ``ComputationalInferenceRecord`` is a
  separate type and ``EvidenceRecord.computational_inference`` is always ``None``.

The central invariant is: normalisation may add derived fields, but it may never erase the
uncertainty or the raw facts that produced them. Every derived field is traceable; conflicts
are preserved rather than overwritten; unresolved science stays explicit.
"""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from enum import Enum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..data.chembl import Measurement, parse_measurement
from ..evidence.model import Endpoint, Qualifier
from ..evidence.semantics import (
    action_type_text,
    assay_modality_for,
    functional_effect_for,
    is_functional_effect_record,
    mechanism_scope_for,
    target_family_or_unknown,
)

CONTRACT_VERSION: Final[str] = "npn-evidence-contract-v1.0.0"
MEASUREMENT_NORMALIZATION_VERSION: Final[str] = "npn-measurement-normalization-1.0.0"
PARSER_VERSION: Final[str] = "npn-chembl-activity-parser-1.0.0"
COMPARABILITY_RULE_VERSION: Final[str] = "npn-assay-comparability-1.0.0"
ABSTENTION_TAXONOMY_VERSION: Final[str] = "npn-abstention-taxonomy-1.0.0"
ANNOTATION_RULE_VERSION: Final[str] = "cns-mechanism-mapping-1.3.0"
IDENTITY_POLICY_VERSION: Final[str] = "layer-a-identity-v3"
IDENTITY_INDEX_VERSION: Final[str] = "layer-a-identity-index-v3"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_ID_RE = re.compile(r"^[a-z0-9]+:[0-9a-f]{32}$")

# ---------------------------------------------------------------------------
# Enumerations (closed vocabularies)
# ---------------------------------------------------------------------------


class QualifierValue(str, Enum):
    EXACT = "="
    LESS_THAN = "<"
    GREATER_THAN = ">"
    LESS_EQUAL = "<="
    GREATER_EQUAL = ">="
    APPROXIMATE = "~"
    UNSPECIFIED = "unspecified"


class MeasurementEndpoint(str, Enum):
    KI = "ki"
    KD = "kd"
    KI_APPARENT = "ki_apparent"
    KD_APPARENT = "kd_apparent"
    PA2 = "pa2"
    IC50 = "ic50"
    EC50 = "ec50"
    AC50 = "ac50"
    POTENCY = "potency"
    PERCENT_INHIBITION = "percent_inhibition"
    PERCENT_ACTIVATION = "percent_activation"
    EMAX = "emax"
    HILL_SLOPE = "hill_slope"
    KON = "kon"
    KOFF = "koff"
    KINACT = "kinact"
    T_HALF = "t_half"
    UPTAKE_INHIBITION = "uptake_inhibition"
    OTHER = "other"
    UNKNOWN = "unknown"


class MeasurementSemanticClass(str, Enum):
    BINDING_AFFINITY = "binding_affinity"
    APPARENT_BINDING_AFFINITY = "apparent_binding_affinity"
    FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY = "functional_antagonist_schild_potency"
    POTENCY_OR_EFFECT_MEASURE = "potency_or_effect_measure"
    PERCENT_EFFECT = "percent_effect"
    KINETIC_PARAMETER = "kinetic_parameter"
    CURVE_PARAMETER = "curve_parameter"
    UNKNOWN = "unknown"


class MeasurementScale(str, Enum):
    LINEAR_CONCENTRATION = "linear_concentration"
    LINEARIZED_CONCENTRATION_FROM_LOG = "linearized_concentration_from_log"
    NEGATIVE_LOG10_SCHILD = "negative_log10_schild"
    PERCENT_EFFECT = "percent_effect"
    RATE_CONSTANT = "rate_constant"
    DIMENSIONLESS = "dimensionless"
    UNKNOWN = "unknown"


class NormalizationStatus(str, Enum):
    NORMALIZED = "NORMALIZED"
    QUARANTINED = "QUARANTINED"


class AssayModality(str, Enum):
    BINDING = "binding"
    FUNCTIONAL = "functional"
    ADME = "adme"
    TOXICITY = "toxicity"
    PHYSICOCHEMICAL = "physicochemical"
    UNKNOWN = "unknown"


class MechanismValue(str, Enum):
    BINDING_ONLY = "binding_only"
    AGONIST = "agonist"
    PARTIAL_AGONIST = "partial_agonist"
    ANTAGONIST = "antagonist"
    INVERSE_AGONIST = "inverse_agonist"
    POSITIVE_ALLOSTERIC_MODULATOR = "positive_allosteric_modulator"
    NEGATIVE_ALLOSTERIC_MODULATOR = "negative_allosteric_modulator"
    ALLOSTERIC_MODULATOR_UNSPECIFIED = "allosteric_modulator_unspecified"
    TRANSPORTER_SUBSTRATE = "transporter_substrate"
    TRANSPORTER_INHIBITOR = "transporter_inhibitor"
    TRANSPORTER_RELEASER = "transporter_releaser"
    CHANNEL_BLOCKER = "channel_blocker"
    CHANNEL_OPENER = "channel_opener"
    ENZYME_INHIBITOR = "enzyme_inhibitor"
    ENZYME_SUBSTRATE = "enzyme_substrate"
    UNKNOWN = "unknown"


class FunctionalEffectValue(str, Enum):
    AGONIST = "agonist"
    PARTIAL_AGONIST = "partial_agonist"
    ANTAGONIST = "antagonist"
    INVERSE_AGONIST = "inverse_agonist"
    POSITIVE_ALLOSTERIC_MODULATOR = "positive_allosteric_modulator"
    NEGATIVE_ALLOSTERIC_MODULATOR = "negative_allosteric_modulator"
    ALLOSTERIC_MODULATOR_UNSPECIFIED = "allosteric_modulator_unspecified"
    ACTIVATOR = "activator"
    BLOCKER = "blocker"
    OPENER = "opener"
    INHIBITOR = "inhibitor"
    SUBSTRATE = "substrate"
    RELEASER = "releaser"
    UNKNOWN = "unknown"


class MechanismScope(str, Enum):
    FUNCTIONAL_EFFECT_SUPPORTED = "functional_effect_supported"
    FUNCTIONAL_EFFECT_UNKNOWN = "functional_effect_unknown"
    BINDING_OBSERVATION = "binding_observation"
    SOURCE_ACTION_ANNOTATION_ONLY = "source_action_annotation_only"
    UNCLASSIFIED = "unclassified"


class TargetFamily(str, Enum):
    GPCR = "gpcr"
    ION_CHANNEL = "ion_channel"
    TRANSPORTER = "transporter"
    ENZYME = "enzyme"
    KINASE = "kinase"
    NUCLEAR_RECEPTOR = "nuclear_receptor"
    OTHER = "other"
    UNKNOWN = "unknown"


class IdentityStatus(str, Enum):
    EXACT_STRUCTURE_IDENTITY = "EXACT_STRUCTURE_IDENTITY"
    SOURCE_MOLECULE_ID_ONLY = "SOURCE_MOLECULE_ID_ONLY"
    RELATED = "RELATED"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"
    SOURCE_CONFLICT = "SOURCE_CONFLICT"
    NOT_PROVIDED = "NOT_PROVIDED"


class ComparabilityState(str, Enum):
    COMPARABLE = "COMPARABLE"
    CONDITIONALLY_COMPARABLE = "CONDITIONALLY_COMPARABLE"
    NOT_COMPARABLE = "NOT_COMPARABLE"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"


class AbstentionCode(str, Enum):
    PARSE_FAILURE = "PARSE_FAILURE"
    UNSUPPORTED_MEASUREMENT_SEMANTICS = "UNSUPPORTED_MEASUREMENT_SEMANTICS"
    UNKNOWN_UNIT = "UNKNOWN_UNIT"
    AMBIGUOUS_IDENTITY = "AMBIGUOUS_IDENTITY"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    INSUFFICIENT_ASSAY_METADATA = "INSUFFICIENT_ASSAY_METADATA"
    INVALID_TRANSFORMATION_ASSUMPTIONS = "INVALID_TRANSFORMATION_ASSUMPTIONS"
    UNSUPPORTED_MOLECULAR_STATE = "UNSUPPORTED_MOLECULAR_STATE"
    MISSING_CRITICAL_CONTEXT = "MISSING_CRITICAL_CONTEXT"
    MISSING_NUMERIC_VALUE = "MISSING_NUMERIC_VALUE"
    TEXT_ONLY_OBSERVATION = "TEXT_ONLY_OBSERVATION"
    INVALID_MEASUREMENT_VALUE = "INVALID_MEASUREMENT_VALUE"
    SOURCE_PROJECTION_LOSS = "SOURCE_PROJECTION_LOSS"
    PROVISIONAL_POLICY_REQUIRES_REVIEW = "PROVISIONAL_POLICY_REQUIRES_REVIEW"
    IDENTITY_NOT_EXACT = "IDENTITY_NOT_EXACT"
    NO_COMPARATOR_PROVIDED = "NO_COMPARATOR_PROVIDED"


#: Existing converter drop reasons -> contract abstention code. The existing vocabulary is
#: preserved in the message; this table only classifies it into the structured taxonomy.
ABSTENTION_CODE_BY_DROP_REASON: Final[dict[str, AbstentionCode]] = {
    "unmapped_type": AbstentionCode.UNSUPPORTED_MEASUREMENT_SEMANTICS,
    "no_value": AbstentionCode.MISSING_NUMERIC_VALUE,
    "unconvertible_unit": AbstentionCode.UNKNOWN_UNIT,
    "percent_unit": AbstentionCode.UNSUPPORTED_MEASUREMENT_SEMANTICS,
    "unmapped_relation": AbstentionCode.UNSUPPORTED_MEASUREMENT_SEMANTICS,
    "non_positive_value": AbstentionCode.INVALID_MEASUREMENT_VALUE,
    "implausible_magnitude": AbstentionCode.INVALID_TRANSFORMATION_ASSUMPTIONS,
    "log_transform_inconsistent": AbstentionCode.INVALID_TRANSFORMATION_ASSUMPTIONS,
    "no_smiles": AbstentionCode.UNSUPPORTED_MOLECULAR_STATE,
    "unparseable_structure": AbstentionCode.UNSUPPORTED_MOLECULAR_STATE,
}

#: Raw resolution states (from np_core.layer_a.identity.ResolutionState) plus ID-mode state.
_RESOLUTION_STATES: Final[frozenset[str]] = frozenset({
    "EXACT_IDENTITY", "PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE",
    "TAUTOMER_DIFFERENCE", "STEREOISOMER_DIFFERENCE", "STEREO_UNSPECIFIED_MATCH",
    "CONSTITUTION_ONLY_MATCH", "NO_MATCH", "AMBIGUOUS_IDENTITY",
    "SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT",
    "SOURCE_STRUCTURE_UNAVAILABLE", "NOT_FOUND", "PARSE_FAILED",
    "SOURCE_MOLECULE_RECORD",
})
_RELATED_STATES: Final[frozenset[str]] = frozenset({
    "PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE", "TAUTOMER_DIFFERENCE",
    "STEREOISOMER_DIFFERENCE", "STEREO_UNSPECIFIED_MATCH", "CONSTITUTION_ONLY_MATCH",
    "SOURCE_STRUCTURE_UNAVAILABLE",
})
_CONCENTRATION_ENDPOINTS: Final[frozenset[MeasurementEndpoint]] = frozenset({
    MeasurementEndpoint.KI, MeasurementEndpoint.KD,
    MeasurementEndpoint.KI_APPARENT, MeasurementEndpoint.KD_APPARENT,
    MeasurementEndpoint.IC50, MeasurementEndpoint.EC50, MeasurementEndpoint.AC50,
})
_PERCENT_ENDPOINTS: Final[frozenset[MeasurementEndpoint]] = frozenset({
    MeasurementEndpoint.PERCENT_INHIBITION, MeasurementEndpoint.PERCENT_ACTIVATION,
    MeasurementEndpoint.EMAX,
})
_KINETIC_ENDPOINTS: Final[frozenset[MeasurementEndpoint]] = frozenset({
    MeasurementEndpoint.KON, MeasurementEndpoint.KOFF, MeasurementEndpoint.KINACT,
    MeasurementEndpoint.T_HALF,
})
_ENDPOINT_CLASS: Final[dict[MeasurementEndpoint, MeasurementSemanticClass]] = {
    MeasurementEndpoint.KI: MeasurementSemanticClass.BINDING_AFFINITY,
    MeasurementEndpoint.KD: MeasurementSemanticClass.BINDING_AFFINITY,
    MeasurementEndpoint.KI_APPARENT: MeasurementSemanticClass.APPARENT_BINDING_AFFINITY,
    MeasurementEndpoint.KD_APPARENT: MeasurementSemanticClass.APPARENT_BINDING_AFFINITY,
    MeasurementEndpoint.PA2: MeasurementSemanticClass.FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY,
    MeasurementEndpoint.IC50: MeasurementSemanticClass.POTENCY_OR_EFFECT_MEASURE,
    MeasurementEndpoint.EC50: MeasurementSemanticClass.POTENCY_OR_EFFECT_MEASURE,
    MeasurementEndpoint.AC50: MeasurementSemanticClass.POTENCY_OR_EFFECT_MEASURE,
    MeasurementEndpoint.POTENCY: MeasurementSemanticClass.POTENCY_OR_EFFECT_MEASURE,
    MeasurementEndpoint.UPTAKE_INHIBITION: MeasurementSemanticClass.POTENCY_OR_EFFECT_MEASURE,
    MeasurementEndpoint.PERCENT_INHIBITION: MeasurementSemanticClass.PERCENT_EFFECT,
    MeasurementEndpoint.PERCENT_ACTIVATION: MeasurementSemanticClass.PERCENT_EFFECT,
    MeasurementEndpoint.EMAX: MeasurementSemanticClass.PERCENT_EFFECT,
    MeasurementEndpoint.HILL_SLOPE: MeasurementSemanticClass.CURVE_PARAMETER,
    MeasurementEndpoint.KON: MeasurementSemanticClass.KINETIC_PARAMETER,
    MeasurementEndpoint.KOFF: MeasurementSemanticClass.KINETIC_PARAMETER,
    MeasurementEndpoint.KINACT: MeasurementSemanticClass.KINETIC_PARAMETER,
    MeasurementEndpoint.T_HALF: MeasurementSemanticClass.KINETIC_PARAMETER,
    MeasurementEndpoint.OTHER: MeasurementSemanticClass.UNKNOWN,
    MeasurementEndpoint.UNKNOWN: MeasurementSemanticClass.UNKNOWN,
}

_CRITICAL_ASSAY_FIELDS: Final[tuple[str, ...]] = (
    "species", "biological_system", "receptor_construct", "assay_format", "technique",
    "readout", "substrate_or_ligand", "temperature_c", "ph", "incubation",
)

#: Contract-level quarantine reasons (not parser reasons). Used when the parser accepted a
#: numeric value but the contract cannot represent it safely (for example an unsupported
#: semantic class or an unresolved pA2 relation direction).
_CONTRACT_QUARANTINE_REASONS: Final[frozenset[str]] = frozenset({
    "PA2_RELATION_DIRECTION_UNSUPPORTED",
    "UNSUPPORTED_MEASUREMENT_SEMANTICS",
    "UNSUPPORTED_MOLECULAR_STATE",
})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, UTF-8 text preserved."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: Any) -> str:
    return _sha256_text(canonical_json(value))


def _raw_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    return str(value)


def _finite_decimal(value: Decimal | None) -> bool:
    return value is not None and value.is_finite()


def compute_record_id(
    *, contract_version: str, source_system: str, activity_id: str, payload_sha256: str
) -> str:
    digest = _sha256_text(
        f"{contract_version}|{source_system}|{activity_id}|{payload_sha256}"
    )
    return f"ec1:{digest[:32]}"


def compute_measurement_id(record_id: str, normalized: "NormalizedMeasurement") -> str:
    digest = _sha256_text(f"{record_id}|{MEASUREMENT_NORMALIZATION_VERSION}|{canonical_json(normalized.model_dump(mode='json'))}")
    return f"meas:{digest[:32]}"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class SourceProvenance(_Base):
    source_system: str = "chembl"
    snapshot_id: str | None = None
    source_file: str | None = None
    cache_content_sha256: str | None = None
    cache_manifest_sha256: str | None = None
    candidate_dataset_id: str | None = None
    candidate_sha256: str | None = None
    candidate_manifest_sha256: str | None = None
    candidate_semantic_version: str | None = None
    candidate_transformation_version: str | None = None
    identity_policy_version: str | None = None
    identity_index_version: str | None = None
    retrieved_at: str | None = None
    license_notice: str | None = None
    raw_payload_sha256: str
    contract_version: str = CONTRACT_VERSION

    @field_validator("raw_payload_sha256")
    @classmethod
    def _hex(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("raw_payload_sha256 must be a lowercase 64-hex digest")
        return value

    @model_validator(mode="after")
    def _version(self) -> "SourceProvenance":
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError("source_provenance.contract_version is unsupported")
        for field in ("cache_content_sha256", "cache_manifest_sha256", "candidate_sha256",
                      "candidate_manifest_sha256"):
            value = getattr(self, field)
            if value is not None and not _SHA256_RE.match(value):
                raise ValueError(f"{field} must be a lowercase 64-hex digest")
        return self


class RawObservation(_Base):
    payload: dict[str, Any]
    source_record_id: str
    payload_sha256: str
    source_field_names: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> "RawObservation":
        if not _SHA256_RE.match(self.payload_sha256):
            raise ValueError("raw_observation.payload_sha256 must be a lowercase 64-hex digest")
        actual = canonical_sha256(self.payload)
        if actual != self.payload_sha256:
            raise ValueError("raw_observation.payload_sha256 does not match canonical payload hash")
        if str(self.payload.get("activity_id")) != self.source_record_id:
            raise ValueError("raw_observation.source_record_id does not match payload.activity_id")
        if sorted(self.payload.keys()) != self.source_field_names:
            raise ValueError("raw_observation.source_field_names must equal sorted payload keys")
        return self


class NumericParse(_Base):
    raw: str
    status: Literal["ok", "absent", "not_numeric", "non_finite"]
    decimal_value: Decimal | None = None

    @model_validator(mode="after")
    def _status(self) -> "NumericParse":
        if self.status == "ok" and not _finite_decimal(self.decimal_value):
            raise ValueError("numeric_parse status ok requires a finite decimal_value")
        if self.status != "ok" and self.decimal_value is not None:
            raise ValueError("numeric_parse with non-ok status must not carry a decimal_value")
        return self


class RelationParse(_Base):
    raw: str
    outcome: str
    source_field: str
    qualifier: QualifierValue | None = None


class LogParse(_Base):
    log_form: str | None = None
    declared_unit: str | None = None
    label: str | None = None
    exponent_raw: str = ""
    exponent: Decimal | None = None

    @model_validator(mode="after")
    def _exponent(self) -> "LogParse":
        if self.exponent is not None and not _finite_decimal(self.exponent):
            raise ValueError("log_parse.exponent must be finite")
        return self


class ParsedObservation(_Base):
    activity_id: str
    raw_standard_type: str | None
    raw_type: str | None
    raw_standard_value: str | None
    raw_standard_units: str | None
    raw_standard_relation: str | None
    raw_relation: str | None
    raw_value: str | None
    raw_units: str | None
    raw_standard_upper_value: str | None
    raw_upper_value: str | None
    raw_standard_text_value: str | None
    raw_text_value: str | None
    raw_activity_comment: str | None
    raw_data_validity_comment: str | None
    raw_assay_type: str | None
    raw_assay_description: str | None
    raw_assay_chembl_id: str | None
    raw_action_type: str | None
    raw_target_chembl_id: str | None
    raw_target_organism: str | None
    raw_target_pref_name: str | None
    raw_assay_variant_mutation: str | None
    raw_assay_variant_accession: str | None
    raw_bao_label: str | None
    raw_bao_endpoint: str | None
    raw_potential_duplicate: int | None
    raw_potential_duplicate_status: Literal["ok", "absent", "not_parseable"]
    raw_pchembl_value: float | None
    raw_pchembl_value_status: Literal["ok", "absent", "not_parseable"]
    raw_molecule_chembl_id: str | None
    raw_parent_molecule_chembl_id: str | None
    raw_canonical_smiles: str | None
    raw_document_chembl_id: str | None
    raw_record_id: str | None
    raw_src_id: str | None
    numeric_parse: NumericParse
    relation_parse: RelationParse
    log_parse: LogParse
    endpoint_raw: str | None
    endpoint_parsed: MeasurementEndpoint | None
    parse_status: str
    parse_reason: str
    parse_quarantined: bool
    parse_notes: list[str] = Field(default_factory=list)

    @field_validator("raw_pchembl_value")
    @classmethod
    def _finite_pchembl(cls, value: float | None) -> float | None:
        if value is not None and (value != value or value in (float("inf"), float("-inf"))):
            raise ValueError("raw_pchembl_value must be finite or null")
        return value


class NormalizationStep(_Base):
    step: str
    rule_id: str
    rule_version: str = MEASUREMENT_NORMALIZATION_VERSION
    inputs: list[str]
    outputs: list[str]
    description: str

    @model_validator(mode="after")
    def _rule_version(self) -> "NormalizationStep":
        if not self.rule_version:
            raise ValueError("normalization step requires rule_version")
        if not self.inputs or not self.outputs:
            raise ValueError("normalization step requires inputs and outputs")
        return self


class Interval(_Base):
    lower: Decimal | None = None
    upper: Decimal | None = None
    unit: str
    interpretation: Literal["CONCENTRATION", "PERCENT"]

    @model_validator(mode="after")
    def _bounds(self) -> "Interval":
        for value in (self.lower, self.upper):
            if value is not None and not _finite_decimal(value):
                raise ValueError("interval bounds must be finite")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("interval lower bound exceeds upper bound")
        if self.lower is None and self.upper is None:
            raise ValueError("an interval must have at least one bound")
        return self


class PA2Observation(_Base):
    pa2_value: Decimal
    scale: Literal["negative_log10_schild"] = "negative_log10_schild"
    derived_concentration_nm: Decimal
    relation: QualifierValue | None = None
    relation_direction_requires_review: bool

    @model_validator(mode="after")
    def _pa2(self) -> "PA2Observation":
        if not _finite_decimal(self.pa2_value):
            raise ValueError("pa2_value must be finite")
        if not _finite_decimal(self.derived_concentration_nm) or self.derived_concentration_nm <= 0:
            raise ValueError("derived_concentration_nm must be finite and positive")
        if self.relation != QualifierValue.EXACT and not self.relation_direction_requires_review:
            raise ValueError("non-exact pA2 relation must be marked relation_direction_requires_review")
        if self.relation == QualifierValue.EXACT and self.relation_direction_requires_review:
            raise ValueError("exact pA2 relation must not be marked relation_direction_requires_review")
        return self


class NormalizedMeasurement(_Base):
    endpoint: MeasurementEndpoint | None = None
    semantic_class: MeasurementSemanticClass | None = None
    normalized_value: Decimal | None = None
    normalized_unit: str | None = None
    scale: MeasurementScale | None = None
    qualifier: QualifierValue | None = None
    is_censored: bool
    point_estimate_valid: bool
    interval: Interval | None = None
    derived_concentration_nm: Decimal | None = None
    pa2: PA2Observation | None = None
    normalization_status: NormalizationStatus
    quarantine_reason: str | None = None
    normalization_version: str = MEASUREMENT_NORMALIZATION_VERSION
    normalization_steps: list[NormalizationStep]

    @model_validator(mode="after")
    def _measurement(self) -> "NormalizedMeasurement":
        if self.normalization_version != MEASUREMENT_NORMALIZATION_VERSION:
            raise ValueError("unsupported measurement normalization version")
        if not self.normalization_steps:
            raise ValueError("normalized_measurement requires normalization_steps")
        if self.normalization_status == NormalizationStatus.QUARANTINED:
            if any(v is not None for v in (self.normalized_value, self.normalized_unit, self.scale,
                                           self.interval, self.pa2, self.derived_concentration_nm)):
                raise ValueError("quarantined measurement must not carry a normalized value, unit, interval or pA2")
            if not self.quarantine_reason:
                raise ValueError("quarantined measurement requires quarantine_reason")
            if self.point_estimate_valid:
                raise ValueError("quarantined measurement cannot be a valid point estimate")
            if not self.is_censored:
                raise ValueError("quarantined measurement must be marked censored/not exact")
            return self
        # NORMALIZED
        if self.quarantine_reason is not None:
            raise ValueError("normalized measurement must not carry quarantine_reason")
        if self.endpoint is None or self.semantic_class is None:
            raise ValueError("normalized measurement requires endpoint and semantic_class")
        if self.normalized_value is None or not _finite_decimal(self.normalized_value):
            raise ValueError("normalized measurement requires a finite normalized_value")
        if not self.normalized_unit or self.scale is None or self.qualifier is None:
            raise ValueError("normalized measurement requires normalized_unit, scale and qualifier")
        if self.semantic_class != _ENDPOINT_CLASS[self.endpoint]:
            raise ValueError("semantic_class does not match the measurement endpoint")
        exact = self.qualifier == QualifierValue.EXACT
        if self.is_censored == exact:
            raise ValueError("is_censored must be true exactly when qualifier is not '='")
        if self.point_estimate_valid != exact:
            raise ValueError("point_estimate_valid must be true exactly when qualifier is '='")
        if self.endpoint == MeasurementEndpoint.PA2:
            if self.semantic_class != MeasurementSemanticClass.FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY:
                raise ValueError("pA2 must be a functional Schild potency, never a binding affinity")
            if self.pa2 is None or self.derived_concentration_nm is None:
                raise ValueError("pA2 requires pa2 details and a separately labelled derived concentration")
            if self.scale != MeasurementScale.NEGATIVE_LOG10_SCHILD:
                raise ValueError("pA2 scale must be negative_log10_schild")
            if self.normalized_unit != "dimensionless":
                raise ValueError("pA2 native normalized unit must be dimensionless")
            if self.pa2.pa2_value != self.normalized_value:
                raise ValueError("pA2 normalized_value must equal pa2.pa2_value")
            if self.pa2.derived_concentration_nm != self.derived_concentration_nm:
                raise ValueError("derived_concentration_nm must equal pa2.derived_concentration_nm")
            if self.interval is not None:
                raise ValueError("pA2 must not expose a concentration interval as a binding interval")
            if self.pa2.relation != self.qualifier:
                raise ValueError("pA2 relation must equal measurement qualifier")
            if not exact and not self.pa2.relation_direction_requires_review:
                raise ValueError("non-exact pA2 requires relation_direction_requires_review")
            return self
        if self.pa2 is not None:
            raise ValueError("pa2 details are only allowed when endpoint is pa2")
        if self.endpoint in _CONCENTRATION_ENDPOINTS:
            if self.normalized_unit != "nM":
                raise ValueError("concentration endpoints normalize to nM")
            if self.normalized_value <= 0 or self.normalized_value > Decimal("1e9"):
                raise ValueError("concentration must be positive and at most 1 mol/L (1e9 nM)")
            if self.scale not in (MeasurementScale.LINEAR_CONCENTRATION,
                                  MeasurementScale.LINEARIZED_CONCENTRATION_FROM_LOG):
                raise ValueError("concentration scale is invalid")
            if exact:
                if self.interval is None or self.interval.lower != self.normalized_value or self.interval.upper != self.normalized_value:
                    raise ValueError("exact concentration requires a point interval [v, v]")
            elif self.qualifier in (QualifierValue.GREATER_THAN, QualifierValue.GREATER_EQUAL):
                if self.interval is None or self.interval.lower != self.normalized_value or self.interval.upper is not None:
                    raise ValueError("greater-than concentration requires [v, None] interval")
            elif self.qualifier in (QualifierValue.LESS_THAN, QualifierValue.LESS_EQUAL):
                if self.interval is None or self.interval.lower is not None or self.interval.upper != self.normalized_value:
                    raise ValueError("less-than concentration requires [None, v] interval")
            else:
                if self.interval is not None:
                    raise ValueError("approximate/unspecified concentration must not carry an interval")
        elif self.endpoint in _PERCENT_ENDPOINTS:
            if self.normalized_unit not in ("%", "percent", "unitless_percent"):
                raise ValueError("percent endpoints normalize to percent units")
            if self.scale != MeasurementScale.PERCENT_EFFECT:
                raise ValueError("percent endpoint scale must be percent_effect")
            if exact:
                if self.interval is None or self.interval.lower != self.normalized_value or self.interval.upper != self.normalized_value:
                    raise ValueError("exact percent requires a point interval [v, v]")
            elif self.qualifier in (QualifierValue.GREATER_THAN, QualifierValue.GREATER_EQUAL):
                if self.interval is None or self.interval.lower != self.normalized_value or self.interval.upper is not None:
                    raise ValueError("greater-than percent requires [v, None] interval")
            elif self.qualifier in (QualifierValue.LESS_THAN, QualifierValue.LESS_EQUAL):
                if self.interval is None or self.interval.lower is not None or self.interval.upper != self.normalized_value:
                    raise ValueError("less-than percent requires [None, v] interval")
            else:
                if self.interval is not None:
                    raise ValueError("approximate/unspecified percent must not carry an interval")
        elif self.endpoint in _KINETIC_ENDPOINTS:
            if self.scale != MeasurementScale.RATE_CONSTANT:
                raise ValueError("kinetic endpoints must use rate_constant scale")
            if self.interval is not None and self.qualifier != QualifierValue.EXACT:
                raise ValueError("kinetic endpoints do not carry constructed intervals in v1")
        else:
            if self.endpoint not in (MeasurementEndpoint.HILL_SLOPE, MeasurementEndpoint.OTHER,
                                     MeasurementEndpoint.UNKNOWN):
                raise ValueError("unsupported endpoint in normalized measurement")
        return self


class AssaySystemContext(_Base):
    species: str | None = None
    biological_system: str | None = None
    cell_line: str | None = None
    tissue: str | None = None
    expression_system: str | None = None
    receptor_construct: str | None = None
    isoform: str | None = None
    assay_format: str | None = None
    technique: str | None = None
    readout: str | None = None
    substrate_or_ligand: str | None = None
    temperature_c: float | None = None
    ph: float | None = None
    incubation: str | None = None
    extraction_status: Literal["STRUCTURED", "PARTIAL", "RAW_TEXT_ONLY", "MISSING"]
    missing_fields: list[str]

    @model_validator(mode="after")
    def _missing(self) -> "AssaySystemContext":
        expected = [f for f in _CRITICAL_ASSAY_FIELDS if getattr(self, f) in (None, "")]
        if self.missing_fields != expected:
            raise ValueError("assay_system.missing_fields must equal the missing critical fields")
        if self.extraction_status == "STRUCTURED" and expected:
            raise ValueError("STRUCTURED assay system cannot have missing critical fields")
        if self.extraction_status != "STRUCTURED" and not expected:
            raise ValueError("assay system with no missing critical fields must be STRUCTURED")
        if self.temperature_c is not None and not (-273.15 < self.temperature_c < 1000):
            raise ValueError("temperature_c is outside a physical range")
        if self.ph is not None and not (0.0 <= self.ph <= 14.0):
            raise ValueError("ph must be between 0 and 14")
        return self


class AssayContext(_Base):
    assay_chembl_id: str | None = None
    assay_type_raw: str | None = None
    assay_modality: AssayModality
    assay_description_raw: str | None = None
    target_id: str | None = None
    source_target_id: str | None = None
    target_name: str | None = None
    target_organism_declared: str | None = None
    target_organism_role: Literal["TARGET_RECORD_ORGANISM_NOT_ASSAY_SYSTEM"] = (
        "TARGET_RECORD_ORGANISM_NOT_ASSAY_SYSTEM"
    )
    target_variant: str | None = None
    target_variant_accession: str | None = None
    bao_label: str | None = None
    bao_endpoint: str | None = None
    technique: str | None = None
    assay_system: AssaySystemContext
    metadata_status: Literal["COMPLETE", "PARTIAL", "RAW_TEXT_ONLY", "MISSING"]

    @model_validator(mode="after")
    def _modality(self) -> "AssayContext":
        if self.assay_type_raw is not None:
            expected = assay_modality_for(self.assay_type_raw)
            if self.assay_modality.value != expected:
                raise ValueError("assay_context.assay_modality does not match assay_type_raw")
        expected_status = {
            "STRUCTURED": "COMPLETE", "PARTIAL": "PARTIAL",
            "RAW_TEXT_ONLY": "RAW_TEXT_ONLY", "MISSING": "MISSING",
        }[self.assay_system.extraction_status]
        if self.metadata_status != expected_status:
            raise ValueError("assay_context.metadata_status does not match assay_system.extraction_status")
        return self


class AnnotationProvenance(_Base):
    field: str
    layer: Literal["layer_0_raw_source", "layer_1_parsed_observation",
                   "layer_2_normalized_measurement", "layer_3_scientific_annotation",
                   "layer_1_to_candidate_projection", "layer_2_to_candidate_projection"]
    origin: Literal["SOURCE", "DERIVED_RULE", "JOINED", "CONSTANT", "UNRESOLVED"]
    rule_id: str | None = None
    rule_version: str | None = None
    input_fields: list[str] = Field(default_factory=list)
    output_fields: list[str] = Field(default_factory=list)
    note: str | None = None


class ScientificAnnotation(_Base):
    mechanism: MechanismValue
    source_action_type: str | None = None
    target_family: TargetFamily
    assay_modality: AssayModality
    functional_effect: FunctionalEffectValue | None = None
    mechanism_scope: MechanismScope
    functional_effect_record_eligible: bool
    annotation_status: Literal["ASSESSED", "NOT_ASSESSED_QUARANTINED"]
    review_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _scope(self) -> "ScientificAnnotation":
        expected_effect = functional_effect_for(self.source_action_type, self.assay_modality.value)
        actual_effect = self.functional_effect.value if self.functional_effect is not None else None
        if expected_effect != actual_effect:
            raise ValueError(
                "functional_effect does not match the source action and assay modality "
                f"(expected {expected_effect!r}, got {actual_effect!r})"
            )
        expected_scope = mechanism_scope_for(
            assay_modality=self.assay_modality.value,
            functional_effect=actual_effect,
            mechanism=self.mechanism.value,
            source_action_type=self.source_action_type,
        )
        if self.mechanism_scope.value != expected_scope:
            raise ValueError(
                f"mechanism_scope must be {expected_scope!r} for these fields, got {self.mechanism_scope.value!r}"
            )
        expected_eligible = is_functional_effect_record({
            "assay_modality": self.assay_modality.value,
            "functional_effect": actual_effect,
            "mechanism": self.mechanism.value,
            "source_action_type": self.source_action_type,
        })
        if self.functional_effect_record_eligible != expected_eligible:
            raise ValueError("functional_effect_record_eligible does not match the shared scope rule")
        if self.annotation_status == "ASSESSED" and self.mechanism_scope == MechanismScope.UNCLASSIFIED:
            if self.assay_modality in (AssayModality.BINDING, AssayModality.FUNCTIONAL):
                raise ValueError(
                    "an assessed binding/functional annotation cannot have unclassified mechanism_scope"
                )
            if self.mechanism != MechanismValue.UNKNOWN:
                raise ValueError("unclassified scope cannot carry a mechanism claim")
        if self.annotation_status == "ASSESSED" and self.assay_modality not in (
            AssayModality.BINDING, AssayModality.FUNCTIONAL
        ) and self.mechanism != MechanismValue.UNKNOWN:
            raise ValueError("non-binding/functional modalities cannot carry a mechanism claim")
        return self


class IdentityCandidate(_Base):
    candidate_id: str
    state: str
    observations: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def _state(self) -> "IdentityCandidate":
        if self.state not in _RELATED_STATES:
            raise ValueError(f"related identity candidate state must be a related state, got {self.state!r}")
        if not self.candidate_id:
            raise ValueError("identity candidate requires candidate_id")
        return self


class ChemicalIdentityReference(_Base):
    status: IdentityStatus
    resolution_state: str | None = None
    resolution_policy_version: str | None = None
    identity_index_version: str | None = None
    source_molecule_id: str | None = None
    source_parent_molecule_id: str | None = None
    query_structure_raw: str | None = None
    source_structure_raw: str | None = None
    source_structure_sha256: str | None = None
    exact_molecule_ids: list[str] = Field(default_factory=list)
    related_candidates: list[IdentityCandidate] = Field(default_factory=list)
    source_structure_variants: list[str | None] = Field(default_factory=list)
    source_parent_variants: list[str | None] = Field(default_factory=list)
    provisional_policy_flags: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    note: str | None = None

    @model_validator(mode="after")
    def _identity(self) -> "ChemicalIdentityReference":
        if self.source_structure_raw is not None and self.source_structure_sha256 is not None:
            if _sha256_text(self.source_structure_raw) != self.source_structure_sha256:
                raise ValueError("source_structure_sha256 does not match source_structure_raw")
        if self.source_structure_raw is not None and self.source_structure_sha256 is None:
            raise ValueError("source_structure_sha256 is required when source_structure_raw is present")
        if self.resolution_state is not None:
            if self.resolution_state not in _RESOLUTION_STATES:
                raise ValueError(f"unsupported resolution_state {self.resolution_state!r}")
            if self.resolution_policy_version != IDENTITY_POLICY_VERSION:
                raise ValueError(
                    f"resolution requires identity policy {IDENTITY_POLICY_VERSION!r}"
                )
        state = self.resolution_state
        if state == "EXACT_IDENTITY":
            if self.status != IdentityStatus.EXACT_STRUCTURE_IDENTITY or not self.exact_molecule_ids:
                raise ValueError("EXACT_IDENTITY requires EXACT_STRUCTURE_IDENTITY and exact_molecule_ids")
        elif state == "SOURCE_MOLECULE_RECORD":
            if self.status != IdentityStatus.SOURCE_MOLECULE_ID_ONLY:
                raise ValueError("SOURCE_MOLECULE_RECORD requires SOURCE_MOLECULE_ID_ONLY")
            if self.exact_molecule_ids:
                raise ValueError("source molecule ID is not a structure-exact identity")
        elif state in _RELATED_STATES:
            if self.status != IdentityStatus.RELATED or self.exact_molecule_ids:
                raise ValueError("related resolution state must be RELATED with no exact_molecule_ids")
            if not self.related_candidates:
                raise ValueError("related resolution state requires related_candidates")
        elif state == "AMBIGUOUS_IDENTITY":
            if self.status != IdentityStatus.AMBIGUOUS or self.exact_molecule_ids:
                raise ValueError("AMBIGUOUS_IDENTITY must be AMBIGUOUS with no exact_molecule_ids")
            if not self.related_candidates:
                raise ValueError("AMBIGUOUS_IDENTITY requires related_candidates")
        elif state in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
            if self.status != IdentityStatus.SOURCE_CONFLICT or self.exact_molecule_ids:
                raise ValueError("source conflict must be SOURCE_CONFLICT with no exact_molecule_ids")
            if not (self.source_structure_variants or self.source_parent_variants):
                raise ValueError("source conflict requires preserved variants")
        elif state in ("SOURCE_STRUCTURE_UNAVAILABLE", "PARSE_FAILED", "NOT_FOUND"):
            if self.status != IdentityStatus.UNRESOLVED or self.exact_molecule_ids:
                raise ValueError("unresolved resolution state must be UNRESOLVED with no exact_molecule_ids")
        elif state == "NO_MATCH":
            if self.status not in (IdentityStatus.UNRESOLVED, IdentityStatus.NOT_PROVIDED):
                raise ValueError("NO_MATCH must not assert an exact or related identity")
        elif state is None:
            if self.status not in (IdentityStatus.NOT_PROVIDED, IdentityStatus.UNRESOLVED):
                raise ValueError("identity status without a resolution state must be NOT_PROVIDED or UNRESOLVED")
            if self.exact_molecule_ids:
                raise ValueError("exact_molecule_ids require an EXACT_IDENTITY resolution state")
        else:
            raise ValueError(f"unhandled resolution state {state!r}")
        if state in ("TAUTOMER_DIFFERENCE",):
            if "B13_TAUTOMER_POLICY_PROVISIONAL" not in self.provisional_policy_flags:
                raise ValueError("tautomer relation requires B13_TAUTOMER_POLICY_PROVISIONAL")
        if state in ("STEREO_UNSPECIFIED_MATCH", "CONSTITUTION_ONLY_MATCH",
                     "TAUTOMER_DIFFERENCE", "SOURCE_STRUCTURE_UNAVAILABLE", "AMBIGUOUS_IDENTITY"):
            if not self.requires_human_review:
                raise ValueError("provisional/ambiguous identity requires human review")
        if self.source_structure_raw and "." in self.source_structure_raw:
            if "B18_MIXTURE_POLICY_G08_PROVISIONAL" not in self.provisional_policy_flags:
                raise ValueError("multi-fragment source structure requires B18_MIXTURE_POLICY_G08_PROVISIONAL")
            if not self.requires_human_review:
                raise ValueError("multi-fragment source structure requires human review (G-08 unresolved)")
        return self


class EvidenceIdentity(_Base):
    source_system: str
    source_record_id: str
    source_record_id_secondary: str | None = None
    document_chembl_id: str | None = None
    assay_chembl_id: str | None = None
    source_file: str | None = None
    source_payload_sha256: str

    @field_validator("source_payload_sha256")
    @classmethod
    def _hex(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("source_payload_sha256 must be a lowercase 64-hex digest")
        return value


class TargetIdentityReference(_Base):
    target_id_internal: str | None = None
    source_target_id: str | None = None
    target_name: str | None = None
    target_organism_declared: str | None = None
    target_family: TargetFamily
    target_organism_role: Literal["TARGET_RECORD_ORGANISM_NOT_ASSAY_SYSTEM"] = (
        "TARGET_RECORD_ORGANISM_NOT_ASSAY_SYSTEM"
    )


class AssayIdentityReference(_Base):
    assay_chembl_id: str | None = None
    document_chembl_id: str | None = None
    assay_type_raw: str | None = None
    assay_modality: AssayModality
    bao_label: str | None = None
    bao_endpoint: str | None = None
    technique: str | None = None


class MeasurementIdentityReference(_Base):
    measurement_id: str
    source_record_id: str
    normalization_version: str = MEASUREMENT_NORMALIZATION_VERSION

    @field_validator("measurement_id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not _HEX_ID_RE.match(value):
            raise ValueError("measurement_id must look like 'meas:<32 hex>'")
        return value


class IdentityReferences(_Base):
    evidence: EvidenceIdentity
    chemical: ChemicalIdentityReference
    target: TargetIdentityReference
    assay: AssayIdentityReference
    measurement: MeasurementIdentityReference


class ComparabilityDimension(_Base):
    dimension: str
    left_value: Any | None = None
    right_value: Any | None = None
    relation: Literal["MATCH", "MISMATCH", "UNKNOWN"]
    criticality: Literal["CRITICAL", "IMPORTANT"]
    effect: Literal["NONE", "CONDITIONAL", "NOT_COMPARABLE", "INSUFFICIENT", "REVIEW"]
    reason: str


class ComparabilityAssessment(_Base):
    state: ComparabilityState
    rule_version: str = COMPARABILITY_RULE_VERSION
    reasons: list[str]
    dimensions: list[ComparabilityDimension] = Field(default_factory=list)

    @model_validator(mode="after")
    def _state(self) -> "ComparabilityAssessment":
        if self.rule_version != COMPARABILITY_RULE_VERSION:
            raise ValueError("unsupported comparability rule_version")
        if not self.reasons:
            raise ValueError("comparability assessment requires explicit reasons")
        if not self.dimensions:
            if self.state != ComparabilityState.INSUFFICIENT_INFORMATION:
                raise ValueError("a single record without a comparator is INSUFFICIENT_INFORMATION")
            return self
        effects = {d.effect for d in self.dimensions}
        if "NOT_COMPARABLE" in effects:
            expected = ComparabilityState.NOT_COMPARABLE
        elif "REVIEW" in effects:
            expected = ComparabilityState.REQUIRES_REVIEW
        elif "INSUFFICIENT" in effects:
            expected = ComparabilityState.INSUFFICIENT_INFORMATION
        elif "CONDITIONAL" in effects:
            expected = ComparabilityState.CONDITIONALLY_COMPARABLE
        else:
            expected = ComparabilityState.COMPARABLE
        if self.state != expected:
            raise ValueError(f"comparability state must be {expected.value} for its dimension effects")
        for dim in self.dimensions:
            if dim.relation == "MATCH" and dim.effect != "NONE":
                raise ValueError("a matching dimension cannot have a non-NONE effect")
            if dim.relation == "MISMATCH" and dim.effect == "NONE":
                raise ValueError("a mismatching dimension must have an explicit effect")
            if dim.relation == "UNKNOWN" and dim.effect == "NONE":
                raise ValueError("an unknown dimension must have an explicit effect")
            if dim.effect == "REVIEW" and dim.relation != "UNKNOWN":
                raise ValueError("a REVIEW effect must be attached to an UNKNOWN relation")
        return self


class CandidateProjection(_Base):
    provided: bool = False
    activity_id: str | None = None
    endpoint: str | None = None
    value: Decimal | None = None
    unit: str | None = None
    qualifier: str | None = None
    parse_status: str | None = None
    measurement_present: bool | None = None
    disposition: str | None = None
    drop_reason: str | None = None
    mechanism: str | None = None
    source_action_type: str | None = None
    target_family: str | None = None
    assay_modality: str | None = None
    functional_effect: str | None = None
    activity_comment: str | None = None
    data_validity_comment: str | None = None
    standard_text_value: str | None = None
    text_value: str | None = None

    @model_validator(mode="after")
    def _provided(self) -> "CandidateProjection":
        if self.provided and not self.activity_id:
            raise ValueError("provided candidate projection requires activity_id")
        if not self.provided and self.activity_id is not None:
            raise ValueError("non-provided candidate projection must not carry activity_id")
        if self.value is not None and not _finite_decimal(self.value):
            raise ValueError("candidate value must be finite or null")
        return self


class ConflictValue(_Base):
    source: str
    field: str
    value: Any
    note: str | None = None


class EvidenceConflict(_Base):
    conflict_id: str
    dimension: str
    layer: str
    values: list[ConflictValue] = Field(min_length=2)
    status: Literal["PRESERVED_UNRESOLVED"] = "PRESERVED_UNRESOLVED"
    requires_review: bool = True
    note: str

    @model_validator(mode="after")
    def _conflict(self) -> "EvidenceConflict":
        if not self.conflict_id or not self.dimension or not self.note:
            raise ValueError("conflict requires conflict_id, dimension and note")
        return self


class Abstention(_Base):
    code: AbstentionCode
    category: Literal["MEASUREMENT", "IDENTITY", "ASSAY_CONTEXT", "PROVENANCE", "COMPARABILITY", "CONTRACT"]
    layer: str
    message: str
    field_paths: list[str] = Field(default_factory=list)
    blocks: list[str] = Field(default_factory=list)
    blocking: bool
    related_reason: str | None = None

    @model_validator(mode="after")
    def _abstention(self) -> "Abstention":
        if not self.message:
            raise ValueError("abstention requires a message")
        if self.blocking and not self.blocks:
            raise ValueError("blocking abstention must state what it blocks")
        return self


class EvidenceRecord(_Base):
    contract_version: str = CONTRACT_VERSION
    record_id: str
    record_kind: Literal["experimental_observation"] = "experimental_observation"
    validation_status: Literal[
        "VALID", "VALID_WITH_ABSTENTION", "VALID_WITH_UNRESOLVED_CONFLICTS",
        "VALID_WITH_ABSTENTION_AND_CONFLICTS",
    ]
    training_qualification: Literal["NOT_QUALIFIED"] = "NOT_QUALIFIED"
    source_provenance: SourceProvenance
    raw_observation: RawObservation
    parsed_observation: ParsedObservation
    normalized_measurement: NormalizedMeasurement
    assay_context: AssayContext
    scientific_annotation: ScientificAnnotation
    identity_references: IdentityReferences
    comparability: ComparabilityAssessment
    annotation_provenance: list[AnnotationProvenance]
    candidate_projection: CandidateProjection = Field(default_factory=CandidateProjection)
    abstentions: list[Abstention] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    computational_inference: None = None

    @model_validator(mode="after")
    def _record(self) -> "EvidenceRecord":
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError("unsupported contract_version")
        if self.computational_inference is not None:
            raise ValueError("Layer 4 computational inference must never populate an experimental record")
        if self.training_qualification != "NOT_QUALIFIED":
            raise ValueError("Evidence Contract v1 does not qualify data for training")
        if not self.annotation_provenance:
            raise ValueError("experimental record requires annotation_provenance")
        raw = self.raw_observation.payload
        parsed = self.parsed_observation
        # Layer 0 -> Layer 1 consistency for selected raw fields.
        expected_text = {
            "raw_standard_type": raw.get("standard_type"),
            "raw_type": raw.get("type"),
            "raw_standard_value": raw.get("standard_value"),
            "raw_standard_units": raw.get("standard_units"),
            "raw_standard_relation": raw.get("standard_relation"),
            "raw_relation": raw.get("relation"),
            "raw_value": raw.get("value"),
            "raw_units": raw.get("units"),
            "raw_standard_upper_value": raw.get("standard_upper_value"),
            "raw_upper_value": raw.get("upper_value"),
            "raw_standard_text_value": raw.get("standard_text_value"),
            "raw_text_value": raw.get("text_value"),
            "raw_activity_comment": raw.get("activity_comment"),
            "raw_data_validity_comment": raw.get("data_validity_comment"),
            "raw_assay_type": raw.get("assay_type"),
            "raw_assay_description": raw.get("assay_description"),
            "raw_assay_chembl_id": raw.get("assay_chembl_id"),
            "raw_action_type": action_type_text(raw.get("action_type")),
            "raw_target_chembl_id": raw.get("target_chembl_id"),
            "raw_target_organism": raw.get("target_organism"),
            "raw_target_pref_name": raw.get("target_pref_name"),
            "raw_assay_variant_mutation": raw.get("assay_variant_mutation"),
            "raw_assay_variant_accession": raw.get("assay_variant_accession"),
            "raw_bao_label": raw.get("bao_label"),
            "raw_bao_endpoint": raw.get("bao_endpoint"),
            "raw_molecule_chembl_id": raw.get("molecule_chembl_id"),
            "raw_parent_molecule_chembl_id": raw.get("parent_molecule_chembl_id"),
            "raw_canonical_smiles": raw.get("canonical_smiles"),
            "raw_document_chembl_id": raw.get("document_chembl_id"),
            "raw_record_id": raw.get("record_id"),
            "raw_src_id": raw.get("src_id"),
        }
        for name, raw_value in expected_text.items():
            if getattr(parsed, name) != _raw_text(raw_value):
                raise ValueError(f"parsed_observation.{name} does not match the raw payload")
        if parsed.activity_id != str(raw.get("activity_id")):
            raise ValueError("parsed_observation.activity_id does not match the raw payload")
        if parsed.raw_potential_duplicate_status == "ok":
            if raw.get("potential_duplicate") is None:
                raise ValueError("potential_duplicate status ok but raw value is absent")
            try:
                if int(raw.get("potential_duplicate")) != parsed.raw_potential_duplicate:
                    raise ValueError("parsed_observation.raw_potential_duplicate does not match the raw payload")
            except (TypeError, ValueError):
                raise ValueError("parsed_observation.raw_potential_duplicate does not match the raw payload")
        else:
            if parsed.raw_potential_duplicate is not None:
                raise ValueError("non-ok potential_duplicate status must not carry a value")
            if parsed.raw_potential_duplicate_status == "absent" and raw.get("potential_duplicate") not in (None, ""):
                raise ValueError("potential_duplicate status absent but raw value is present")
            if parsed.raw_potential_duplicate_status == "not_parseable" and raw.get("potential_duplicate") in (None, ""):
                raise ValueError("potential_duplicate status not_parseable but raw value is absent")
        if parsed.raw_pchembl_value_status == "ok":
            if parsed.raw_pchembl_value is None or raw.get("pchembl_value") is None:
                raise ValueError("pchembl_value status ok requires a parsed and raw value")
            try:
                if float(raw.get("pchembl_value")) != float(parsed.raw_pchembl_value):
                    raise ValueError("parsed_observation.raw_pchembl_value does not match the raw payload")
            except (TypeError, ValueError):
                raise ValueError("parsed_observation.raw_pchembl_value does not match the raw payload")
        else:
            if parsed.raw_pchembl_value is not None:
                raise ValueError("non-ok pchembl_value status must not carry a value")
            if parsed.raw_pchembl_value_status == "absent" and raw.get("pchembl_value") not in (None, ""):
                raise ValueError("pchembl_value status absent but raw value is present")
            if parsed.raw_pchembl_value_status == "not_parseable" and raw.get("pchembl_value") in (None, ""):
                raise ValueError("pchembl_value status not_parseable but raw value is absent")
        # Record / measurement identity determinism.
        expected_record_id = compute_record_id(
            contract_version=CONTRACT_VERSION,
            source_system=self.source_provenance.source_system,
            activity_id=parsed.activity_id,
            payload_sha256=self.raw_observation.payload_sha256,
        )
        if self.record_id != expected_record_id:
            raise ValueError("record_id does not match deterministic contract identity")
        if self.source_provenance.raw_payload_sha256 != self.raw_observation.payload_sha256:
            raise ValueError("source_provenance.raw_payload_sha256 must equal raw_observation.payload_sha256")
        expected_measurement_id = compute_measurement_id(self.record_id, self.normalized_measurement)
        if self.identity_references.measurement.measurement_id != expected_measurement_id:
            raise ValueError("measurement_id does not match deterministic measurement identity")
        if self.identity_references.measurement.source_record_id != parsed.activity_id:
            raise ValueError("measurement identity source_record_id does not match activity_id")
        # Evidence / target / assay identity references.
        ev = self.identity_references.evidence
        if (ev.source_system != self.source_provenance.source_system
                or ev.source_record_id != parsed.activity_id
                or ev.source_record_id_secondary != parsed.raw_record_id
                or ev.document_chembl_id != parsed.raw_document_chembl_id
                or ev.assay_chembl_id != parsed.raw_assay_chembl_id
                or ev.source_payload_sha256 != self.raw_observation.payload_sha256):
            raise ValueError("evidence identity reference does not match parsed observation")
        target = self.identity_references.target
        if (target.source_target_id != parsed.raw_target_chembl_id
                or target.target_name != parsed.raw_target_pref_name
                or target.target_organism_declared != parsed.raw_target_organism):
            raise ValueError("target identity reference does not match parsed observation")
        assay_ref = self.identity_references.assay
        if (assay_ref.assay_chembl_id != parsed.raw_assay_chembl_id
                or assay_ref.document_chembl_id != parsed.raw_document_chembl_id
                or assay_ref.assay_type_raw != parsed.raw_assay_type
                or assay_ref.assay_modality != self.assay_context.assay_modality
                or assay_ref.bao_label != parsed.raw_bao_label
                or assay_ref.bao_endpoint != parsed.raw_bao_endpoint
                or assay_ref.technique != self.assay_context.technique):
            raise ValueError("assay identity reference does not match parsed observation/assay context")
        # Layer 1 -> Layer 2 consistency.
        norm = self.normalized_measurement
        if parsed.parse_quarantined:
            if norm.normalization_status != NormalizationStatus.QUARANTINED:
                raise ValueError("quarantined parse requires a QUARANTINED normalized measurement")
            if norm.quarantine_reason != parsed.parse_reason:
                raise ValueError("quarantine_reason must equal the parser's explicit reason")
        elif norm.normalization_status == NormalizationStatus.QUARANTINED:
            if norm.quarantine_reason not in _CONTRACT_QUARANTINE_REASONS:
                raise ValueError(
                    "a contract-level quarantine must use a declared contract quarantine reason"
                )
        elif norm.normalization_status != NormalizationStatus.NORMALIZED:
            raise ValueError("successful parse requires a NORMALIZED measurement")
        if norm.normalization_status == NormalizationStatus.NORMALIZED:
            if parsed.endpoint_parsed is not None and norm.endpoint != parsed.endpoint_parsed:
                raise ValueError("normalized endpoint must equal the parsed endpoint")
            if parsed.endpoint_parsed is None and norm.endpoint not in (None, MeasurementEndpoint.UNKNOWN, MeasurementEndpoint.OTHER):
                raise ValueError("unparsed endpoint cannot acquire a normalized endpoint")
        else:
            if norm.endpoint is not None:
                raise ValueError("a quarantined measurement must not carry a normalized endpoint")
        parsed_qualifier = parsed.relation_parse.qualifier.value if parsed.relation_parse.qualifier else None
        if parsed_qualifier is not None and norm.qualifier is not None and norm.qualifier.value != parsed_qualifier:
            raise ValueError("normalized qualifier must equal the parsed relation qualifier")
        if norm.normalization_status == NormalizationStatus.NORMALIZED:
            if norm.qualifier is None or norm.qualifier.value != parsed_qualifier:
                raise ValueError("normalized measurement requires the parsed relation qualifier")
        elif norm.qualifier is not None and parsed_qualifier is None:
            raise ValueError("quarantined measurement cannot invent a qualifier")
        # Layer 2 -> Layer 3 assay/annotation consistency.
        ctx = self.assay_context
        ann = self.scientific_annotation
        if ctx.assay_modality != ann.assay_modality:
            raise ValueError("assay_context.assay_modality must equal scientific_annotation.assay_modality")
        if (ctx.assay_chembl_id != parsed.raw_assay_chembl_id
                or ctx.source_target_id != parsed.raw_target_chembl_id
                or ctx.target_name != parsed.raw_target_pref_name
                or ctx.target_organism_declared != parsed.raw_target_organism
                or ctx.target_variant != parsed.raw_assay_variant_mutation
                or ctx.target_variant_accession != parsed.raw_assay_variant_accession
                or ctx.bao_label != parsed.raw_bao_label
                or ctx.bao_endpoint != parsed.raw_bao_endpoint):
            raise ValueError("assay_context does not match parsed observation")
        if ann.annotation_status != ("NOT_ASSESSED_QUARANTINED" if parsed.parse_quarantined else "ASSESSED"):
            raise ValueError("annotation_status does not match measurement presence")
        if parsed.parse_quarantined and ann.mechanism != MechanismValue.UNKNOWN:
            raise ValueError("a quarantined measurement cannot acquire a mechanism claim")
        if norm.endpoint == MeasurementEndpoint.PA2 and parsed.parse_quarantined:
            raise ValueError("a quarantined measurement cannot carry a pA2 endpoint")
        # Chemical identity and G-08 flag.
        chem = self.identity_references.chemical
        if parsed.raw_canonical_smiles and "." in parsed.raw_canonical_smiles:
            if "B18_MIXTURE_POLICY_G08_PROVISIONAL" not in chem.provisional_policy_flags:
                raise ValueError("multi-fragment source structure requires B18_MIXTURE_POLICY_G08_PROVISIONAL")
            if not chem.requires_human_review:
                raise ValueError("multi-fragment source structure requires human review (G-08 unresolved)")
        if chem.provisional_policy_flags:
            missing_flags = set(chem.provisional_policy_flags) - set(self.review_flags)
            if missing_flags:
                raise ValueError("provisional identity policy flags must propagate to record review_flags")
        # Candidate projection conflicts must be preserved, not silently overwritten.
        cand = self.candidate_projection
        conflict_dims = {c.dimension for c in self.conflicts}
        if cand.provided:
            if cand.activity_id != parsed.activity_id:
                raise ValueError("candidate projection activity_id does not match the raw record")
            if cand.measurement_present is not None:
                norm_present = norm.normalization_status == NormalizationStatus.NORMALIZED
                if cand.measurement_present != norm_present and "MEASUREMENT_PRESENCE" not in conflict_dims:
                    raise ValueError("candidate/contract measurement presence difference must be preserved as a conflict")
            if (cand.endpoint is not None and norm.endpoint is not None
                    and cand.endpoint != norm.endpoint.value
                    and "ENDPOINT_VOCABULARY" not in conflict_dims):
                raise ValueError("candidate/contract endpoint difference must be preserved as a conflict")
            if (norm.endpoint == MeasurementEndpoint.PA2
                    and "PA2_REPRESENTATION" not in conflict_dims):
                raise ValueError("pA2 candidate representation difference must be preserved as a conflict")
            if (parsed.raw_standard_text_value or parsed.raw_text_value) and not (cand.standard_text_value or cand.text_value):
                if "TEXT_FIELD_PROJECTION_LOSS" not in conflict_dims:
                    raise ValueError("candidate text-field loss must be preserved as a conflict")
            if parsed.raw_activity_comment and cand.activity_comment is None:
                if "ACTIVITY_COMMENT_PROJECTION_LOSS" not in conflict_dims:
                    raise ValueError("candidate activity_comment loss must be preserved as a conflict")
            if (cand.value is not None and norm.normalized_value is not None
                    and norm.endpoint != MeasurementEndpoint.PA2
                    and cand.value != norm.normalized_value
                    and "MEASUREMENT_VALUE" not in conflict_dims):
                raise ValueError("candidate/contract measurement value difference must be preserved as a conflict")
        # Structured abstention requirements.
        codes = {a.code for a in self.abstentions}
        if parsed.parse_quarantined:
            if parsed.parse_reason == "no_value" and (parsed.raw_standard_text_value or parsed.raw_text_value):
                required = AbstentionCode.TEXT_ONLY_OBSERVATION
            else:
                required = ABSTENTION_CODE_BY_DROP_REASON.get(parsed.parse_reason, AbstentionCode.PARSE_FAILURE)
            if required not in codes:
                raise ValueError(f"quarantined measurement requires abstention {required.value}")
        chem_state = chem.resolution_state
        if chem_state in _RELATED_STATES:
            if AbstentionCode.IDENTITY_NOT_EXACT not in codes:
                raise ValueError("related identity requires IDENTITY_NOT_EXACT abstention")
        elif chem_state == "AMBIGUOUS_IDENTITY":
            if AbstentionCode.AMBIGUOUS_IDENTITY not in codes:
                raise ValueError("ambiguous identity requires AMBIGUOUS_IDENTITY abstention")
        elif chem_state in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
            if AbstentionCode.CONFLICTING_EVIDENCE not in codes:
                raise ValueError("source conflict requires CONFLICTING_EVIDENCE abstention")
        elif chem_state in ("SOURCE_STRUCTURE_UNAVAILABLE", "NOT_FOUND"):
            if AbstentionCode.MISSING_CRITICAL_CONTEXT not in codes:
                raise ValueError("unavailable/unknown source molecule requires MISSING_CRITICAL_CONTEXT abstention")
        elif chem_state == "PARSE_FAILED":
            if AbstentionCode.PARSE_FAILURE not in codes:
                raise ValueError("PARSE_FAILED identity requires PARSE_FAILURE abstention")
        if ctx.metadata_status != "COMPLETE" and AbstentionCode.INSUFFICIENT_ASSAY_METADATA not in codes:
            raise ValueError("incomplete assay context requires INSUFFICIENT_ASSAY_METADATA abstention")
        if norm.endpoint == MeasurementEndpoint.PA2 and norm.qualifier != QualifierValue.EXACT:
            if AbstentionCode.PROVISIONAL_POLICY_REQUIRES_REVIEW not in codes:
                raise ValueError("non-exact pA2 requires PROVISIONAL_POLICY_REQUIRES_REVIEW abstention")
            if "PA2_RELATION_DIRECTION_REVIEW" not in self.review_flags:
                raise ValueError("non-exact pA2 requires PA2_RELATION_DIRECTION_REVIEW review flag")
        if "PA2_RELATION_DIRECTION_REVIEW" in self.review_flags and norm.endpoint != MeasurementEndpoint.PA2:
            raise ValueError("PA2_RELATION_DIRECTION_REVIEW is only valid for pA2 measurements")
        # Validation status is derived, never asserted independently.
        has_abstention = bool(self.abstentions)
        has_conflict = bool(self.conflicts)
        expected_status = (
            "VALID_WITH_ABSTENTION_AND_CONFLICTS" if has_abstention and has_conflict
            else "VALID_WITH_ABSTENTION" if has_abstention
            else "VALID_WITH_UNRESOLVED_CONFLICTS" if has_conflict
            else "VALID"
        )
        if self.validation_status != expected_status:
            raise ValueError(f"validation_status must be {expected_status} for this record")
        return self


class ComputationalInferenceRecord(_Base):
    """Layer 4 — a separate type. It never carries experimental fields."""

    contract_version: str = CONTRACT_VERSION
    record_id: str
    record_kind: Literal["computational_prediction", "mechanistic_hypothesis"]
    training_qualification: Literal["NOT_QUALIFIED"] = "NOT_QUALIFIED"
    model_id: str
    model_version: str
    input_record_ids: list[str]
    score_kind: str
    score: Decimal | None = None
    calibration_status: str
    provenance: dict[str, Any]
    abstentions: list[Abstention] = Field(default_factory=list)

    @model_validator(mode="after")
    def _layer4(self) -> "ComputationalInferenceRecord":
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError("unsupported contract_version")
        if not self.record_id or not self.model_id or not self.model_version:
            raise ValueError("computational inference requires record, model and version identity")
        if not self.input_record_ids:
            raise ValueError("computational inference requires input_record_ids")
        if self.score is not None and not _finite_decimal(self.score):
            raise ValueError("computational score must be finite or null")
        if self.training_qualification != "NOT_QUALIFIED":
            raise ValueError("Evidence Contract v1 does not qualify predictions for training")
        return self


__all__ = [
    "CONTRACT_VERSION",
    "MEASUREMENT_NORMALIZATION_VERSION",
    "COMPARABILITY_RULE_VERSION",
    "ABSTENTION_TAXONOMY_VERSION",
    "ANNOTATION_RULE_VERSION",
    "IDENTITY_POLICY_VERSION",
    "ABSTENTION_CODE_BY_DROP_REASON",
    "QualifierValue",
    "MeasurementEndpoint",
    "MeasurementSemanticClass",
    "MeasurementScale",
    "NormalizationStatus",
    "AssayModality",
    "MechanismValue",
    "FunctionalEffectValue",
    "MechanismScope",
    "TargetFamily",
    "IdentityStatus",
    "ComparabilityState",
    "AbstentionCode",
    "SourceProvenance",
    "RawObservation",
    "NumericParse",
    "RelationParse",
    "LogParse",
    "ParsedObservation",
    "NormalizationStep",
    "Interval",
    "PA2Observation",
    "NormalizedMeasurement",
    "AssaySystemContext",
    "AssayContext",
    "AnnotationProvenance",
    "ScientificAnnotation",
    "IdentityCandidate",
    "ChemicalIdentityReference",
    "EvidenceIdentity",
    "TargetIdentityReference",
    "AssayIdentityReference",
    "MeasurementIdentityReference",
    "IdentityReferences",
    "ComparabilityDimension",
    "ComparabilityAssessment",
    "CandidateProjection",
    "ConflictValue",
    "EvidenceConflict",
    "Abstention",
    "EvidenceRecord",
    "ComputationalInferenceRecord",
    "canonical_json",
    "canonical_sha256",
    "compute_record_id",
    "compute_measurement_id",
]

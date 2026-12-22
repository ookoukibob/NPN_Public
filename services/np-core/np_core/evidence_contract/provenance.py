"""Abstention taxonomy, conflict preservation and provenance helpers for Evidence Contract v1."""
from __future__ import annotations

from typing import Any

from .contract import (
    ABSTENTION_CODE_BY_DROP_REASON,
    ABSTENTION_TAXONOMY_VERSION,
    Abstention,
    AbstentionCode,
    CandidateProjection,
    ChemicalIdentityReference,
    ConflictValue,
    EvidenceConflict,
    EvidenceRecord,
    NormalizedMeasurement,
    NormalizationStatus,
    ParsedObservation,
    _RELATED_STATES,
    canonical_sha256,
)


def make_abstention(
    code: AbstentionCode,
    *,
    category: str,
    layer: str,
    message: str,
    field_paths: list[str] | None = None,
    blocks: list[str] | None = None,
    blocking: bool = True,
    related_reason: str | None = None,
) -> Abstention:
    return Abstention(
        code=code,
        category=category,  # type: ignore[arg-type]
        layer=layer,
        message=message,
        field_paths=field_paths or [],
        blocks=blocks or [],
        blocking=blocking,
        related_reason=related_reason,
    )


def measurement_abstentions(
    parsed: ParsedObservation, normalized: NormalizedMeasurement
) -> list[Abstention]:
    out: list[Abstention] = []
    if normalized.normalization_status == NormalizationStatus.QUARANTINED:
        reason = normalized.quarantine_reason or parsed.parse_reason
        if parsed.parse_quarantined and reason == "no_value" and (
            parsed.raw_standard_text_value or parsed.raw_text_value
        ):
            code = AbstentionCode.TEXT_ONLY_OBSERVATION
            message = (
                "Source record carries a text verdict and no numeric value; it is preserved "
                "verbatim but cannot be normalized as a numeric measurement."
            )
        elif parsed.parse_quarantined:
            code = ABSTENTION_CODE_BY_DROP_REASON.get(
                reason, AbstentionCode.PARSE_FAILURE
            )
            message = (
                f"Existing parser refused the measurement with reason {reason!r}; raw facts and "
                "parser fields are preserved."
            )
        else:
            code = {
                "INVALID_MEASUREMENT_VALUE": AbstentionCode.INVALID_MEASUREMENT_VALUE,
                "INVALID_TRANSFORMATION_ASSUMPTIONS": AbstentionCode.INVALID_TRANSFORMATION_ASSUMPTIONS,
                "UNKNOWN_UNIT": AbstentionCode.UNKNOWN_UNIT,
            }.get(reason or "", AbstentionCode.UNSUPPORTED_MEASUREMENT_SEMANTICS)
            message = (
                f"Contract refused to represent the parsed measurement with reason {reason!r}; "
                "no normalized quantity is asserted."
            )
        out.append(
            make_abstention(
                code,
                category="MEASUREMENT",
                layer="layer_2_normalized_measurement",
                message=message,
                field_paths=["normalized_measurement"],
                blocks=["NORMALIZED_MEASUREMENT_USE", "QUANTITATIVE_AGGREGATION"],
                related_reason=reason,
            )
        )
    if normalized.endpoint is not None and normalized.endpoint.value == "pa2":
        if normalized.qualifier is not None and normalized.qualifier.value != "=":
            out.append(
                make_abstention(
                    AbstentionCode.PROVISIONAL_POLICY_REQUIRES_REVIEW,
                    category="MEASUREMENT",
                    layer="layer_2_normalized_measurement",
                    message=(
                        "pA2 carries a non-exact source relation; the direction of a relation on "
                        "the negative-log10 Schild scale is not adjudicated in v1."
                    ),
                    field_paths=["normalized_measurement.qualifier", "normalized_measurement.pa2"],
                    blocks=["PA2_RELATION_DIRECTION_ASSERTION", "POTENCY_AGGREGATION"],
                    related_reason="PA2_RELATION_DIRECTION_UNRESOLVED",
                )
            )
    return out


def assay_abstentions(assay_context: Any) -> list[Abstention]:
    if assay_context.metadata_status == "COMPLETE":
        return []
    missing = assay_context.assay_system.missing_fields
    if assay_context.metadata_status == "RAW_TEXT_ONLY":
        message = (
            "Assay context exists only as a free-text description; structured assay-system "
            "species, biological system, construct, readout, substrate/ligand and conditions "
            "are missing. Free text is not parsed into structured fields in v1."
        )
    elif assay_context.metadata_status == "PARTIAL":
        message = (
            "Assay context is only partially structured; missing critical dimensions: "
            + ", ".join(missing)
        )
    else:
        message = "No assay context is available; comparability cannot be assessed."
    return [
        make_abstention(
            AbstentionCode.INSUFFICIENT_ASSAY_METADATA,
            category="ASSAY_CONTEXT",
            layer="layer_3_scientific_annotation",
            message=message,
            field_paths=[f"assay_context.assay_system.{name}" for name in missing],
            blocks=["COMPARABILITY_CLAIM", "CROSS_ASSAY_AGGREGATION"],
            related_reason=assay_context.metadata_status,
        )
    ]


def identity_abstentions(chem: ChemicalIdentityReference) -> list[Abstention]:
    out: list[Abstention] = []
    state = chem.resolution_state
    if state in _RELATED_STATES:
        out.append(
            make_abstention(
                AbstentionCode.IDENTITY_NOT_EXACT,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message=(
                    f"Identity resolution state {state} is related, not exact; related candidates "
                    "are preserved separately and are not merged into the exact evidence set."
                ),
                field_paths=["identity_references.chemical"],
                blocks=["EXACT_IDENTITY_ASSERTION", "CROSS_MOLECULE_AGGREGATION"],
                related_reason=state,
            )
        )
    elif state == "AMBIGUOUS_IDENTITY":
        out.append(
            make_abstention(
                AbstentionCode.AMBIGUOUS_IDENTITY,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message="Multiple related candidates remain; no exact identity is asserted.",
                field_paths=["identity_references.chemical"],
                blocks=["EXACT_IDENTITY_ASSERTION", "CROSS_MOLECULE_AGGREGATION"],
                related_reason=state,
            )
        )
    elif state in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
        out.append(
            make_abstention(
                AbstentionCode.CONFLICTING_EVIDENCE,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message=(
                    f"Source molecule has conflicting variants ({state}); all variants are "
                    "preserved and no representative is selected."
                ),
                field_paths=["identity_references.chemical.source_structure_variants",
                             "identity_references.chemical.source_parent_variants"],
                blocks=["EXACT_IDENTITY_ASSERTION", "RAW_EVIDENCE_SET_ASSERTION"],
                related_reason=state,
            )
        )
    elif state in ("SOURCE_STRUCTURE_UNAVAILABLE", "NOT_FOUND"):
        out.append(
            make_abstention(
                AbstentionCode.MISSING_CRITICAL_CONTEXT,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message=(
                    f"Identity resolution state {state}: structure-based identity matching is "
                    "not available."
                ),
                field_paths=["identity_references.chemical"],
                blocks=["EXACT_IDENTITY_ASSERTION", "STRUCTURE_BASED_IDENTITY_LOOKUP"],
                related_reason=state,
            )
        )
    elif state == "PARSE_FAILED":
        out.append(
            make_abstention(
                AbstentionCode.PARSE_FAILURE,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message="Source structure failed parsing/standardization; no lookup is asserted.",
                field_paths=["identity_references.chemical"],
                blocks=["EXACT_IDENTITY_ASSERTION", "STRUCTURE_BASED_IDENTITY_LOOKUP"],
                related_reason=state,
            )
        )
    for flag in chem.provisional_policy_flags:
        out.append(
            make_abstention(
                AbstentionCode.PROVISIONAL_POLICY_REQUIRES_REVIEW,
                category="IDENTITY",
                layer="layer_3_scientific_annotation",
                message=(
                    f"Identity policy flag {flag} is provisional and unresolved; no equivalence "
                    "or parent/mixture adjudication is asserted."
                ),
                field_paths=["identity_references.chemical.provisional_policy_flags"],
                blocks=["IDENTITY_EQUIVALENCE_ASSERTION", "PARENT_OR_MIXTURE_AGGREGATION"],
                related_reason=flag,
            )
        )
    return out


def make_conflict(
    *,
    conflict_id: str,
    dimension: str,
    layer: str,
    values: list[tuple[str, str, Any, str | None]],
    note: str,
) -> EvidenceConflict:
    return EvidenceConflict(
        conflict_id=conflict_id,
        dimension=dimension,
        layer=layer,
        values=[
            ConflictValue(source=source, field=field, value=value, note=value_note)
            for source, field, value, value_note in values
        ],
        note=note,
    )


def candidate_conflicts(
    *,
    parsed: ParsedObservation,
    normalized: NormalizedMeasurement,
    candidate: CandidateProjection,
) -> list[EvidenceConflict]:
    """Preserve every known candidate projection difference as a conflict, never overwrite."""
    if not candidate.provided:
        return []
    out: list[EvidenceConflict] = []
    aid = parsed.activity_id

    # G-04 endpoint vocabulary: candidate projection vs contract parsed endpoint.
    if parsed.endpoint_parsed is not None and candidate.endpoint is not None:
        if candidate.endpoint != parsed.endpoint_parsed.value:
            out.append(
                make_conflict(
                    conflict_id=f"cf:g04:{aid}",
                    dimension="ENDPOINT_VOCABULARY",
                    layer="layer_1_to_candidate_projection",
                    values=[
                        ("frozen_cache_raw", "standard_type", parsed.raw_standard_type, None),
                        ("contract_parsed", "endpoint_parsed", parsed.endpoint_parsed.value, None),
                        ("candidate_20261219", "endpoint", candidate.endpoint, None),
                    ],
                    note=(
                        "G-04: the candidate endpoint vocabulary differs from the contract's "
                        "canonical parsed endpoint. Raw standard_type is preserved; no candidate "
                        "row is rewritten."
                    ),
                )
            )
    # G-06 pA2 representation: candidate stores a linearized nM value/endpoint for a pA2.
    if parsed.endpoint_parsed is not None and parsed.endpoint_parsed.value == "pa2":
        if candidate.endpoint != "pa2" or candidate.value is not None:
            out.append(
                make_conflict(
                    conflict_id=f"cf:g06:{aid}",
                    dimension="PA2_REPRESENTATION",
                    layer="layer_2_to_candidate_projection",
                    values=[
                        ("frozen_cache_raw", "type/value/standard_value",
                         {"type": parsed.raw_type, "value": parsed.raw_value,
                          "standard_value": parsed.raw_standard_value,
                          "standard_units": parsed.raw_standard_units}, None),
                        ("contract_normalized", "normalized_value/derived_concentration_nm",
                         {"normalized_value": str(normalized.normalized_value)
                          if normalized.normalized_value is not None else None,
                          "normalized_unit": normalized.normalized_unit,
                          "derived_concentration_nm": str(normalized.derived_concentration_nm)
                          if normalized.derived_concentration_nm is not None else None,
                          "normalization_status": normalized.normalization_status.value}, None),
                        ("candidate_20261219", "endpoint/value/unit",
                         {"endpoint": candidate.endpoint, "value": str(candidate.value)
                          if candidate.value is not None else None, "unit": candidate.unit}, None),
                    ],
                    note=(
                        "G-06: pA2 is a dimensionless Schild functional potency, not a binding "
                        "Ki/Kd. The candidate's linearized nM value/endpoint is preserved as a "
                        "separate projection, never treated as the contract's native pA2 value."
                    ),
                )
            )
    # Candidate measurement presence vs contract normalization status.
    if candidate.measurement_present is not None:
        contract_present = normalized.normalization_status == NormalizationStatus.NORMALIZED
        if candidate.measurement_present != contract_present:
            out.append(
                make_conflict(
                    conflict_id=f"cf:presence:{aid}",
                    dimension="MEASUREMENT_PRESENCE",
                    layer="layer_2_to_candidate_projection",
                    values=[
                        ("contract", "normalization_status", normalized.normalization_status.value, None),
                        ("candidate_20261219", "measurement_present", candidate.measurement_present, None),
                    ],
                    note="Candidate measurement_present differs from contract normalization status.",
                )
            )
    # Candidate numeric value vs contract normalized value (non-pA2).
    if (
        normalized.normalization_status == NormalizationStatus.NORMALIZED
        and normalized.endpoint is not None
        and normalized.endpoint.value != "pa2"
        and candidate.value is not None
        and normalized.normalized_value is not None
    ):
        # Candidate stores a float; compare at float precision (documented representation limit).
        cand_dec = candidate.value
        if cand_dec != normalized.normalized_value:
            # Relative tolerance for float storage of a Decimal parser value.
            denom = abs(normalized.normalized_value) if normalized.normalized_value != 0 else None
            if denom is None or abs(cand_dec - normalized.normalized_value) / denom > 1e-9:
                out.append(
                    make_conflict(
                        conflict_id=f"cf:value:{aid}",
                        dimension="MEASUREMENT_VALUE",
                        layer="layer_2_to_candidate_projection",
                        values=[
                            ("contract", "normalized_value", str(normalized.normalized_value), None),
                            ("candidate_20261219", "value", str(candidate.value), None),
                        ],
                        note=(
                            "Candidate numeric value differs from the contract normalized value "
                            "beyond float-storage tolerance."
                        ),
                    )
                )
    # G-05 text-only fields lost in candidate projection.
    raw_text = parsed.raw_standard_text_value or parsed.raw_text_value
    cand_text = candidate.standard_text_value or candidate.text_value
    if raw_text and not cand_text:
        out.append(
            make_conflict(
                conflict_id=f"cf:g05text:{aid}",
                dimension="TEXT_FIELD_PROJECTION_LOSS",
                layer="layer_1_to_candidate_projection",
                values=[
                    ("frozen_cache_raw", "standard_text_value/text_value",
                     {"standard_text_value": parsed.raw_standard_text_value,
                      "text_value": parsed.raw_text_value}, None),
                    ("candidate_20261219", "standard_text_value/text_value",
                     {"standard_text_value": candidate.standard_text_value,
                      "text_value": candidate.text_value}, None),
                ],
                note=(
                    "G-05: raw textual source verdict is absent from the candidate projection. "
                    "The contract preserves the raw text and does not treat the candidate null "
                    "as 'no textual observation'."
                ),
            )
        )
    # G-05 activity_comment loss (e.g. literal NA normalised to null by candidate).
    if parsed.raw_activity_comment and candidate.activity_comment is None:
        out.append(
            make_conflict(
                conflict_id=f"cf:g05comment:{aid}",
                dimension="ACTIVITY_COMMENT_PROJECTION_LOSS",
                layer="layer_1_to_candidate_projection",
                values=[
                    ("frozen_cache_raw", "activity_comment", parsed.raw_activity_comment, None),
                    ("candidate_20261219", "activity_comment", candidate.activity_comment, None),
                ],
                note=(
                    "G-05: raw activity_comment is absent from the candidate projection. The raw "
                    "comment is preserved; the candidate null is not read as absence of a comment."
                ),
            )
        )
    # G-05 data_validity_comment loss if any.
    if parsed.raw_data_validity_comment and candidate.data_validity_comment is None:
        out.append(
            make_conflict(
                conflict_id=f"cf:g05validity:{aid}",
                dimension="DATA_VALIDITY_COMMENT_PROJECTION_LOSS",
                layer="layer_1_to_candidate_projection",
                values=[
                    ("frozen_cache_raw", "data_validity_comment", parsed.raw_data_validity_comment, None),
                    ("candidate_20261219", "data_validity_comment", candidate.data_validity_comment, None),
                ],
                note=(
                    "Raw data_validity_comment is absent from the candidate projection; the raw "
                    "comment is preserved."
                ),
            )
        )
    return out


__all__ = [
    "make_abstention",
    "measurement_abstentions",
    "assay_abstentions",
    "identity_abstentions",
    "make_conflict",
    "candidate_conflicts",
]

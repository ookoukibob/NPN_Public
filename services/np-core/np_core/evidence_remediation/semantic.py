"""Workstream A — G-04 / G-05 / G-06 endpoint, text and pA2 semantic remediation.

Read-only classification over frozen records. This module never rewrites the frozen candidate,
never converts pA2 to a binding constant and never treats a textual verdict as a numeric
measurement. Rules are deterministic and versioned.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .models import (
    ENDPOINT_CLASSIFICATION_VERSION,
    EndpointClassification,
    EndpointRecord,
    ExtractionStatus,
    EpistemicStatus,
    PA2ReviewDisposition,
    PA2ReviewRecord,
    TEXT_SEMANTICS_VERSION,
    TextRecord,
    ValidationStatus,
)
from .models import PA2_REVIEW_VERSION

_PA2_DESC_RE = re.compile(r"schild|gaddum|pa2", re.IGNORECASE)
_ANTAGONIST_RE = re.compile(r"antagonist", re.IGNORECASE)
_AGONIST_RE = re.compile(r"\bagonist", re.IGNORECASE)

#: Canonical endpoint vocabulary for remediation preview. These are the lowercase parser
#: endpoints; the mapping is a *classification*, never a claim that the source endpoint is
#: scientifically confirmed.
_CANONICAL_ENDPOINT = {
    "Ki": "ki",
    "Kd": "kd",
    "IC50": "ic50",
    "EC50": "ec50",
    "AC50": "ac50",
    "ki": "ki",
    "kd": "kd",
    "ic50": "ic50",
    "ec50": "ec50",
    "ac50": "ac50",
    "ki_apparent": "ki_apparent",
    "kd_apparent": "kd_apparent",
    "pa2": "pa2",
}

#: Known log/apparent type markers; used only to classify the relationship between type and
#: standard_type, never to override the parser's endpoint.
_TYPE_OVERRIDES = {
    "pA2": "pa2",
    "Kd apparent": "kd_apparent",
    "Kd(app)": "kd_apparent",
    "Ki(app)": "ki_apparent",
    "pKi(app)": "ki_apparent",
    "pKd(app)": "kd_apparent",
    "KD": "kd",
}


class EndpointRemediationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = ENDPOINT_CLASSIFICATION_VERSION
    total: int
    by_classification: dict[str, int]
    by_parser_endpoint: dict[str, int]
    by_parser_reason: dict[str, int]
    candidate_conflict_count: int
    canonical_preview_counts: dict[str, int]
    notes: list[str] = Field(default_factory=list)


def classify_endpoint(
    activity: dict[str, Any],
    *,
    parser_endpoint: str | None,
    parser_status: str,
    parser_reason: str,
    parser_quarantined: bool,
    candidate_endpoint: str | None = None,
    candidate_measurement_present: bool | None = None,
) -> EndpointRecord:
    """Classify one record's endpoint semantics from raw fields and parser output.

    Distinguishes:
      * CANONICAL_EXPLICIT: raw standard_type already equals the parser's canonical endpoint
        and no type override is involved.
      * CASE_NORMALIZABLE: raw standard_type case differs (G-04 vocabulary defect) but maps
        deterministically to the parser endpoint.
      * TYPE_OVERRIDE: parser endpoint differs from standard_type because of an explicit type
        override (pA2, apparent). The raw type is preserved and the override is not hidden.
      * MULTI_INTERPRETATION: raw standard_type and raw type suggest different endpoints and
        the parser made no explicit override; kept as an ambiguity.
      * MISSING_OR_UNSUPPORTED: parser has no endpoint or reports an unsupported type.
      * RAW_TEXT_ONLY: numeric endpoint absent with textual outcome (G-05 crossover).
    """
    raw_st = activity.get("standard_type")
    raw_type = activity.get("type")
    raw_st_text = None if raw_st is None else str(raw_st)
    raw_type_text = None if raw_type is None else str(raw_type)
    aid = str(activity.get("activity_id"))
    candidate_conflict = False
    if candidate_endpoint is not None and parser_endpoint is not None:
        candidate_conflict = candidate_endpoint != parser_endpoint
    if candidate_measurement_present is False and str(raw_st_text or "") != str(parser_endpoint or ""):
        # The candidate stores the raw standard_type on dropped rows; this is the G-04
        # representation difference.
        if candidate_endpoint is not None and candidate_endpoint != parser_endpoint:
            candidate_conflict = True

    canonical = _CANONICAL_ENDPOINT.get(str(parser_endpoint)) if parser_endpoint else None
    if parser_endpoint is None:
        if raw_st_text:
            classification = EndpointClassification.MISSING_OR_UNSUPPORTED
            rationale = "raw standard_type present but parser produced no endpoint; raw field preserved"
            requires_review = True
        else:
            classification = EndpointClassification.MISSING_OR_UNSUPPORTED
            rationale = "no standard_type and parser produced no endpoint"
            requires_review = True
    elif parser_quarantined and parser_reason == "no_value" and not activity.get("standard_value"):
        # A numeric endpoint exists in the raw label, but the numeric observation is absent.
        override = _TYPE_OVERRIDES.get(str(raw_type_text)) if raw_type_text else None
        if override == parser_endpoint and parser_endpoint not in ("ki", "kd", "ic50", "ec50"):
            classification = EndpointClassification.TYPE_OVERRIDE
            rationale = (
                f"parser recognised endpoint {parser_endpoint!r} from explicit type override "
                f"{raw_type_text!r}; numeric value absent, measurement stays quarantined"
            )
            requires_review = parser_endpoint in ("pa2", "kd_apparent", "ki_apparent")
        elif raw_st_text != parser_endpoint:
            classification = EndpointClassification.CASE_NORMALIZABLE
            rationale = (
                f"raw standard_type={raw_st_text!r} differs from canonical {parser_endpoint!r} "
                "by case/representation; numeric value absent, measurement stays quarantined"
            )
            requires_review = False
        else:
            classification = EndpointClassification.CANONICAL_EXPLICIT
            rationale = (
                "parser recognised canonical endpoint; numeric value absent, measurement stays "
                "quarantined"
            )
            requires_review = False
    elif parser_quarantined and parser_reason != "no_value":
        # Parser refused the measurement (unit/relation/domain/log). Endpoint label is still
        # recorded; classify by representation, not as scientific confirmation.
        override = _TYPE_OVERRIDES.get(str(raw_type_text)) if raw_type_text else None
        if override == parser_endpoint and parser_endpoint not in ("ki", "kd", "ic50", "ec50"):
            classification = EndpointClassification.TYPE_OVERRIDE
            rationale = (
                f"parser endpoint {parser_endpoint!r} from explicit type override "
                f"{raw_type_text!r}; measurement quarantined with reason {parser_reason!r}"
            )
            requires_review = parser_endpoint in ("pa2", "kd_apparent", "ki_apparent")
        elif raw_st_text != parser_endpoint:
            classification = EndpointClassification.CASE_NORMALIZABLE
            rationale = (
                f"raw standard_type={raw_st_text!r} differs from canonical {parser_endpoint!r}; "
                f"measurement quarantined with reason {parser_reason!r}"
            )
            requires_review = False
        else:
            classification = EndpointClassification.CANONICAL_EXPLICIT
            rationale = (
                f"parser endpoint {parser_endpoint!r} equals raw standard_type; measurement "
                f"quarantined with reason {parser_reason!r}"
            )
            requires_review = False
    elif parser_endpoint and raw_st_text not in (None, "") and raw_st_text != parser_endpoint:
        # standard_type case differs (Ki vs ki). Check whether type implies a different endpoint.
        override = _TYPE_OVERRIDES.get(str(raw_type_text))
        if override is not None and override != parser_endpoint:
            classification = EndpointClassification.MULTI_INTERPRETATION
            rationale = (
                f"raw standard_type={raw_st_text!r} and raw type={raw_type_text!r} imply "
                f"different endpoints; parser endpoint={parser_endpoint!r}; kept ambiguous"
            )
            requires_review = True
        elif override is not None and override == parser_endpoint and parser_endpoint not in ("ki", "kd", "ic50", "ec50"):
            classification = EndpointClassification.TYPE_OVERRIDE
            rationale = (
                f"parser endpoint {parser_endpoint!r} comes from explicit type override "
                f"{raw_type_text!r} over standard_type={raw_st_text!r}; not a scientific confirmation"
            )
            requires_review = parser_endpoint in ("pa2", "kd_apparent", "ki_apparent")
        else:
            classification = EndpointClassification.CASE_NORMALIZABLE
            rationale = (
                f"raw standard_type={raw_st_text!r} differs from canonical {parser_endpoint!r} only "
                "by case/representation; raw label preserved"
            )
            requires_review = False
    elif parser_endpoint and (raw_st_text is None or raw_st_text == "") and raw_type_text:
        override = _TYPE_OVERRIDES.get(raw_type_text)
        if override == parser_endpoint and parser_endpoint not in ("ki", "kd", "ic50", "ec50"):
            classification = EndpointClassification.TYPE_OVERRIDE
            rationale = (
                f"parser endpoint {parser_endpoint!r} from explicit type override {raw_type_text!r}"
            )
            requires_review = parser_endpoint in ("pa2", "kd_apparent", "ki_apparent")
        else:
            classification = EndpointClassification.MULTI_INTERPRETATION
            rationale = (
                f"raw standard_type is absent and raw type={raw_type_text!r}; parser endpoint="
                f"{parser_endpoint!r}; endpoint origin is not explicit"
            )
            requires_review = True
    elif parser_endpoint and raw_type_text and raw_type_text != parser_endpoint:
        override = _TYPE_OVERRIDES.get(raw_type_text)
        if override == parser_endpoint and parser_endpoint not in ("ki", "kd", "ic50", "ec50"):
            classification = EndpointClassification.TYPE_OVERRIDE
            rationale = (
                f"parser endpoint {parser_endpoint!r} from explicit type override {raw_type_text!r}"
            )
            requires_review = parser_endpoint in ("pa2", "kd_apparent", "ki_apparent")
        elif override is not None and override != parser_endpoint:
            classification = EndpointClassification.MULTI_INTERPRETATION
            rationale = (
                f"raw standard_type={raw_st_text!r} and raw type={raw_type_text!r} imply different "
                f"endpoints; parser endpoint={parser_endpoint!r}; kept ambiguous"
            )
            requires_review = True
        else:
            classification = EndpointClassification.CANONICAL_EXPLICIT
            rationale = "raw standard_type already canonical; parser endpoint equals it"
            requires_review = False
    else:
        classification = EndpointClassification.CANONICAL_EXPLICIT
        rationale = "raw standard_type already canonical; parser endpoint equals it"
        requires_review = False

    return EndpointRecord(
        activity_id=aid,
        raw_standard_type=raw_st_text,
        raw_type=raw_type_text,
        raw_standard_relation=str(activity.get("standard_relation")) if activity.get("standard_relation") is not None else None,
        raw_standard_units=str(activity.get("standard_units")) if activity.get("standard_units") is not None else None,
        raw_standard_value=str(activity.get("standard_value")) if activity.get("standard_value") is not None else None,
        raw_value=str(activity.get("value")) if activity.get("value") is not None else None,
        raw_relation=str(activity.get("relation")) if activity.get("relation") is not None else None,
        raw_units=str(activity.get("units")) if activity.get("units") is not None else None,
        parser_endpoint=parser_endpoint,
        parser_status=parser_status,
        parser_reason=parser_reason,
        parser_quarantined=parser_quarantined,
        classification=classification,
        canonical_endpoint=canonical,
        candidate_endpoint=candidate_endpoint,
        candidate_measurement_present=candidate_measurement_present,
        candidate_conflict=candidate_conflict,
        requires_human_review=requires_review,
        rationale=rationale,
    )


class PA2ReviewSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = PA2_REVIEW_VERSION
    total_raw_pa2: int
    by_disposition: dict[str, int]
    by_assay_type: dict[str, int]
    by_relation: dict[str, int]
    description_schild_count: int
    description_antagonist_count: int
    description_agonist_only_count: int
    description_neither_count: int
    source_annotation_tension: str = "PRESERVED"
    note: str


def build_pa2_review_record(
    activity: dict[str, Any],
    *,
    source_file: str,
    raw_source_sha256: str,
    parser_endpoint: str | None,
    parser_parse_status: str,
    parser_reason: str,
    parser_quarantined: bool,
    parser_exponent: Any,
    parser_derived_concentration_nm: Any,
    parser_log_form: str | None,
    candidate_endpoint: str | None,
    candidate_value: Any,
    candidate_unit: str | None,
    candidate_measurement_present: bool | None,
    contract_representation: dict[str, Any],
) -> PA2ReviewRecord:
    desc = str(activity.get("assay_description") or "")
    schild = bool(_PA2_DESC_RE.search(desc))
    antagonist = bool(_ANTAGONIST_RE.search(desc))
    agonist = bool(_AGONIST_RE.search(desc))
    agonist_only = agonist and not antagonist
    neither = not agonist and not antagonist

    raw_relation = activity.get("standard_relation")
    raw_relation_s = str(raw_relation) if raw_relation is not None else None
    raw_value = activity.get("value")
    raw_value_s = None if raw_value is None else str(raw_value)
    relation_exact = raw_relation_s == "="

    # Plausibility is a *review flag*, not a scientific validity conclusion. Common pA2 values
    # are typically positive and below ~12; the range is a prompt for review only.
    plausibility = "NOT_PARSEABLE"
    try:
        f = float(raw_value_s) if raw_value_s not in (None, "") else None
    except ValueError:
        f = None
    if f is not None:
        plausibility = "WITHIN_COMMON_RANGE" if 0.0 <= f <= 14.0 else "OUTSIDE_COMMON_RANGE"
        if f <= 0:
            plausibility = "OUTSIDE_COMMON_RANGE"

    data_validity = activity.get("data_validity_comment")
    activity_comment = activity.get("activity_comment")
    std_text = activity.get("standard_text_value")
    text_value = activity.get("text_value")
    source_annotation_tension = activity.get("standard_type") == "Kd" and activity.get("type") == "pA2"

    basis: list[str] = []
    if parser_quarantined:
        disposition = PA2ReviewDisposition.PARSER_QUARANTINED_REQUIRES_REVIEW
        basis.append(
            f"existing parser quarantined the record with reason {parser_reason!r}; raw payload preserved"
        )
    elif not relation_exact:
        disposition = PA2ReviewDisposition.NON_EXACT_RELATION_REQUIRES_REVIEW
        basis.append(
            f"raw relation {raw_relation_s!r} is non-exact; direction on the negative-log scale is unresolved"
        )
    elif agonist_only:
        disposition = PA2ReviewDisposition.CONTEXT_DESCRIPTION_CONFLICT
        basis.append(
            "assay description contains agonist wording without antagonist wording; pA2 "
            "Schild antagonist context is not confirmed by the description"
        )
    elif not antagonist and not schild:
        disposition = PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED
        basis.append(
            "type='pA2' is source-explicit, but the assay description does not mention Schild, "
            "Gaddum or antagonist context; concentration conversion requires review"
        )
    elif schild and antagonist:
        disposition = PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED
        basis.append(
            "source type='pA2' and assay description mentions Schild/Gaddum/pA2 and antagonist context"
        )
    elif antagonist:
        disposition = PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED
        basis.append(
            "source type='pA2' and assay description mentions antagonist context; explicit "
            "Schild analysis wording is not required in every description"
        )
    else:
        disposition = PA2ReviewDisposition.REQUIRES_HUMAN_REVIEW
        basis.append("pA2 context could not be classified from the description; human review required")

    # Source validity flag overrides only when nothing more severe was found.
    if data_validity not in (None, "") or (
        activity_comment not in (None, "") and not relation_exact
    ):
        if disposition == PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED:
            disposition = PA2ReviewDisposition.SOURCE_VALIDITY_FLAGGED
            basis.append(f"source data_validity_comment={data_validity!r}; flagged for review")

    requires_review = disposition not in (
        PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED,
    )
    if source_annotation_tension:
        basis.append(
            "raw standard_type='Kd' while raw type='pA2'; both preserved; no automatic rewrite or "
            "binding-constant mapping"
        )

    return PA2ReviewRecord(
        activity_id=str(activity.get("activity_id")),
        review_version=PA2_REVIEW_VERSION,
        raw_source_sha256=raw_source_sha256,
        source_file=source_file,
        raw_payload_keys=sorted(activity.keys()),
        raw_type=activity.get("type") if activity.get("type") is None else str(activity.get("type")),
        raw_standard_type=activity.get("standard_type") if activity.get("standard_type") is None else str(activity.get("standard_type")),
        raw_standard_value=str(activity.get("standard_value")) if activity.get("standard_value") is not None else None,
        raw_standard_units=str(activity.get("standard_units")) if activity.get("standard_units") is not None else None,
        raw_value=raw_value_s,
        raw_value_units=str(activity.get("units")) if activity.get("units") is not None else None,
        raw_relation=raw_relation_s,
        raw_exponent_value=raw_value_s,
        assay_type=str(activity.get("assay_type")) if activity.get("assay_type") is not None else None,
        assay_chembl_id=activity.get("assay_chembl_id") if activity.get("assay_chembl_id") is None else str(activity.get("assay_chembl_id")),
        assay_description=activity.get("assay_description") if activity.get("assay_description") is None else str(activity.get("assay_description")),
        target_chembl_id=activity.get("target_chembl_id") if activity.get("target_chembl_id") is None else str(activity.get("target_chembl_id")),
        target_pref_name=activity.get("target_pref_name") if activity.get("target_pref_name") is None else str(activity.get("target_pref_name")),
        target_organism=activity.get("target_organism") if activity.get("target_organism") is None else str(activity.get("target_organism")),
        data_validity_comment=data_validity if data_validity is None else str(data_validity),
        activity_comment=activity_comment if activity_comment is None else str(activity_comment),
        raw_standard_text_value=std_text if std_text is None else str(std_text),
        raw_text_value=text_value if text_value is None else str(text_value),
        description_has_schild_term=schild,
        description_has_antagonist_term=antagonist,
        description_has_agonist_only_term=agonist_only,
        description_neither_term=neither,
        source_annotation_tension="PRESERVED",
        exponent_plausibility=plausibility,
        relation_is_exact=relation_exact,
        parser_endpoint=parser_endpoint,
        parser_parse_status=parser_parse_status,
        parser_reason=parser_reason,
        parser_quarantined=parser_quarantined,
        parser_exponent=str(parser_exponent) if parser_exponent is not None else None,
        parser_derived_concentration_nm=str(parser_derived_concentration_nm)
        if parser_derived_concentration_nm is not None else None,
        parser_log_form=parser_log_form,
        candidate_endpoint=candidate_endpoint,
        candidate_value=str(candidate_value) if candidate_value is not None else None,
        candidate_unit=candidate_unit,
        candidate_measurement_present=candidate_measurement_present,
        contract_representation=contract_representation,
        disposition=disposition,
        disposition_basis=basis,
        requires_human_review=requires_review,
        note=(
            "Review disposition is an automated classification over raw fields and existing "
            "parser/contract output; it is not an expert sign-off and does not authorize a "
            "binding-constant interpretation."
        ),
    )


#: Text-only source outcomes, used for inventory classification (no conversion to numeric).
TEXT_ONLY_SEMANTIC_ROLES = {
    "Not active": "SOURCE_TEXTUAL_OUTCOME_INACTIVE",
    "Not determined": "SOURCE_TEXTUAL_OUTCOME_NOT_DETERMINED",
    "No effect": "SOURCE_TEXTUAL_OUTCOME_NO_EFFECT",
    "No inhibition": "SOURCE_TEXTUAL_OUTCOME_NO_INHIBITION",
    "No activity": "SOURCE_TEXTUAL_OUTCOME_NO_ACTIVITY",
    "Active": "SOURCE_TEXTUAL_OUTCOME_ACTIVE",
}


def classify_text_record(
    activity: dict[str, Any],
    *,
    field_name: str,
    raw_text: str,
    candidate_projection_present: bool,
) -> TextRecord:
    role = TEXT_ONLY_SEMANTIC_ROLES.get(raw_text, "SOURCE_TEXTUAL_OUTCOME_UNCLASSIFIED")
    candidate_status = "PRESERVED" if candidate_projection_present else "LOST"
    return TextRecord(
        activity_id=str(activity.get("activity_id")),
        field_name=field_name,  # type: ignore[arg-type]
        field_origin={
            "standard_text_value": "STANDARD_TEXT_VALUE",
            "text_value": "TEXT_VALUE",
            "activity_comment": "ACTIVITY_COMMENT",
            "data_validity_comment": "DATA_VALIDITY_COMMENT",
        }[field_name],  # type: ignore[arg-type]
        raw_text=raw_text,
        text_semantic_role=role,
        candidate_projection_status=candidate_status,  # type: ignore[arg-type]
        extraction_status=ExtractionStatus.UNSUPPORTED,
        epistemic_status=EpistemicStatus.SOURCE_REPORTED,
        validation_status=ValidationStatus.REQUIRES_HUMAN_REVIEW,
        source_span=None,
        extraction_rule_id=None,
        extraction_rule_version=TEXT_SEMANTICS_VERSION,
        extracted_value=None,
        requires_human_review=True,
        note=(
            "Source-declared free text preserved verbatim. No numeric conversion and no label "
            "assignment; text semantic role is descriptive only."
        ),
    )


__all__ = [
    "ENDPOINT_CLASSIFICATION_VERSION",
    "PA2_REVIEW_VERSION",
    "TEXT_SEMANTICS_VERSION",
    "EndpointRemediationSummary",
    "PA2ReviewSummary",
    "TEXT_ONLY_SEMANTIC_ROLES",
    "classify_endpoint",
    "build_pa2_review_record",
    "classify_text_record",
]

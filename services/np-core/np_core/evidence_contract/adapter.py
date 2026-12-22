"""Read-only adapter from frozen source records to Evidence Contract v1 records.

The adapter never writes to the frozen cache, candidate artifact or identity index. It reads one
raw activity payload, optionally one candidate projection row and optionally a Layer A resolver
result, and emits a typed ``EvidenceRecord`` with explicit Layer 0–3 objects, provenance,
conflicts and abstentions.

No model training or qualification is performed. The output is always
``training_qualification='NOT_QUALIFIED'``.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from ..data.chembl import Measurement, _mechanism_from_activity, _technique, parse_measurement
from ..evidence.semantics import (
    action_type_text,
    assay_modality_for,
    functional_effect_for,
    target_family_or_unknown,
)
from .comparability import default_comparability
from .contract import (
    ANNOTATION_RULE_VERSION,
    AssayContext,
    AssayIdentityReference,
    AssayModality,
    AssaySystemContext,
    CandidateProjection,
    ChemicalIdentityReference,
    CONTRACT_VERSION,
    EvidenceIdentity,
    EvidenceRecord,
    FunctionalEffectValue,
    IDENTITY_INDEX_VERSION,
    IDENTITY_POLICY_VERSION,
    IdentityCandidate,
    IdentityReferences,
    IdentityStatus,
    MechanismScope,
    MechanismValue,
    MeasurementEndpoint,
    MeasurementIdentityReference,
    PARSER_VERSION,
    ParsedObservation,
    SourceProvenance,
    TargetFamily,
    TargetIdentityReference,
    _CONCENTRATION_ENDPOINTS,
    _CRITICAL_ASSAY_FIELDS,
    _PERCENT_ENDPOINTS,
    _RELATED_STATES,
    _raw_text,
    canonical_sha256,
    compute_measurement_id,
    compute_record_id,
)
from .measurement import build_normalized_measurement, build_parsed_observation
from .provenance import (
    assay_abstentions,
    candidate_conflicts,
    identity_abstentions,
    measurement_abstentions,
)

_ISOTOPE_RE = re.compile(r"\[\d+[A-Z][a-z]?")
_CONFLICT_FLAGS: dict[str, str] = {
    "ENDPOINT_VOCABULARY": "G04_ENDPOINT_VOCABULARY_CONFLICT",
    "PA2_REPRESENTATION": "G06_PA2_REPRESENTATION_CONFLICT",
    "TEXT_FIELD_PROJECTION_LOSS": "G05_TEXT_FIELD_PROJECTION_LOSS",
    "ACTIVITY_COMMENT_PROJECTION_LOSS": "G05_ACTIVITY_COMMENT_PROJECTION_LOSS",
    "DATA_VALIDITY_COMMENT_PROJECTION_LOSS": "G05_DATA_VALIDITY_COMMENT_PROJECTION_LOSS",
    "MEASUREMENT_PRESENCE": "CANDIDATE_MEASUREMENT_PRESENCE_CONFLICT",
    "MEASUREMENT_VALUE": "CANDIDATE_MEASUREMENT_VALUE_CONFLICT",
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        import pandas as pd
        if value is pd.NA or value is pd.NaT:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _candidate_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    text = str(value)
    return text if text != "" else None


def _candidate_float(value: Any):
    if _is_missing(value):
        return None
    from decimal import Decimal
    return Decimal(str(value))


def _candidate_bool(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    return bool(value)


def candidate_projection_from_row(row: dict[str, Any] | None) -> CandidateProjection:
    if row is None:
        return CandidateProjection()
    return CandidateProjection(
        provided=True,
        activity_id=_candidate_text(row.get("activity_id")),
        endpoint=_candidate_text(row.get("endpoint")),
        value=_candidate_float(row.get("value")),
        unit=_candidate_text(row.get("unit")),
        qualifier=_candidate_text(row.get("qualifier")),
        parse_status=_candidate_text(row.get("parse_status")),
        measurement_present=_candidate_bool(row.get("measurement_present")),
        disposition=_candidate_text(row.get("disposition")),
        drop_reason=_candidate_text(row.get("drop_reason")),
        mechanism=_candidate_text(row.get("mechanism")),
        source_action_type=_candidate_text(row.get("source_action_type")),
        target_family=_candidate_text(row.get("target_family")),
        assay_modality=_candidate_text(row.get("assay_modality")),
        functional_effect=_candidate_text(row.get("functional_effect")),
        activity_comment=_candidate_text(row.get("activity_comment")),
        data_validity_comment=_candidate_text(row.get("data_validity_comment")),
        standard_text_value=_candidate_text(row.get("standard_text_value")),
        text_value=_candidate_text(row.get("text_value")),
    )


def _target_family(value: Any) -> TargetFamily:
    try:
        return TargetFamily(target_family_or_unknown(value))
    except ValueError:
        return TargetFamily.UNKNOWN


def _assay_system(activity: dict[str, Any]) -> AssaySystemContext:
    assay_type = _raw_text(activity.get("assay_type"))
    bao_label = _raw_text(activity.get("bao_label"))
    technique = _technique(activity).value
    description = _raw_text(activity.get("assay_description"))
    # Only explicitly structured fields are populated. Free text is not parsed into species,
    # cell line, tissue, expression system, construct, readout, substrate/ligand or conditions.
    values: dict[str, Any] = {
        "species": None,
        "biological_system": None,
        "cell_line": None,
        "tissue": None,
        "expression_system": None,
        "receptor_construct": None,
        "isoform": None,
        "assay_format": bao_label,
        "technique": technique if technique != "unknown" else None,
        "readout": None,
        "substrate_or_ligand": None,
        "temperature_c": None,
        "ph": None,
        "incubation": None,
    }
    missing = [name for name in _CRITICAL_ASSAY_FIELDS if values.get(name) in (None, "")]
    if not missing:
        status = "STRUCTURED"
    elif description and not any(values.get(k) is not None for k in ("species", "biological_system", "receptor_construct")):
        status = "RAW_TEXT_ONLY"
    elif any(values.get(k) is not None for k in ("assay_format", "technique")):
        status = "PARTIAL"
    else:
        status = "MISSING"
    return AssaySystemContext(
        **values,
        extraction_status=status,
        missing_fields=missing,
    )


def _assay_context(activity: dict[str, Any], target_id: str | None) -> AssayContext:
    system = _assay_system(activity)
    metadata_status = {
        "STRUCTURED": "COMPLETE",
        "PARTIAL": "PARTIAL",
        "RAW_TEXT_ONLY": "RAW_TEXT_ONLY",
        "MISSING": "MISSING",
    }[system.extraction_status]
    return AssayContext(
        assay_chembl_id=_raw_text(activity.get("assay_chembl_id")),
        assay_type_raw=_raw_text(activity.get("assay_type")),
        assay_modality=AssayModality(assay_modality_for(activity.get("assay_type"))),
        assay_description_raw=_raw_text(activity.get("assay_description")),
        target_id=target_id,
        source_target_id=_raw_text(activity.get("target_chembl_id")),
        target_name=_raw_text(activity.get("target_pref_name")),
        target_organism_declared=_raw_text(activity.get("target_organism")),
        target_variant=_raw_text(activity.get("assay_variant_mutation")),
        target_variant_accession=_raw_text(activity.get("assay_variant_accession")),
        bao_label=_raw_text(activity.get("bao_label")),
        bao_endpoint=_raw_text(activity.get("bao_endpoint")),
        technique=system.technique,
        assay_system=system,
        metadata_status=metadata_status,
    )


def _chemical_identity(
    activity: dict[str, Any],
    *,
    resolution: dict[str, Any] | None,
) -> ChemicalIdentityReference:
    raw_smiles = _raw_text(activity.get("canonical_smiles"))
    molecule_id = _raw_text(activity.get("molecule_chembl_id"))
    parent_id = _raw_text(activity.get("parent_molecule_chembl_id"))
    flags: list[str] = []
    requires_review = False
    if raw_smiles and "." in raw_smiles:
        flags.append("B18_MIXTURE_POLICY_G08_PROVISIONAL")
        requires_review = True
    if raw_smiles and _ISOTOPE_RE.search(raw_smiles):
        flags.append("B14_ISOTOPE_POLICY_PROVISIONAL")
        requires_review = True

    base: dict[str, Any] = {
        "source_molecule_id": molecule_id,
        "source_parent_molecule_id": parent_id,
        "source_structure_raw": raw_smiles,
        "source_structure_sha256": (
            hashlib.sha256(raw_smiles.encode("utf-8")).hexdigest() if raw_smiles else None
        ),
    }

    if resolution is None:
        return ChemicalIdentityReference(
            status=IdentityStatus.SOURCE_MOLECULE_ID_ONLY,
            resolution_state="SOURCE_MOLECULE_RECORD",
            resolution_policy_version=IDENTITY_POLICY_VERSION,
            identity_index_version=IDENTITY_INDEX_VERSION,
            provisional_policy_flags=flags,
            requires_human_review=requires_review,
            note=(
                "No structure query was run. The source molecule ID is an evidence join key, "
                "not a structure-exact identity; related and parent identities are not merged."
            ),
            **base,
        )

    state = resolution.get("state")
    if not state:
        raise ValueError("identity resolution must carry a state")
    exact_ids = sorted({str(v) for v in (resolution.get("exact_molecule_ids") or [])})
    related = resolution.get("related_candidates") or []
    related_candidates = [
        IdentityCandidate(
            candidate_id=str(item.get("candidate_id")),
            state=str(item.get("state")),
            observations=[str(o) for o in (item.get("observations") or [])],
            reason=str(item.get("reason") or ""),
        )
        for item in related
    ]
    variants_structure = resolution.get("source_structure_variants") or []
    variants_parent = resolution.get("source_parent_variants") or []
    if state == "EXACT_IDENTITY":
        status = IdentityStatus.EXACT_STRUCTURE_IDENTITY
    elif state == "SOURCE_MOLECULE_RECORD":
        status = IdentityStatus.SOURCE_MOLECULE_ID_ONLY
    elif state in _RELATED_STATES:
        status = IdentityStatus.RELATED
    elif state == "AMBIGUOUS_IDENTITY":
        status = IdentityStatus.AMBIGUOUS
    elif state in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
        status = IdentityStatus.SOURCE_CONFLICT
    else:
        status = IdentityStatus.UNRESOLVED
    if state == "TAUTOMER_DIFFERENCE" and "B13_TAUTOMER_POLICY_PROVISIONAL" not in flags:
        flags.append("B13_TAUTOMER_POLICY_PROVISIONAL")
    if state in ("STEREO_UNSPECIFIED_MATCH", "CONSTITUTION_ONLY_MATCH", "TAUTOMER_DIFFERENCE",
                 "SOURCE_STRUCTURE_UNAVAILABLE", "AMBIGUOUS_IDENTITY"):
        requires_review = True
    return ChemicalIdentityReference(
        status=status,
        resolution_state=state,
        resolution_policy_version=IDENTITY_POLICY_VERSION,
        identity_index_version=IDENTITY_INDEX_VERSION,
        exact_molecule_ids=exact_ids,
        related_candidates=related_candidates,
        source_structure_variants=list(variants_structure),
        source_parent_variants=list(variants_parent),
        provisional_policy_flags=flags,
        requires_human_review=requires_review,
        note=resolution.get("note"),
        **base,
    )


def _annotation_provenance() -> list[Any]:
    from .contract import AnnotationProvenance

    return [
        AnnotationProvenance(
            field="raw_observation.payload",
            layer="layer_0_raw_source",
            origin="SOURCE",
            note="Complete frozen cache activity payload, preserved verbatim.",
        ),
        AnnotationProvenance(
            field="parsed_observation",
            layer="layer_1_parsed_observation",
            origin="DERIVED_RULE",
            rule_id="np_core.data.chembl.parse_measurement",
            rule_version=PARSER_VERSION,
            input_fields=["raw_observation.payload"],
            output_fields=["parsed_observation"],
            note="Parser reads endpoint, relation, numeric value, units and log fields.",
        ),
        AnnotationProvenance(
            field="normalized_measurement",
            layer="layer_2_normalized_measurement",
            origin="DERIVED_RULE",
            rule_id="np_core.evidence_contract.measurement.build_normalized_measurement",
            rule_version="npn-measurement-normalization-1.0.0",
            input_fields=["parsed_observation", "normalized_measurement.normalization_steps"],
            output_fields=["normalized_measurement"],
            note="Normalization adds semantic class, interval and pA2 separation; raw facts remain.",
        ),
        AnnotationProvenance(
            field="assay_context",
            layer="layer_3_scientific_annotation",
            origin="DERIVED_RULE",
            rule_id="npn_core.evidence_contract.adapter._assay_context",
            rule_version=CONTRACT_VERSION,
            input_fields=["raw_observation.payload"],
            output_fields=["assay_context"],
            note="Only structured source fields populate the assay system; free text is not parsed.",
        ),
        AnnotationProvenance(
            field="scientific_annotation",
            layer="layer_3_scientific_annotation",
            origin="DERIVED_RULE",
            rule_id="cns-mechanism-mapping",
            rule_version=ANNOTATION_RULE_VERSION,
            input_fields=["assay_type", "action_type", "target_family", "standard_type", "type"],
            output_fields=["mechanism", "mechanism_scope", "functional_effect"],
            note="Reuses the existing shared semantic rules; no new pharmacological interpretation.",
        ),
        AnnotationProvenance(
            field="identity_references",
            layer="layer_3_scientific_annotation",
            origin="JOINED",
            rule_id="layer-a-identity-resolver",
            rule_version=IDENTITY_POLICY_VERSION,
            input_fields=["canonical_smiles", "molecule_chembl_id", "parent_molecule_chembl_id"],
            output_fields=["identity_references.chemical"],
            note="Identity is an explicit reference, not a new resolver; related is never exact.",
        ),
        AnnotationProvenance(
            field="candidate_projection",
            layer="layer_1_to_candidate_projection",
            origin="JOINED",
            rule_id="candidate_projection_comparison",
            rule_version=CONTRACT_VERSION,
            input_fields=["candidate_projection", "parsed_observation", "normalized_measurement"],
            output_fields=["conflicts"],
            note="Candidate projection is compared, never allowed to overwrite raw or parsed facts.",
        ),
    ]


def build_contract_record(
    activity: dict[str, Any],
    *,
    source_provenance: SourceProvenance | None = None,
    candidate_row: dict[str, Any] | None = None,
    identity_resolution: dict[str, Any] | None = None,
    target_id: str | None = None,
    target_family: str | None = None,
    source_file: str | None = None,
    snapshot_id: str | None = None,
    cache_content_sha256: str | None = None,
    cache_manifest_sha256: str | None = None,
    candidate_dataset_id: str | None = None,
    candidate_sha256: str | None = None,
    candidate_manifest_sha256: str | None = None,
    candidate_semantic_version: str | None = None,
    candidate_transformation_version: str | None = None,
) -> EvidenceRecord:
    """Build one Evidence Contract v1 record from a raw frozen activity payload."""
    payload = dict(activity)
    payload_sha = canonical_sha256(payload)
    activity_id = str(payload.get("activity_id"))
    if activity_id in ("", "None"):
        raise ValueError("raw activity payload has no activity_id")
    source_system = "chembl"
    if source_provenance is None:
        source_provenance = SourceProvenance(
            source_system=source_system,
            snapshot_id=snapshot_id,
            source_file=source_file,
            cache_content_sha256=cache_content_sha256,
            cache_manifest_sha256=cache_manifest_sha256,
            candidate_dataset_id=candidate_dataset_id,
            candidate_sha256=candidate_sha256,
            candidate_manifest_sha256=candidate_manifest_sha256,
            candidate_semantic_version=candidate_semantic_version,
            candidate_transformation_version=candidate_transformation_version,
            identity_policy_version=IDENTITY_POLICY_VERSION,
            identity_index_version=IDENTITY_INDEX_VERSION,
            raw_payload_sha256=payload_sha,
            contract_version=CONTRACT_VERSION,
        )
    if source_provenance.raw_payload_sha256 != payload_sha:
        raise ValueError("source_provenance.raw_payload_sha256 does not match the activity payload")
    if source_provenance.source_system != source_system:
        raise ValueError("Evidence Contract v1 currently supports ChEMBL source payloads only")

    measurement: Measurement = parse_measurement(payload)
    parsed = build_parsed_observation(payload, measurement)
    normalized = build_normalized_measurement(payload, measurement)
    candidate = candidate_projection_from_row(candidate_row)

    # Target family: explicit argument wins; otherwise candidate projection; otherwise unknown.
    family_source = target_family
    if family_source is None and candidate.provided:
        family_source = candidate.target_family
    family = _target_family(family_source)

    # Reuse the existing mechanism mapping only for a parsed, non-quarantined measurement.
    if normalized.normalization_status.value == "NORMALIZED" and measurement.endpoint is not None:
        mechanism_enum = _mechanism_from_activity(payload, measurement.endpoint, family.value)
        mechanism = MechanismValue(mechanism_enum.value)
    else:
        mechanism = MechanismValue.UNKNOWN

    modality = AssayModality(assay_modality_for(payload.get("assay_type")))
    action_text = action_type_text(payload.get("action_type"))
    effect_text = functional_effect_for(action_text, modality.value)
    functional_effect = FunctionalEffectValue(effect_text) if effect_text is not None else None

    from ..evidence.semantics import is_functional_effect_record, mechanism_scope_for

    scope = mechanism_scope_for(
        assay_modality=modality.value,
        functional_effect=effect_text,
        mechanism=mechanism.value,
        source_action_type=action_text,
    )
    eligible = is_functional_effect_record({
        "assay_modality": modality.value,
        "functional_effect": effect_text,
        "mechanism": mechanism.value,
        "source_action_type": action_text,
    })
    from .contract import ScientificAnnotation

    annotation = ScientificAnnotation(
        mechanism=mechanism,
        source_action_type=action_text,
        target_family=family,
        assay_modality=modality,
        functional_effect=functional_effect,
        mechanism_scope=MechanismScope(scope),
        functional_effect_record_eligible=eligible,
        annotation_status=(
            "NOT_ASSESSED_QUARANTINED"
            if normalized.normalization_status.value == "QUARANTINED"
            else "ASSESSED"
        ),
        review_flags=[],
    )

    assay_context = _assay_context(payload, target_id)
    chemical = _chemical_identity(payload, resolution=identity_resolution)

    record_id = compute_record_id(
        contract_version=CONTRACT_VERSION,
        source_system=source_system,
        activity_id=activity_id,
        payload_sha256=payload_sha,
    )
    measurement_id = compute_measurement_id(record_id, normalized)

    identity_refs = IdentityReferences(
        evidence=EvidenceIdentity(
            source_system=source_system,
            source_record_id=activity_id,
            source_record_id_secondary=_raw_text(payload.get("record_id")),
            document_chembl_id=_raw_text(payload.get("document_chembl_id")),
            assay_chembl_id=_raw_text(payload.get("assay_chembl_id")),
            source_file=source_file,
            source_payload_sha256=payload_sha,
        ),
        chemical=chemical,
        target=TargetIdentityReference(
            target_id_internal=target_id,
            source_target_id=_raw_text(payload.get("target_chembl_id")),
            target_name=_raw_text(payload.get("target_pref_name")),
            target_organism_declared=_raw_text(payload.get("target_organism")),
            target_family=family,
        ),
        assay=AssayIdentityReference(
            assay_chembl_id=_raw_text(payload.get("assay_chembl_id")),
            document_chembl_id=_raw_text(payload.get("document_chembl_id")),
            assay_type_raw=_raw_text(payload.get("assay_type")),
            assay_modality=modality,
            bao_label=_raw_text(payload.get("bao_label")),
            bao_endpoint=_raw_text(payload.get("bao_endpoint")),
            technique=assay_context.technique,
        ),
        measurement=MeasurementIdentityReference(
            measurement_id=measurement_id,
            source_record_id=activity_id,
        ),
    )

    abstentions = (
        measurement_abstentions(parsed, normalized)
        + assay_abstentions(assay_context)
        + identity_abstentions(chemical)
    )
    conflicts = candidate_conflicts(
        parsed=parsed,
        normalized=normalized,
        candidate=candidate,
    )
    review_flags: list[str] = []
    for flag in chemical.provisional_policy_flags:
        if flag not in review_flags:
            review_flags.append(flag)
    if normalized.endpoint == MeasurementEndpoint.PA2 and normalized.qualifier is not None and normalized.qualifier.value != "=":
        review_flags.append("PA2_RELATION_DIRECTION_REVIEW")
    if assay_context.metadata_status == "RAW_TEXT_ONLY":
        review_flags.append("ASSAY_CONTEXT_RAW_TEXT_ONLY")
    for conflict in conflicts:
        flag = _CONFLICT_FLAGS.get(conflict.dimension)
        if flag and flag not in review_flags:
            review_flags.append(flag)

    has_abstention = bool(abstentions)
    has_conflict = bool(conflicts)
    validation_status = (
        "VALID_WITH_ABSTENTION_AND_CONFLICTS" if has_abstention and has_conflict
        else "VALID_WITH_ABSTENTION" if has_abstention
        else "VALID_WITH_UNRESOLVED_CONFLICTS" if has_conflict
        else "VALID"
    )

    return EvidenceRecord(
        contract_version=CONTRACT_VERSION,
        record_id=record_id,
        validation_status=validation_status,
        source_provenance=source_provenance,
        raw_observation={
            "payload": payload,
            "source_record_id": activity_id,
            "payload_sha256": payload_sha,
            "source_field_names": sorted(payload.keys()),
        },
        parsed_observation=parsed,
        normalized_measurement=normalized,
        assay_context=assay_context,
        scientific_annotation=annotation,
        identity_references=identity_refs,
        comparability=default_comparability(),
        annotation_provenance=_annotation_provenance(),
        candidate_projection=candidate,
        abstentions=abstentions,
        conflicts=conflicts,
        review_flags=review_flags,
    )


__all__ = [
    "build_contract_record",
    "candidate_projection_from_row",
]

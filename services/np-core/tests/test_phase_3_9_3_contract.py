"""Phase 3.9.3 — Evidence Contract v1 semantic tests.

Tests validate scientific semantics, not only Python types: layer boundaries, measurement
semantics (including pA2), censoring, comparability, provenance, identity propagation, conflict
preservation, structured abstention, and contract integrity. Synthetic cases are explicitly
labelled ``synthetic`` in their case ids/comments.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.chembl import parse_measurement  # noqa: E402
from np_core.evidence_contract import (  # noqa: E402
    ABSTENTION_CODE_BY_DROP_REASON,
    AbstentionCode,
    AssayModality,
    CandidateProjection,
    ChemicalIdentityReference,
    ComparabilityState,
    ComputationalInferenceRecord,
    CONTRACT_VERSION,
    EvidenceRecord,
    IdentityCandidate,
    IdentityStatus,
    MeasurementEndpoint,
    MeasurementScale,
    MeasurementSemanticClass,
    MechanismScope,
    MechanismValue,
    NormalizationStatus,
    PA2Observation,
    QualifierValue,
    build_contract_record,
    build_normalized_measurement,
    build_parsed_observation,
    canonical_json,
    canonical_sha256,
    compare_records,
    default_comparability,
)
from np_core.evidence_contract.contract import (  # noqa: E402
    AssayContext,
    AssayIdentityReference,
    AssaySystemContext,
    EvidenceIdentity,
    EvidenceRecord,
    IdentityReferences,
    MeasurementIdentityReference,
    SourceProvenance,
    TargetFamily,
    TargetIdentityReference,
)
from np_core.evidence_contract import measurement as _measurement_mod  # noqa: E402
from np_core.evidence_contract import contract as _contract_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixtures (explicitly synthetic, minimal real-shaped raw payloads)
# ---------------------------------------------------------------------------


def synthetic_activity(**overrides):
    base = {
        "activity_id": 99000001,
        "activity_comment": None,
        "action_type": None,
        "assay_chembl_id": "CHEMBL_SYN_ASSAY",
        "assay_description": "Synthetic assay description only; no structured context.",
        "assay_type": "B",
        "assay_variant_accession": None,
        "assay_variant_mutation": None,
        "bao_endpoint": "BAO_0000188",
        "bao_label": "single protein format",
        "canonical_smiles": "CCO",
        "data_validity_comment": None,
        "document_chembl_id": "CHEMBL_SYN_DOC",
        "molecule_chembl_id": "CHEMBL_SYN_MOL",
        "parent_molecule_chembl_id": "CHEMBL_SYN_MOL",
        "pchembl_value": None,
        "potential_duplicate": 0,
        "record_id": 1,
        "src_id": 1,
        "standard_relation": "=",
        "standard_text_value": None,
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "10.0",
        "target_chembl_id": "CHEMBL_SYN_TARGET",
        "target_organism": "Homo sapiens",
        "target_pref_name": "Synthetic target",
        "text_value": None,
        "type": "Ki",
        "value": "10.0",
        "units": None,
        "relation": "=",
        "standard_upper_value": None,
        "upper_value": None,
        "assay_properties": [],
        "ligand_efficiency": None,
        "document_journal": "Synthetic",
        "document_year": 2026,
        "modality": None,
        "qudt_units": None,
        "uo_units": None,
        "toid": None,
        "molecule_pref_name": None,
        "target_tax_id": "9606",
        "standard_flag": 1,
        "bao_format": "BAO_0000219",
        "data_validity_description": None,
    }
    base.update(overrides)
    return base


def synthetic_record(**overrides):
    activity = synthetic_activity(**{k: v for k, v in overrides.items() if k in synthetic_activity()})
    extra = {k: v for k, v in overrides.items() if k not in synthetic_activity()}
    extra.setdefault("target_id", "T_SYN")
    extra.setdefault("target_family", "gpcr")
    return build_contract_record(activity, **extra)


# ---------------------------------------------------------------------------
# Contract integrity
# ---------------------------------------------------------------------------


class TestContractIntegrity:
    def test_record_round_trip_is_deterministic(self):
        rec = synthetic_record()
        dumped = rec.model_dump(mode="json")
        text = canonical_json(dumped)
        rec2 = EvidenceRecord.model_validate_json(text)
        assert canonical_json(rec2.model_dump(mode="json")) == text
        assert rec2.record_id == rec.record_id

    def test_contract_version_required(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["contract_version"] = "npn-evidence-contract-v0.0.1"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_record_id_is_deterministic_and_payload_bound(self):
        rec1 = synthetic_record()
        rec2 = synthetic_record()
        assert rec1.record_id == rec2.record_id
        rec3 = synthetic_record(standard_value="11.0")
        assert rec3.record_id != rec1.record_id
        assert rec1.identity_references.measurement.measurement_id != rec3.identity_references.measurement.measurement_id

    def test_raw_observation_payload_hash_must_match(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["raw_observation"]["payload"]["standard_value"] = "999.0"
        with pytest.raises(ValidationError, match="payload_sha256"):
            EvidenceRecord.model_validate(data)

    def test_parsed_observation_must_match_raw(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["parsed_observation"]["raw_standard_type"] = "Kd"
        with pytest.raises(ValidationError, match="raw_standard_type"):
            EvidenceRecord.model_validate(data)

    def test_unknown_fields_rejected(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["unexpected_field"] = 1
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_training_qualification_cannot_be_claimed(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["training_qualification"] = "TRAINING_QUALIFIED"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)
        assert rec.training_qualification == "NOT_QUALIFIED"

    def test_layer4_cannot_populate_experimental_record(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["computational_inference"] = {
            "model_id": "m", "model_version": "1", "input_record_ids": [rec.record_id],
            "score_kind": "affinity", "score": 0.5, "calibration_status": "uncalibrated",
            "provenance": {}, "record_id": "pred:1", "record_kind": "computational_prediction",
        }
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_computational_inference_is_separate_type(self):
        rec = synthetic_record()
        layer4 = ComputationalInferenceRecord(
            record_id="pred:syn-1",
            record_kind="computational_prediction",
            model_id="synthetic-model",
            model_version="0.0.1",
            input_record_ids=[rec.record_id],
            score_kind="affinity",
            score=Decimal("0.5"),
            calibration_status="uncalibrated",
            provenance={"synthetic": True},
        )
        assert layer4.training_qualification == "NOT_QUALIFIED"
        assert layer4.record_kind == "computational_prediction"
        with pytest.raises(ValidationError):
            ComputationalInferenceRecord(
                record_id="", record_kind="computational_prediction",
                model_id="m", model_version="1", input_record_ids=[rec.record_id],
                score_kind="affinity", calibration_status="uncalibrated", provenance={},
            )

    def test_validation_status_is_derived(self):
        rec = synthetic_record()
        assert rec.validation_status == "VALID_WITH_ABSTENTION"  # assay context raw text only
        data = rec.model_dump(mode="json")
        data["validation_status"] = "VALID"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)


# ---------------------------------------------------------------------------
# Measurement semantics
# ---------------------------------------------------------------------------


class TestMeasurementSemantics:
    @pytest.mark.parametrize("endpoint,expected", [
        ("Ki", MeasurementEndpoint.KI),
        ("Kd", MeasurementEndpoint.KD),
        ("IC50", MeasurementEndpoint.IC50),
        ("EC50", MeasurementEndpoint.EC50),
        ("AC50", MeasurementEndpoint.AC50),
    ])
    def test_endpoint_vocabulary_is_distinct(self, endpoint, expected):
        rec = synthetic_record(standard_type=endpoint)
        assert rec.normalized_measurement.endpoint == expected
        assert rec.normalized_measurement.semantic_class == _contract_mod._ENDPOINT_CLASS[expected]

    def test_ki_kd_ic50_ec50_are_not_interchangeable_classes(self):
        rec_ki = synthetic_record(standard_type="Ki")
        rec_ic50 = synthetic_record(standard_type="IC50")
        assert rec_ki.normalized_measurement.semantic_class != rec_ic50.normalized_measurement.semantic_class
        # Both are concentration quantities, but different semantic classes.
        assert rec_ki.normalized_measurement.normalized_unit == "nM"
        assert rec_ic50.normalized_measurement.normalized_unit == "nM"

    def test_unit_conversion_preserves_raw_and_provenance(self):
        rec = synthetic_record(standard_value="1.5", standard_units="uM")
        n = rec.normalized_measurement
        assert n.normalized_value == Decimal("1500")
        assert n.normalized_unit == "nM"
        assert rec.parsed_observation.raw_standard_value == "1.5"
        assert rec.parsed_observation.raw_standard_units == "uM"
        assert any("linear_concentration" in s.step for s in n.normalization_steps)
        assert rec.parsed_observation.numeric_parse.decimal_value == Decimal("1.5")

    def test_unknown_unit_is_quarantined_not_converted(self):
        rec = synthetic_record(standard_units="furlongs")
        n = rec.normalized_measurement
        assert n.normalization_status == NormalizationStatus.QUARANTINED
        assert n.quarantine_reason == "unconvertible_unit"
        assert n.normalized_value is None and n.normalized_unit is None
        assert AbstentionCode.UNKNOWN_UNIT in {a.code for a in rec.abstentions}

    def test_absent_relation_is_unspecified_not_exact(self):
        rec = synthetic_record(standard_relation=None, relation=None)
        n = rec.normalized_measurement
        assert n.qualifier == QualifierValue.UNSPECIFIED
        assert n.is_censored is True
        assert n.point_estimate_valid is False
        assert n.interval is None

    @pytest.mark.parametrize("relation,expected_interval", [
        ("=", ("v", "v")),
        (">", ("v", None)),
        (">=", ("v", None)),
        ("<", (None, "v")),
        ("<=", (None, "v")),
        ("~", None),
    ])
    def test_censoring_intervals(self, relation, expected_interval):
        rec = synthetic_record(standard_relation=relation)
        n = rec.normalized_measurement
        if expected_interval is None:
            assert n.interval is None
        else:
            lo, hi = expected_interval
            assert n.interval.lower == (Decimal("10") if lo == "v" else None)
            assert n.interval.upper == (Decimal("10") if hi == "v" else None)
        assert n.is_censored == (relation != "=")
        assert n.point_estimate_valid == (relation == "=")

    def test_censored_value_cannot_become_point_estimate(self):
        rec = synthetic_record(standard_relation=">", standard_value="100")
        n = rec.normalized_measurement
        assert n.is_censored and not n.point_estimate_valid
        assert n.interval.lower == Decimal("100") and n.interval.upper is None
        # Direct tamper attempt: point_estimate_valid=True on a censored measurement.
        data = rec.model_dump(mode="json")
        data["normalized_measurement"]["point_estimate_valid"] = True
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_unsupported_relation_is_quarantined(self):
        rec = synthetic_record(standard_relation=">>")
        n = rec.normalized_measurement
        assert n.normalization_status == NormalizationStatus.QUARANTINED
        assert n.quarantine_reason == "unmapped_relation"

    def test_zero_and_negative_are_invalid_measurements(self):
        for value in ("0", "-5"):
            rec = synthetic_record(standard_value=value)
            assert rec.normalized_measurement.normalization_status == NormalizationStatus.QUARANTINED
            assert rec.normalized_measurement.quarantine_reason == "non_positive_value"

    def test_text_only_record_is_preserved_and_not_numeric(self):
        rec = synthetic_record(
            standard_value=None, standard_text_value="Not active",
            standard_units=None, standard_relation=None, relation=None,
        )
        n = rec.normalized_measurement
        assert n.normalization_status == NormalizationStatus.QUARANTINED
        assert rec.parsed_observation.raw_standard_text_value == "Not active"
        assert AbstentionCode.TEXT_ONLY_OBSERVATION in {a.code for a in rec.abstentions}

    def test_missing_numeric_value_is_not_zero(self):
        rec = synthetic_record(standard_value=None, standard_units=None)
        assert rec.normalized_measurement.normalized_value is None
        assert rec.normalized_measurement.normalization_status == NormalizationStatus.QUARANTINED
        assert rec.normalized_measurement.quarantine_reason == "no_value"

    def test_log_transformed_ic50_is_linearized_with_raw_exponent_preserved(self):
        # Synthetic: raw pIC50 type with exponent 6.0 and published standard_value 1.0 uM (=1000 nM).
        rec = synthetic_record(
            standard_type="IC50", type="pIC50", standard_value="1.0",
            standard_units="uM", value="6.0", units=None, relation="=",
        )
        n = rec.normalized_measurement
        assert n.normalization_status == NormalizationStatus.NORMALIZED
        assert n.scale == MeasurementScale.LINEARIZED_CONCENTRATION_FROM_LOG
        assert n.normalized_value == Decimal("1000.0")
        assert rec.parsed_observation.log_parse.exponent == Decimal("6.0")
        assert rec.parsed_observation.raw_value == "6.0"
        assert rec.parsed_observation.raw_standard_value == "1.0"

    def test_log_transform_inconsistency_is_quarantined(self):
        rec = synthetic_record(
            standard_type="Ki", type="pKi", standard_value="1000.0",
            standard_units="nM", value="3.0", relation="=",
        )
        assert rec.normalized_measurement.normalization_status == NormalizationStatus.QUARANTINED
        assert rec.normalized_measurement.quarantine_reason == "log_transform_inconsistent"

    def test_percent_endpoint_stays_percent(self):
        rec = synthetic_record(standard_type="% inhibition", standard_units="%", standard_value="55")
        n = rec.normalized_measurement
        assert n.endpoint == MeasurementEndpoint.PERCENT_INHIBITION
        assert n.normalized_unit == "%"
        assert n.normalized_value == Decimal("55")
        assert n.scale == MeasurementScale.PERCENT_EFFECT


# ---------------------------------------------------------------------------
# pA2
# ---------------------------------------------------------------------------


class TestPA2Semantics:
    def test_pa2_is_dimensionless_schild_not_binding(self):
        rec = synthetic_record(
            standard_type="Kd", type="pA2", standard_value="328851630.88",
            standard_units="nM", value="0.483", relation="=", assay_type="F",
        )
        n = rec.normalized_measurement
        assert n.endpoint == MeasurementEndpoint.PA2
        assert n.semantic_class == MeasurementSemanticClass.FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY
        assert n.normalized_unit == "dimensionless"
        assert n.normalized_value == Decimal("0.483")
        assert n.scale == MeasurementScale.NEGATIVE_LOG10_SCHILD
        assert n.derived_concentration_nm == Decimal("328851630.88")
        assert n.pa2 is not None
        assert n.pa2.pa2_value == Decimal("0.483")
        assert n.pa2.derived_concentration_nm == Decimal("328851630.88")
        assert n.pa2.relation_direction_requires_review is False

    def test_pa2_never_gets_binding_semantic_class(self):
        rec = synthetic_record(
            standard_type="Kd", type="pA2", standard_value="328851630.88",
            standard_units="nM", value="0.483", relation="=", assay_type="F",
        )
        assert rec.normalized_measurement.semantic_class != MeasurementSemanticClass.BINDING_AFFINITY
        assert rec.normalized_measurement.endpoint != MeasurementEndpoint.KD
        # Tamper: claim a binding affinity class for pA2.
        data = rec.model_dump(mode="json")
        data["normalized_measurement"]["semantic_class"] = "binding_affinity"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_pa2_has_no_concentration_binding_interval(self):
        rec = synthetic_record(
            standard_type="Kd", type="pA2", standard_value="328851630.88",
            standard_units="nM", value="0.483", relation="=", assay_type="F",
        )
        assert rec.normalized_measurement.interval is None
        data = rec.model_dump(mode="json")
        data["normalized_measurement"]["interval"] = {
            "lower": "328851630.88", "upper": "328851630.88",
            "unit": "nM", "interpretation": "CONCENTRATION",
        }
        with pytest.raises(ValidationError, match="pA2"):
            EvidenceRecord.model_validate(data)

    def test_non_exact_pa2_is_preserved_and_flagged(self):
        rec = synthetic_record(
            standard_type="Kd", type="pA2", standard_value="100000000.0",
            standard_units="nM", value="1.0", standard_relation=">", relation=">",
            assay_type="F",
        )
        n = rec.normalized_measurement
        assert n.qualifier == QualifierValue.GREATER_THAN
        assert n.is_censored is True
        assert n.point_estimate_valid is False
        assert n.pa2.relation_direction_requires_review is True
        assert "PA2_RELATION_DIRECTION_REVIEW" in rec.review_flags
        assert AbstentionCode.PROVISIONAL_POLICY_REQUIRES_REVIEW in {a.code for a in rec.abstentions}

    def test_exact_pa2_cannot_be_flagged_for_relation_review(self):
        with pytest.raises(ValidationError):
            PA2Observation(
                pa2_value=Decimal("6.0"), derived_concentration_nm=Decimal("1000"),
                relation=QualifierValue.EXACT, relation_direction_requires_review=True,
            )


# ---------------------------------------------------------------------------
# Assay comparability
# ---------------------------------------------------------------------------


def _with_system(rec, **changes):
    data = rec.model_dump(mode="json")
    data["assay_context"]["assay_system"].update(changes)
    missing = [f for f in _contract_mod._CRITICAL_ASSAY_FIELDS
               if data["assay_context"]["assay_system"].get(f) in (None, "")]
    data["assay_context"]["assay_system"]["missing_fields"] = missing
    data["assay_context"]["assay_system"]["extraction_status"] = "STRUCTURED" if not missing else "PARTIAL"
    data["assay_context"]["metadata_status"] = "COMPLETE" if not missing else "PARTIAL"
    data["abstentions"] = [a for a in data["abstentions"] if a["code"] != "INSUFFICIENT_ASSAY_METADATA"]
    if missing:
        data["abstentions"].append({
            "code": "INSUFFICIENT_ASSAY_METADATA",
            "category": "ASSAY_CONTEXT",
            "layer": "layer_3_scientific_annotation",
            "message": "missing critical assay context fields: " + ", ".join(missing),
            "field_paths": [f"assay_context.assay_system.{name}" for name in missing],
            "blocks": ["COMPARABILITY_CLAIM", "CROSS_ASSAY_AGGREGATION"],
            "blocking": True,
            "related_reason": "PARTIAL",
        })
    data["review_flags"] = [f for f in data["review_flags"] if f != "ASSAY_CONTEXT_RAW_TEXT_ONLY"]
    if data["abstentions"] and data["conflicts"]:
        data["validation_status"] = "VALID_WITH_ABSTENTION_AND_CONFLICTS"
    elif data["abstentions"]:
        data["validation_status"] = "VALID_WITH_ABSTENTION"
    elif data["conflicts"]:
        data["validation_status"] = "VALID_WITH_UNRESOLVED_CONFLICTS"
    else:
        data["validation_status"] = "VALID"
    return EvidenceRecord.model_validate(data)


def _complete_context_record(**overrides):
    rec = synthetic_record(**overrides)
    return _with_system(
        rec,
        species="Homo sapiens",
        biological_system="recombinant cell membrane",
        receptor_construct="wild type",
        assay_format="cell membrane format",
        technique="radioligand_binding",
        readout="specific binding",
        substrate_or_ligand="[3H]-ligand",
        temperature_c=25.0,
        ph=7.4,
        incubation="60 min",
    )


class TestComparability:
    def test_single_record_has_no_intrinsic_comparability(self):
        rec = synthetic_record()
        assert rec.comparability.state == ComparabilityState.INSUFFICIENT_INFORMATION
        assert "NO_COMPARATOR_PROVIDED" in rec.comparability.reasons[0]
        assert rec.comparability.dimensions == []

    def test_no_comparability_score_field_exists(self):
        rec = synthetic_record()
        assert "score" not in rec.comparability.model_dump()

    def test_complete_identical_context_is_comparable(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        result = compare_records(left, right)
        assert result.state == ComparabilityState.COMPARABLE
        assert result.rule_version == "npn-assay-comparability-1.0.0"
        assert all(d.effect == "NONE" for d in result.dimensions)

    def test_different_endpoint_is_not_comparable(self):
        left = _complete_context_record(standard_type="Ki")
        right = _complete_context_record(activity_id=99000002, standard_type="IC50")
        result = compare_records(left, right)
        assert result.state == ComparabilityState.NOT_COMPARABLE
        assert any(d.dimension == "measurement_endpoint" and d.effect == "NOT_COMPARABLE"
                   for d in result.dimensions)

    def test_different_target_is_not_comparable(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002, target_chembl_id="CHEMBL_OTHER")
        # Also make the explicit internal target ID differ; the adapter's target_id is T_SYN.
        data = right.model_dump(mode="json")
        data["identity_references"]["target"]["target_id_internal"] = "T_OTHER"
        right = EvidenceRecord.model_validate(data)
        result = compare_records(left, right)
        assert result.state == ComparabilityState.NOT_COMPARABLE
        assert any(d.dimension == "target_identity" for d in result.dimensions)

    def test_different_species_is_not_comparable(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        right = _with_system(right, species="Rattus norvegicus")
        result = compare_records(left, right)
        assert result.state == ComparabilityState.NOT_COMPARABLE
        assert any(d.dimension == "species" and d.effect == "NOT_COMPARABLE" for d in result.dimensions)

    def test_missing_critical_dimension_is_insufficient(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        right = _with_system(right, ph=None)
        result = compare_records(left, right)
        assert result.state == ComparabilityState.INSUFFICIENT_INFORMATION
        assert any(d.dimension == "ph" and d.relation == "UNKNOWN" for d in result.dimensions)

    def test_important_dimension_mismatch_is_conditional(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        right = _with_system(right, assay_format="cell-based format")
        result = compare_records(left, right)
        assert result.state == ComparabilityState.CONDITIONALLY_COMPARABLE
        assert any(d.dimension == "assay_format" and d.effect == "CONDITIONAL" for d in result.dimensions)

    def test_provisional_identity_policy_forces_review(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        # Tautomer relation is provisional and must surface as REQUIRES_REVIEW, not COMPARABLE.
        data = right.model_dump(mode="json")
        data["identity_references"]["chemical"].update({
            "status": "RELATED", "resolution_state": "TAUTOMER_DIFFERENCE",
            "resolution_policy_version": "layer-a-identity-v3",
            "related_candidates": [{"candidate_id": "C1", "state": "TAUTOMER_DIFFERENCE"}],
            "provisional_policy_flags": ["B13_TAUTOMER_POLICY_PROVISIONAL"],
            "requires_human_review": True,
        })
        data["review_flags"] = list(set(data["review_flags"] + ["B13_TAUTOMER_POLICY_PROVISIONAL"]))
        data["abstentions"].append({
            "code": "PROVISIONAL_POLICY_REQUIRES_REVIEW", "category": "IDENTITY",
            "layer": "layer_3_scientific_annotation", "message": "provisional tautomer",
            "field_paths": [], "blocks": ["IDENTITY_EQUIVALENCE_ASSERTION"], "blocking": True,
        })
        data["abstentions"].append({
            "code": "IDENTITY_NOT_EXACT", "category": "IDENTITY",
            "layer": "layer_3_scientific_annotation", "message": "related",
            "field_paths": [], "blocks": ["EXACT_IDENTITY_ASSERTION"], "blocking": True,
        })
        data["validation_status"] = "VALID_WITH_ABSTENTION"
        right = EvidenceRecord.model_validate(data)
        result = compare_records(left, right)
        assert result.state == ComparabilityState.REQUIRES_REVIEW

    def test_free_text_only_context_blocks_comparability(self):
        left = synthetic_record()
        right = synthetic_record(activity_id=99000002)
        result = compare_records(left, right)
        assert result.state == ComparabilityState.INSUFFICIENT_INFORMATION
        assert any(d.relation == "UNKNOWN" for d in result.dimensions)

    def test_same_record_comparison_is_rejected(self):
        rec = synthetic_record()
        with pytest.raises(ValueError, match="two distinct"):
            compare_records(rec, rec)

    def test_comparability_state_is_derived_from_dimensions(self):
        left = _complete_context_record()
        right = _complete_context_record(activity_id=99000002)
        result = compare_records(left, right)
        data = result.model_dump(mode="json")
        data["state"] = "NOT_COMPARABLE"
        from np_core.evidence_contract import ComparabilityAssessment
        with pytest.raises(ValidationError):
            ComparabilityAssessment.model_validate(data)


# ---------------------------------------------------------------------------
# Provenance, conflicts and abstention
# ---------------------------------------------------------------------------


class TestProvenanceAndConflicts:
    def test_annotation_provenance_covers_layers(self):
        rec = synthetic_record()
        layers = {p.layer for p in rec.annotation_provenance}
        assert {"layer_0_raw_source", "layer_1_parsed_observation",
                "layer_2_normalized_measurement", "layer_3_scientific_annotation"} <= layers
        assert all(p.rule_version or p.origin == "SOURCE" for p in rec.annotation_provenance)

    def test_source_provenance_hash_must_match_payload(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["source_provenance"]["raw_payload_sha256"] = "0" * 64
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_candidate_endpoint_casing_conflict_is_preserved(self):
        # Synthetic G-04-shaped case: candidate carries uppercase endpoint while parser says IC50.
        row = {
            "activity_id": "99000001", "endpoint": "IC50", "value": None, "unit": None,
            "qualifier": "unspecified", "parse_status": None, "measurement_present": False,
            "disposition": "QUARANTINED_UNRESOLVED_SEMANTICS", "drop_reason": "no_value",
            "mechanism": None, "source_action_type": None, "target_family": None,
            "assay_modality": "binding", "functional_effect": None,
            "activity_comment": None, "data_validity_comment": None,
            "standard_text_value": None, "text_value": None,
        }
        rec = synthetic_record(standard_value=None, standard_units=None, candidate_row=row)
        # parser endpoint is IC50; candidate endpoint 'IC50' differs from canonical 'ic50'.
        assert any(c.dimension == "ENDPOINT_VOCABULARY" for c in rec.conflicts)
        assert "G04_ENDPOINT_VOCABULARY_CONFLICT" in rec.review_flags
        conflict = [c for c in rec.conflicts if c.dimension == "ENDPOINT_VOCABULARY"][0]
        assert conflict.status == "PRESERVED_UNRESOLVED"
        assert len(conflict.values) == 3

    def test_candidate_pa2_representation_conflict_is_preserved(self):
        row = {
            "activity_id": "99000001", "endpoint": "pa2", "value": 328851630.88,
            "unit": "nM", "qualifier": "=", "parse_status": "ok_log_molar",
            "measurement_present": True, "disposition": "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW",
            "drop_reason": None, "mechanism": "unknown", "source_action_type": None,
            "target_family": "gpcr", "assay_modality": "functional",
            "functional_effect": None, "activity_comment": None,
            "data_validity_comment": None, "standard_text_value": None, "text_value": None,
        }
        rec = synthetic_record(
            standard_type="Kd", type="pA2", standard_value="328851630.88",
            standard_units="nM", value="0.483", relation="=", assay_type="F",
            candidate_row=row,
        )
        assert any(c.dimension == "PA2_REPRESENTATION" for c in rec.conflicts)
        # The contract's own pA2 is still dimensionless; the candidate nM value is a conflict value.
        assert rec.normalized_measurement.normalized_unit == "dimensionless"
        conflict = [c for c in rec.conflicts if c.dimension == "PA2_REPRESENTATION"][0]
        sources = {v.source for v in conflict.values}
        assert {"frozen_cache_raw", "contract_normalized", "candidate_20261219"} <= sources

    def test_candidate_text_loss_conflict_is_preserved(self):
        row = {
            "activity_id": "99000001", "endpoint": "ki", "value": None, "unit": None,
            "qualifier": "unspecified", "parse_status": None, "measurement_present": False,
            "disposition": "QUARANTINED_UNRESOLVED_SEMANTICS", "drop_reason": "no_value",
            "mechanism": None, "source_action_type": None, "target_family": None,
            "assay_modality": "binding", "functional_effect": None,
            "activity_comment": None, "data_validity_comment": None,
            "standard_text_value": None, "text_value": None,
        }
        rec = synthetic_record(
            standard_value=None, standard_text_value="Not active",
            standard_units=None, standard_relation=None, relation=None, candidate_row=row,
        )
        assert any(c.dimension == "TEXT_FIELD_PROJECTION_LOSS" for c in rec.conflicts)
        assert rec.parsed_observation.raw_standard_text_value == "Not active"

    def test_candidate_activity_comment_loss_conflict_is_preserved(self):
        row = {
            "activity_id": "99000001", "endpoint": "ki", "value": 10.0, "unit": "nM",
            "qualifier": "=", "parse_status": "ok_linear", "measurement_present": True,
            "disposition": "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW", "drop_reason": None,
            "mechanism": "unknown", "source_action_type": None, "target_family": "gpcr",
            "assay_modality": "binding", "functional_effect": None,
            "activity_comment": None, "data_validity_comment": None,
            "standard_text_value": None, "text_value": None,
        }
        rec = synthetic_record(activity_comment="NA", candidate_row=row)
        assert any(c.dimension == "ACTIVITY_COMMENT_PROJECTION_LOSS" for c in rec.conflicts)
        assert rec.parsed_observation.raw_activity_comment == "NA"

    def test_candidate_cannot_overwrite_measurement_value(self):
        row = {
            "activity_id": "99000001", "endpoint": "ki", "value": 999.0, "unit": "nM",
            "qualifier": "=", "parse_status": "ok_linear", "measurement_present": True,
            "disposition": "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW", "drop_reason": None,
            "mechanism": "unknown", "source_action_type": None, "target_family": "gpcr",
            "assay_modality": "binding", "functional_effect": None,
            "activity_comment": None, "data_validity_comment": None,
            "standard_text_value": None, "text_value": None,
        }
        rec = synthetic_record(candidate_row=row)
        assert rec.normalized_measurement.normalized_value == Decimal("10")
        assert any(c.dimension == "MEASUREMENT_VALUE" for c in rec.conflicts)

    def test_conflict_requires_at_least_two_values(self):
        from np_core.evidence_contract import EvidenceConflict
        with pytest.raises(ValidationError):
            EvidenceConflict(
                conflict_id="cf:x", dimension="D", layer="L",
                values=[{"source": "s", "field": "f", "value": 1}], note="n",
            )


# ---------------------------------------------------------------------------
# Abstention taxonomy
# ---------------------------------------------------------------------------


class TestAbstention:
    def test_all_parser_drop_reasons_map_to_structured_codes(self):
        reasons = {
            "unmapped_type", "no_value", "unconvertible_unit", "percent_unit",
            "unmapped_relation", "non_positive_value", "implausible_magnitude",
            "log_transform_inconsistent", "no_smiles", "unparseable_structure",
        }
        assert reasons <= set(ABSTENTION_CODE_BY_DROP_REASON)
        for reason in reasons:
            assert isinstance(ABSTENTION_CODE_BY_DROP_REASON[reason], AbstentionCode)

    def test_abstention_taxonomy_is_versioned(self):
        rec = synthetic_record()
        assert rec.abstentions
        for a in rec.abstentions:
            assert a.code.value
            assert a.category in {"MEASUREMENT", "IDENTITY", "ASSAY_CONTEXT", "PROVENANCE", "COMPARABILITY", "CONTRACT"}
            assert a.layer
            assert a.message
            if a.blocking:
                assert a.blocks

    def test_quarantined_record_requires_structured_abstention(self):
        rec = synthetic_record(standard_units="furlongs")
        data = rec.model_dump(mode="json")
        data["abstentions"] = [a for a in data["abstentions"] if a["code"] != "UNKNOWN_UNIT"]
        data["validation_status"] = "VALID_WITH_ABSTENTION"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_blocking_abstention_must_state_what_it_blocks(self):
        from np_core.evidence_contract import Abstention
        with pytest.raises(ValidationError):
            Abstention(
                code=AbstentionCode.PARSE_FAILURE, category="MEASUREMENT",
                layer="layer_2", message="m", blocking=True, blocks=[],
            )

    def test_parse_failure_identity_requires_parse_failure_abstention(self):
        resolution = {"state": "PARSE_FAILED", "abstained": True, "abstention_reason": "bad"}
        rec = synthetic_record(identity_resolution=resolution)
        assert AbstentionCode.PARSE_FAILURE in {a.code for a in rec.abstentions}
        assert rec.identity_references.chemical.status == IdentityStatus.UNRESOLVED


# ---------------------------------------------------------------------------
# Identity propagation
# ---------------------------------------------------------------------------


class TestIdentityPropagation:
    def test_no_resolution_is_source_molecule_id_only_not_exact(self):
        rec = synthetic_record()
        chem = rec.identity_references.chemical
        assert chem.status == IdentityStatus.SOURCE_MOLECULE_ID_ONLY
        assert chem.resolution_state == "SOURCE_MOLECULE_RECORD"
        assert chem.exact_molecule_ids == []
        assert rec.identity_references.measurement.source_record_id == "99000001"

    def test_exact_identity_requires_exact_ids(self):
        resolution = {
            "state": "EXACT_IDENTITY", "exact_molecule_ids": ["CHEMBL_SYN_MOL"],
            "related_candidates": [],
        }
        rec = synthetic_record(identity_resolution=resolution)
        chem = rec.identity_references.chemical
        assert chem.status == IdentityStatus.EXACT_STRUCTURE_IDENTITY
        assert chem.exact_molecule_ids == ["CHEMBL_SYN_MOL"]
        data = rec.model_dump(mode="json")
        data["identity_references"]["chemical"]["exact_molecule_ids"] = []
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_related_is_never_exact(self):
        resolution = {
            "state": "STEREOISOMER_DIFFERENCE",
            "exact_molecule_ids": ["CHEMBL_SYN_MOL"],
            "related_candidates": [{"candidate_id": "CHEMBL_SYN_MOL", "state": "STEREOISOMER_DIFFERENCE"}],
        }
        with pytest.raises(ValidationError):
            synthetic_record(identity_resolution=resolution)

    def test_ambiguous_identity_propagates_abstention(self):
        resolution = {
            "state": "AMBIGUOUS_IDENTITY", "exact_molecule_ids": [],
            "related_candidates": [
                {"candidate_id": "C1", "state": "STEREOISOMER_DIFFERENCE"},
                {"candidate_id": "C2", "state": "CONSTITUTION_ONLY_MATCH"},
            ],
        }
        rec = synthetic_record(identity_resolution=resolution)
        assert rec.identity_references.chemical.status == IdentityStatus.AMBIGUOUS
        assert AbstentionCode.AMBIGUOUS_IDENTITY in {a.code for a in rec.abstentions}

    def test_tautomer_requires_provisional_policy_flag(self):
        resolution = {
            "state": "TAUTOMER_DIFFERENCE",
            "related_candidates": [{"candidate_id": "C1", "state": "TAUTOMER_DIFFERENCE"}],
        }
        rec = synthetic_record(identity_resolution=resolution)
        assert "B13_TAUTOMER_POLICY_PROVISIONAL" in rec.identity_references.chemical.provisional_policy_flags
        assert "B13_TAUTOMER_POLICY_PROVISIONAL" in rec.review_flags

    def test_multi_fragment_structure_requires_g08_provisional_flag(self):
        rec = synthetic_record(canonical_smiles="CCO.Cl")
        chem = rec.identity_references.chemical
        assert "B18_MIXTURE_POLICY_G08_PROVISIONAL" in chem.provisional_policy_flags
        assert chem.requires_human_review is True
        assert "B18_MIXTURE_POLICY_G08_PROVISIONAL" in rec.review_flags

    def test_source_conflict_preserves_variants_and_abstains(self):
        resolution = {
            "state": "SOURCE_STRUCTURE_CONFLICT", "exact_molecule_ids": [],
            "source_structure_variants": ["CCO", "CCC"],
            "related_candidates": [],
        }
        rec = synthetic_record(identity_resolution=resolution)
        chem = rec.identity_references.chemical
        assert chem.status == IdentityStatus.SOURCE_CONFLICT
        assert chem.source_structure_variants == ["CCO", "CCC"]
        assert AbstentionCode.CONFLICTING_EVIDENCE in {a.code for a in rec.abstentions}

    def test_isotope_flag_is_provisional_not_adjudicated(self):
        rec = synthetic_record(canonical_smiles="[13CH3]CO")
        assert "B14_ISOTOPE_POLICY_PROVISIONAL" in rec.identity_references.chemical.provisional_policy_flags


# ---------------------------------------------------------------------------
# Annotation semantics (reuse of Phase 3.9.1 rules)
# ---------------------------------------------------------------------------


class TestAnnotationSemantics:
    def test_binding_assay_with_agonist_action_is_annotation_only(self):
        rec = synthetic_record(action_type={"action_type": "AGONIST"}, assay_type="B", standard_type="Ki")
        ann = rec.scientific_annotation
        assert ann.mechanism_scope == MechanismScope.SOURCE_ACTION_ANNOTATION_ONLY
        assert ann.functional_effect is None
        assert ann.functional_effect_record_eligible is False
        assert ann.source_action_type == "AGONIST"

    def test_functional_agonist_is_supported(self):
        rec = synthetic_record(action_type={"action_type": "AGONIST"}, assay_type="F", standard_type="EC50")
        ann = rec.scientific_annotation
        assert ann.mechanism_scope == MechanismScope.FUNCTIONAL_EFFECT_SUPPORTED
        assert ann.functional_effect.value == "agonist"
        assert ann.mechanism == MechanismValue.AGONIST
        assert ann.functional_effect_record_eligible is True

    def test_functional_without_action_is_unknown(self):
        rec = synthetic_record(action_type=None, assay_type="F", standard_type="EC50")
        ann = rec.scientific_annotation
        assert ann.mechanism_scope == MechanismScope.FUNCTIONAL_EFFECT_UNKNOWN
        assert ann.functional_effect.value == "unknown"
        assert ann.mechanism == MechanismValue.UNKNOWN
        assert ann.functional_effect_record_eligible is False

    def test_enzyme_inhibitor_is_enzyme_not_receptor_antagonist(self):
        rec = synthetic_record(
            action_type={"action_type": "INHIBITOR"}, assay_type="F", standard_type="IC50",
            target_family="enzyme",
        )
        ann = rec.scientific_annotation
        assert ann.mechanism == MechanismValue.ENZYME_INHIBITOR
        assert ann.mechanism_scope == MechanismScope.FUNCTIONAL_EFFECT_SUPPORTED

    def test_quarantined_measurement_cannot_acquire_mechanism(self):
        rec = synthetic_record(
            action_type={"action_type": "AGONIST"}, assay_type="F",
            standard_type="EC50", standard_units="furlongs",
        )
        assert rec.normalized_measurement.normalization_status == NormalizationStatus.QUARANTINED
        assert rec.scientific_annotation.mechanism == MechanismValue.UNKNOWN
        assert rec.scientific_annotation.annotation_status == "NOT_ASSESSED_QUARANTINED"

    def test_scope_tamper_is_rejected(self):
        rec = synthetic_record(action_type={"action_type": "AGONIST"}, assay_type="B", standard_type="Ki")
        data = rec.model_dump(mode="json")
        data["scientific_annotation"]["mechanism_scope"] = "functional_effect_supported"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)


# ---------------------------------------------------------------------------
# Assay context
# ---------------------------------------------------------------------------


class TestAssayContext:
    def test_target_organism_is_not_assay_species(self):
        rec = synthetic_record()
        ctx = rec.assay_context
        assert ctx.target_organism_declared == "Homo sapiens"
        assert ctx.assay_system.species is None
        assert ctx.assay_system.extraction_status == "RAW_TEXT_ONLY"
        assert "species" in ctx.assay_system.missing_fields

    def test_free_text_is_not_parsed_into_species(self):
        rec = synthetic_record(
            assay_description="Antagonist activity at rat GPR55 expressed in CHO cells",
            target_organism="Homo sapiens",
        )
        assert rec.assay_context.assay_system.species is None
        assert rec.assay_context.assay_description_raw.startswith("Antagonist activity")

    def test_missing_fields_must_match(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["assay_context"]["assay_system"]["missing_fields"] = []
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)

    def test_metadata_status_must_match(self):
        rec = synthetic_record()
        data = rec.model_dump(mode="json")
        data["assay_context"]["metadata_status"] = "COMPLETE"
        with pytest.raises(ValidationError):
            EvidenceRecord.model_validate(data)


# ---------------------------------------------------------------------------
# Real fixture-backed cases (Phase 3.9.2 fixtures; no full frozen assets needed)
# ---------------------------------------------------------------------------


FIXTURE_DIR = ROOT / "services" / "np-core" / "tests" / "fixtures" / "layer_a"


def _fixture_records():
    from tests import layer_a_fixtures as fx  # type: ignore
    return fx.fixture_records()


def _fixture_candidate_rows():
    import pandas as pd
    frame = pd.read_parquet(FIXTURE_DIR / "candidate_subset.parquet")
    return {str(row["activity_id"]): row for row in frame.to_dict("records")}


class TestFixtureBacked:
    def test_exported_json_schema_matches_models(self):
        schema_path = ROOT / "schemas" / "evidence-contract-v1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        assert schema["contract_version"] == CONTRACT_VERSION
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        record_schema = EvidenceRecord.model_json_schema()
        assert schema["$defs"]["EvidenceRecord"] == record_schema
        assert schema["$defs"]["ComputationalInferenceRecord"] == ComputationalInferenceRecord.model_json_schema()
        assert record_schema.get("additionalProperties") is False
        for required in ("record_id", "validation_status", "source_provenance", "raw_observation",
                         "parsed_observation", "normalized_measurement", "assay_context",
                         "scientific_annotation", "identity_references", "comparability",
                         "annotation_provenance"):
            assert required in record_schema["required"]
        assert set(schema["oneOf"][0].values()) == {"#/$defs/EvidenceRecord"}
        assert set(schema["oneOf"][1].values()) == {"#/$defs/ComputationalInferenceRecord"}
        # Every enum in the schema is closed (no free-form enum missing).
        text = json.dumps(schema)
        for token in ("functional_antagonist_schild_potency", "binding_observation",
                      "NOT_QUALIFIED", "INSUFFICIENT_INFORMATION"):
            assert token in text

    def test_all_fixture_records_build_and_round_trip(self):
        import warnings
        rows = _fixture_candidate_rows()
        records = _fixture_records()
        built = 0
        for activity in records:
            aid = str(activity["activity_id"])
            row = rows.get(aid)
            rec = build_contract_record(
                activity,
                candidate_row=row,
                target_id=activity.get("target_chembl_id"),
                target_family="gpcr",
            )
            text = canonical_json(rec.model_dump(mode="json"))
            EvidenceRecord.model_validate_json(text)
            built += 1
        assert built == len(records) == 1112

    def test_fixture_pa2_record_is_dimensionless_and_conflict_preserved(self):
        rows = _fixture_candidate_rows()
        pa2_records = [a for a in _fixture_records() if str(a.get("type") or "").lower() == "pa2"]
        assert pa2_records
        activity = pa2_records[0]
        rec = build_contract_record(
            activity, candidate_row=rows.get(str(activity["activity_id"])),
            target_id=activity.get("target_chembl_id"), target_family="gpcr",
        )
        n = rec.normalized_measurement
        assert n.endpoint == MeasurementEndpoint.PA2
        assert n.normalized_unit == "dimensionless"
        assert n.pa2 is not None
        assert n.semantic_class == MeasurementSemanticClass.FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY
        assert any(c.dimension == "PA2_REPRESENTATION" for c in rec.conflicts)

    def test_fixture_text_only_record_is_preserved(self):
        rows = _fixture_candidate_rows()
        text_only = [
            a for a in _fixture_records()
            if (a.get("standard_text_value") or a.get("text_value"))
            and a.get("standard_value") in (None, "")
        ]
        assert text_only
        activity = text_only[0]
        rec = build_contract_record(
            activity, candidate_row=rows.get(str(activity["activity_id"])),
            target_id=activity.get("target_chembl_id"), target_family="gpcr",
        )
        assert rec.normalized_measurement.normalization_status == NormalizationStatus.QUARANTINED
        assert AbstentionCode.TEXT_ONLY_OBSERVATION in {a.code for a in rec.abstentions}
        assert any(c.dimension == "TEXT_FIELD_PROJECTION_LOSS" for c in rec.conflicts)

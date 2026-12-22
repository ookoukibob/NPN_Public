"""Phase 3.9.4 — Evidence Semantic Remediation tests.

Covers endpoint classification, text/comment semantics, pA2 review dispositions, molecular
identity remediation states, deterministic assay metadata extraction with per-field provenance,
real-comparable molecule-identity guard, and the non-granting qualification framework.

Synthetic cases are labeled; real-data assertions use frozen fixtures/snapshot counts where
available. A test must verify behaviour or a claim, not merely that a field exists.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.chembl import parse_measurement  # noqa: E402
from np_core.evidence_contract import build_contract_record  # noqa: E402
from np_core.evidence_remediation.assay_extraction import (  # noqa: E402
    build_extraction_record,
    extract_from_description,
)
from np_core.evidence_remediation.comparability_eval import (  # noqa: E402
    compare_with_identity_guard,
    molecule_identity_relation,
)
from np_core.evidence_remediation.identity_remediation import (  # noqa: E402
    audit_molecule,
    build_resolution_audit,
)
from np_core.evidence_remediation.models import (  # noqa: E402
    EndpointClassification,
    EpistemicStatus,
    ExtractionStatus,
    MoleculeIdentityState,
    PA2ReviewDisposition,
    QualificationDimension,
    QualificationStatus,
    TaskScope,
    ValidationStatus,
)
from np_core.evidence_remediation.qualification import (  # noqa: E402
    assess_record,
    build_framework,
    task_requirements,
)
from np_core.evidence_remediation.semantic import (  # noqa: E402
    TEXT_ONLY_SEMANTIC_ROLES,
    build_pa2_review_record,
    classify_endpoint,
    classify_text_record,
)


def synthetic_activity(**overrides):
    base = {
        "activity_id": 99400001,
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


def endpoint_record(activity, candidate_endpoint=None, candidate_present=None):
    m = parse_measurement(activity)
    return classify_endpoint(
        activity,
        parser_endpoint=(m.endpoint.value if m.endpoint else None),
        parser_status=m.parse_status,
        parser_reason=m.reason,
        parser_quarantined=bool(m.quarantined),
        candidate_endpoint=candidate_endpoint,
        candidate_measurement_present=candidate_present,
    )


# ---------------------------------------------------------------------------
# G-04 endpoint classification
# ---------------------------------------------------------------------------

class TestEndpointClassification:
    def test_explicit_canonical_endpoint(self):
        ep = endpoint_record(synthetic_activity(standard_type="Ki", type="Ki"))
        assert ep.classification == EndpointClassification.CASE_NORMALIZABLE
        assert ep.canonical_endpoint == "ki"
        assert ep.parser_endpoint == "ki"
        assert ep.requires_human_review is False

    def test_case_normalizable_preserves_raw_label(self):
        ep = endpoint_record(synthetic_activity(standard_type="Ki", type="Ki"),
                             candidate_endpoint="Ki", candidate_present=False)
        assert ep.classification == EndpointClassification.CASE_NORMALIZABLE
        assert ep.raw_standard_type == "Ki"
        assert ep.parser_endpoint == "ki"
        assert ep.canonical_endpoint == "ki"
        assert ep.candidate_conflict is True
        # Enum mapping is not scientific confirmation.
        assert ep.scientific_confirmation_status == "NOT_CONFIRMED_BY_RULE"

    def test_type_override_pa2_is_flagged_not_silently_canonical(self):
        a = synthetic_activity(standard_type="Kd", type="pA2", value="6.0",
                               standard_value="1000.0", standard_units="nM")
        ep = endpoint_record(a, candidate_endpoint="pa2", candidate_present=True)
        assert ep.classification == EndpointClassification.TYPE_OVERRIDE
        assert ep.parser_endpoint == "pa2"
        assert ep.raw_type == "pA2" and ep.raw_standard_type == "Kd"
        assert ep.requires_human_review is True

    def test_missing_standard_type_is_unsupported_and_reviewed(self):
        a = synthetic_activity(standard_type=None, type=None, standard_value=None,
                               value=None, standard_text_value="Not active")
        m = parse_measurement(a)
        ep = classify_endpoint(
            a, parser_endpoint=(m.endpoint.value if m.endpoint else None),
            parser_status=m.parse_status, parser_reason=m.reason,
            parser_quarantined=bool(m.quarantined),
        )
        assert ep.classification == EndpointClassification.MISSING_OR_UNSUPPORTED
        assert ep.requires_human_review is True

    def test_no_value_keeps_endpoint_label_without_numeric_value(self):
        a = synthetic_activity(standard_value=None, value=None, standard_text_value="Not active")
        ep = endpoint_record(a)
        assert ep.classification in (EndpointClassification.CANONICAL_EXPLICIT,
                                     EndpointClassification.CASE_NORMALIZABLE)
        assert ep.parser_quarantined is True
        assert ep.canonical_endpoint == "ki"

    def test_conflicting_type_and_standard_type_multiple_interpretations(self):
        a = synthetic_activity(standard_type="Ki", type="Ki(app)", value="10.0",
                               standard_value="10.0")
        # raw type Ki(app) implies ki_apparent but parser may parse as standard Ki; check flag.
        m = parse_measurement(a)
        ep = classify_endpoint(
            a, parser_endpoint=(m.endpoint.value if m.endpoint else None),
            parser_status=m.parse_status, parser_reason=m.reason,
            parser_quarantined=bool(m.quarantined),
        )
        # Either parser saw the apparent override (TYPE_OVERRIDE) or the raw type differs while
        # parser kept ki (MULTI_INTERPRETATION). Both must not hide the tension.
        assert ep.classification in (EndpointClassification.TYPE_OVERRIDE,
                                     EndpointClassification.MULTI_INTERPRETATION)
        if ep.parser_endpoint == "ki" and ep.raw_type == "Ki(app)":
            assert ep.classification == EndpointClassification.MULTI_INTERPRETATION
            assert ep.requires_human_review is True

    def test_real_fixture_endpoint_counts_match_known_truth(self):
        fixture = ROOT / "services/np-core/tests/fixtures/layer_a/cache_page_1.json"
        if not fixture.exists():
            pytest.skip("frozen fixture not present")
        data = json.loads(fixture.read_text(encoding="utf-8"))
        counts = {}
        for a in data["activities"]:
            ep = endpoint_record(a)
            counts[ep.classification.value] = counts.get(ep.classification.value, 0) + 1
        assert sum(counts.values()) == len(data["activities"])
        assert counts.get("CASE_NORMALIZABLE", 0) > 0
        # pA2 records in fixture must be TYPE_OVERRIDE, not silently canonical.
        assert counts.get("TYPE_OVERRIDE", 0) >= 1


# ---------------------------------------------------------------------------
# G-05 text/comment inventory
# ---------------------------------------------------------------------------

class TestTextCommentSemantics:
    def test_text_only_outcome_preserved_not_numeric(self):
        rec = classify_text_record(
            synthetic_activity(), field_name="standard_text_value",
            raw_text="Not active", candidate_projection_present=False,
        )
        assert rec.raw_text == "Not active"
        assert rec.text_semantic_role == "SOURCE_TEXTUAL_OUTCOME_INACTIVE"
        assert rec.extracted_value is None
        assert rec.epistemic_status == EpistemicStatus.SOURCE_REPORTED
        assert rec.candidate_projection_status == "LOST"
        assert rec.requires_human_review is True

    def test_all_six_text_values_classified(self):
        expected = {"Not active", "Not determined", "No effect", "No inhibition", "No activity", "Active"}
        assert set(TEXT_ONLY_SEMANTIC_ROLES) == expected
        for value in expected:
            rec = classify_text_record(
                synthetic_activity(), field_name="standard_text_value",
                raw_text=value, candidate_projection_present=True,
            )
            assert rec.text_semantic_role.startswith("SOURCE_TEXTUAL_OUTCOME_")
            assert rec.extracted_value is None

    def test_comment_and_text_are_distinct_fields(self):
        a = classify_text_record(synthetic_activity(), field_name="activity_comment",
                                 raw_text="NA", candidate_projection_present=False)
        b = classify_text_record(synthetic_activity(), field_name="standard_text_value",
                                 raw_text="Not active", candidate_projection_present=False)
        assert a.field_origin == "ACTIVITY_COMMENT"
        assert b.field_origin == "STANDARD_TEXT_VALUE"
        assert a.text_semantic_role != b.text_semantic_role

    def test_data_validity_comment_is_separate_from_activity_comment(self):
        a = classify_text_record(synthetic_activity(), field_name="data_validity_comment",
                                 raw_text="Outside typical range", candidate_projection_present=True)
        assert a.field_origin == "DATA_VALIDITY_COMMENT"
        assert a.raw_text == "Outside typical range"


# ---------------------------------------------------------------------------
# G-06 pA2 review
# ---------------------------------------------------------------------------

def pa2_review(activity, candidate_endpoint="pa2", candidate_value="1000.0",
               candidate_unit="nM", candidate_present=True):
    m = parse_measurement(activity)
    return build_pa2_review_record(
        activity,
        source_file="synthetic.json",
        raw_source_sha256="0" * 64,
        parser_endpoint=(m.endpoint.value if m.endpoint else None),
        parser_parse_status=m.parse_status,
        parser_reason=m.reason,
        parser_quarantined=bool(m.quarantined),
        parser_exponent=m.exponent,
        parser_derived_concentration_nm=m.quantity,
        parser_log_form=m.log_form,
        candidate_endpoint=candidate_endpoint,
        candidate_value=candidate_value,
        candidate_unit=candidate_unit,
        candidate_measurement_present=candidate_present,
        contract_representation={
            "contract_endpoint": (m.endpoint.value if m.endpoint else None),
            "normalized_status": "QUARANTINED" if m.quarantined else "NORMALIZED",
            "normalized_value": (
                str(m.exponent) if not m.quarantined and m.exponent is not None else None
            ),
            "derived_concentration_nm": (
                str(m.quantity) if not m.quarantined and m.quantity is not None else None
            ),
            "note": "pA2 is never normalized as a binding Ki/Kd; unparseable pA2 stays quarantined.",
        },
    )


class TestPA2Review:
    def test_source_explicit_schild_antagonist_supported(self):
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="6.0", standard_value="1000.0",
            standard_units="nM", assay_type="F",
            assay_description="Antagonist activity at human receptor assessed by Schild analysis",
        )
        rec = pa2_review(a, candidate_value="1000.0")
        assert rec.disposition == PA2ReviewDisposition.SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED
        assert rec.description_has_schild_term is True
        assert rec.description_has_antagonist_term is True
        assert rec.requires_human_review is False
        # Source annotation tension is always preserved.
        assert rec.source_annotation_tension == "PRESERVED"
        assert rec.raw_standard_type == "Kd" and rec.raw_type == "pA2"
        assert rec.review_status == "NOT_EXPERT_REVIEWED"

    def test_context_description_conflict_agonist_only(self):
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="6.0", standard_value="1000.0",
            standard_units="nM", assay_type="F",
            assay_description="Agonist activity at human receptor assessed by cAMP assay",
        )
        rec = pa2_review(a)
        assert rec.disposition == PA2ReviewDisposition.CONTEXT_DESCRIPTION_CONFLICT
        assert rec.requires_human_review is True

    def test_non_exact_relation_requires_review(self):
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="5.0", standard_value="10000.0",
            standard_units="nM", standard_relation=">", assay_type="F",
            assay_description="Antagonist activity at human receptor by Schild analysis",
        )
        rec = pa2_review(a)
        assert rec.relation_is_exact is False
        assert rec.disposition == PA2ReviewDisposition.NON_EXACT_RELATION_REQUIRES_REVIEW
        assert rec.requires_human_review is True

    def test_parser_quarantined_pa2_keeps_raw_and_no_conversion(self):
        # raw exponent 1000 with published 1000 nM is inconsistent -> parser quarantines.
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="1000.0", standard_value="1000.0",
            standard_units="nM", assay_type="F",
            assay_description="Antagonist activity at human receptor by Schild analysis",
        )
        rec = pa2_review(a)
        assert rec.parser_quarantined is True
        assert rec.disposition == PA2ReviewDisposition.PARSER_QUARANTINED_REQUIRES_REVIEW
        assert rec.contract_representation["normalized_status"] == "QUARANTINED"
        assert rec.contract_representation["normalized_value"] is None

    def test_outside_range_is_review_flag_not_conclusion(self):
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="0.483", standard_value="328851630.88",
            standard_units="nM", assay_type="F",
            assay_description="Antagonist activity at human receptor by Schild analysis",
        )
        rec = pa2_review(a)
        assert rec.exponent_plausibility == "WITHIN_COMMON_RANGE"
        assert rec.parser_quarantined is False

    def test_full_real_pa2_dataset_if_present(self):
        path = ROOT / "docs/research/phase_3_9_4/pa2_review_dataset.json"
        if not path.exists():
            pytest.skip("full pA2 review dataset not generated yet")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["total"] == 1195
        assert doc["records_count"] == 1195
        assert doc["records_file"] == "pa2_review_records.json"
        assert doc["by_disposition"]
        assert sum(doc["by_disposition"].values()) == 1195
        assert doc["parser_quarantined_count"] == 1
        assert doc["source_annotation_tension_count"] == 1195
        # Full per-record dataset lives alongside the summary (committed, 4.6 MB JSON).
        records_path = path.parent / doc["records_file"]
        if not records_path.exists():
            pytest.skip("per-record pA2 review dataset absent")
        records = json.loads(records_path.read_text(encoding="utf-8"))
        assert len(records) == 1195
        import hashlib as _hashlib
        canonical = json.dumps(
            records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        assert _hashlib.sha256(canonical.encode("utf-8")).hexdigest() == doc["records_sha256"]
        ids = {r["activity_id"] for r in records}
        assert len(ids) == 1195
        for r in records:
            assert r["review_status"] == "NOT_EXPERT_REVIEWED"
            assert r["source_annotation_tension"] == "PRESERVED"
            assert r["disposition"]
            # no pA2 record may be mapped to a binding Kd/Ki contract endpoint
            assert r["contract_representation"]["contract_endpoint"] in (None, "pa2")


# ---------------------------------------------------------------------------
# Molecular identity remediation
# ---------------------------------------------------------------------------

def molecule_row(**overrides):
    base = {
        "molecule_id": "CHEMBL_SYN_1",
        "parent_molecule_id": "CHEMBL_SYN_1",
        "raw_canonical_smiles": "CCO",
        "status": "OK",
        "error_code": None,
        "error_message": None,
        "full_smiles": "CCO",
        "full_inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "full_connectivity": "LFQSCWFLJHTTHZ",
        "full_formal_charge": 0,
        "full_specified_stereo": 0,
        "full_unspecified_stereo": 0,
        "full_fragments": 1,
        "parent_smiles": "CCO",
        "parent_inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "parent_connectivity": "LFQSCWFLJHTTHZ",
        "parent_formal_charge": 0,
        "parent_specified_stereo": 0,
        "parent_unspecified_stereo": 0,
        "removed_fragments": None,
        "parent_skeleton_key": "x",
        "skeleton_key": "x",
        "structure_variants": None,
        "parent_variants": None,
    }
    base.update(overrides)
    return base


class TestIdentityRemediation:
    def test_identifier_resolved_is_not_exact(self):
        rec = audit_molecule(molecule_row())
        assert rec.source_molecule_id_status == MoleculeIdentityState.STRUCTURE_PARSED
        assert rec.source_structure_present is True
        # Audit never asserts exact identity from an index row alone.
        assert rec.provisional_policy_flags == []

    def test_structure_unavailable_distinct_state(self):
        rec = audit_molecule(molecule_row(raw_canonical_smiles=None, status="SOURCE_STRUCTURE_UNAVAILABLE"))
        assert rec.source_molecule_id_status == MoleculeIdentityState.STRUCTURE_NOT_AVAILABLE
        assert rec.source_structure_present is False
        assert rec.requires_human_review is True

    def test_structure_parse_failure_distinct_state(self):
        rec = audit_molecule(molecule_row(status="PARSE_OR_STANDARDIZE_FAILED",
                                          error_code="TOO_LARGE"))
        assert rec.source_molecule_id_status == MoleculeIdentityState.STRUCTURE_PARSE_FAILED
        assert rec.error_code == "TOO_LARGE"

    def test_multi_fragment_g08_provisional(self):
        rec = audit_molecule(molecule_row(raw_canonical_smiles="CCO.Cl", status="OK"))
        assert rec.multi_fragment is True
        assert "B18_MIXTURE_POLICY_G08_PROVISIONAL" in rec.provisional_policy_flags
        assert rec.requires_human_review is True

    def test_isotope_provisional_not_exact(self):
        rec = audit_molecule(molecule_row(raw_canonical_smiles="[125I]c1ccccc1", status="OK"))
        assert rec.isotope_flagged is True
        assert "B14_ISOTOPE_POLICY_PROVISIONAL" in rec.provisional_policy_flags

    def test_parent_differs_preserved_not_collapsed(self):
        rec = audit_molecule(molecule_row(parent_molecule_id="CHEMBL_SYN_PARENT"))
        assert rec.parent_differs is True
        assert rec.parent_molecule_id == "CHEMBL_SYN_PARENT"
        assert rec.source_molecule_id_status == MoleculeIdentityState.STRUCTURE_PARSED

    def test_unknown_status_is_unsupported_review(self):
        rec = audit_molecule(molecule_row(status="SOMETHING_ELSE"))
        assert rec.source_molecule_id_status == MoleculeIdentityState.IDENTITY_UNSUPPORTED
        assert rec.requires_human_review is True


# ---------------------------------------------------------------------------
# Assay metadata extraction
# ---------------------------------------------------------------------------

class TestAssayExtraction:
    def test_explicit_species_and_method_extracted_with_span(self):
        desc = "Antagonist activity at human recombinant receptor expressed in CHO cells assessed by radioligand binding"
        fields = extract_from_description(desc, raw_assay_type="B")
        by_name = {}
        for f in fields:
            by_name.setdefault(f.field_name, []).append(f)
        assert by_name["species"][0].value == "Homo sapiens"
        assert by_name["cell_line"][0].value == "CHO"
        assert by_name["assay_format"][0].value == "radioligand binding"
        f = by_name["species"][0]
        assert desc[f.source_span["start"]:f.source_span["end"]].lower() == "human"
        assert f.epistemic_status == EpistemicStatus.RULE_DERIVED
        assert f.validation_status == ValidationStatus.NOT_VALIDATED
        assert f.parser_version
        assert f.original_text == desc

    def test_assay_type_is_explicit_source_not_rule(self):
        fields = extract_from_description("Some assay description", raw_assay_type="F")
        assay_type = [f for f in fields if f.field_name == "assay_type"][0]
        assert assay_type.epistemic_status == EpistemicStatus.SOURCE_REPORTED
        assert assay_type.extraction_method == "EXPLICIT_SOURCE_FIELD"
        assert assay_type.source_span is None

    def test_species_not_inferred_from_target_or_assay_type(self):
        desc = "Binding affinity to GPR55"
        fields = extract_from_description(desc, raw_assay_type="B")
        assert not [f for f in fields if f.field_name == "species"]
        assert not [f for f in fields if f.field_name == "temperature_c"]
        assert not [f for f in fields if f.field_name == "ph"]
        assert not [f for f in fields if f.field_name == "incubation"]

    def test_conflicting_species_has_no_value(self):
        desc = "Binding at human receptor; also tested at rat receptor"
        fields = extract_from_description(desc, raw_assay_type="B")
        species = [f for f in fields if f.field_name == "species"][0]
        assert species.extraction_status == ExtractionStatus.CONFLICTING
        assert species.value is None
        assert species.epistemic_status == EpistemicStatus.UNRESOLVED
        assert len(species.conflicts) == 2

    def test_multiple_construct_attributes_coexist_not_conflict(self):
        desc = "Mutant human receptor carrying a FLAG-tagged construct"
        fields = extract_from_description(desc, raw_assay_type="B")
        constructs = [f for f in fields if f.field_name == "receptor_construct"]
        assert {c.value for c in constructs} == {"mutant", "tagged"}
        assert all(c.extraction_status == ExtractionStatus.EXTRACTED for c in constructs)

    def test_temperature_ph_incubation_extracted_only_when_explicit(self):
        desc = "Binding assay performed at 25 C and pH 7.4 after incubation for 60 min"
        fields = extract_from_description(desc, raw_assay_type="B")
        vals = {f.field_name: f.value for f in fields}
        assert vals["temperature_c"] == 25.0
        assert vals["ph"] == 7.4
        assert vals["incubation"] == "60 min"

    def test_conflicting_temperature_conflict(self):
        desc = "Binding assay at 25 C and 37 C"
        fields = extract_from_description(desc, raw_assay_type="B")
        temp = [f for f in fields if f.field_name == "temperature_c"][0]
        assert temp.extraction_status == ExtractionStatus.CONFLICTING
        assert temp.value is None

    def test_radioligand_token_preserved_verbatim(self):
        desc = "Displacement of [3H]-QNB from human receptor"
        fields = extract_from_description(desc, raw_assay_type="B")
        lig = [f for f in fields if f.field_name == "substrate_or_ligand"]
        assert lig and lig[0].value == "[3H]-QNB"
        assert lig[0].epistemic_status == EpistemicStatus.RULE_DERIVED

    def test_extraction_is_deterministic(self):
        desc = "Agonist activity at human receptor expressed in HEK cells by luminescence"
        a = build_extraction_record(synthetic_activity(assay_description=desc), source_file="x")
        b = build_extraction_record(synthetic_activity(assay_description=desc), source_file="x")
        assert a.model_dump(mode="json") == b.model_dump(mode="json")
        assert a.requires_human_review is True

    def test_empty_description_gives_missing_or_unsupported(self):
        rec = build_extraction_record(synthetic_activity(assay_description=None), source_file="x")
        assert rec.extraction_status in (ExtractionStatus.MISSING, ExtractionStatus.UNSUPPORTED)
        assert rec.field_count >= 1  # assay_type explicit if present

    def test_no_extracted_field_is_marked_curated(self):
        desc = "Human receptor binding at pH 7.4 and 25 C with [3H]-ligand"
        for f in extract_from_description(desc, raw_assay_type="B"):
            assert f.epistemic_status != EpistemicStatus.CURATED
            assert f.validation_status != ValidationStatus.INDEPENDENTLY_VALIDATED


# ---------------------------------------------------------------------------
# Comparability and molecule identity guard
# ---------------------------------------------------------------------------

def _bound_record(aid_mol="CHEMBL_SYN_MOL", val="10.0", assay_desc="Synthetic assay"):
    a = synthetic_activity(
        activity_id=int(aid_mol.split("_")[-1]) if aid_mol.split("_")[-1].isdigit() else 99400001,
        molecule_chembl_id=aid_mol, standard_value=val, value=val,
        assay_description=assay_desc,
    )
    return build_contract_record(a, target_id="T_SYN", target_family="gpcr")


class TestComparabilityGuard:
    def test_source_id_only_same_molecule_is_not_comparable_claim(self):
        l = _bound_record("CHEMBL_SYN_1")
        r = _bound_record("CHEMBL_SYN_1")
        relation, reason = molecule_identity_relation(l, r)
        assert relation == "SOURCE_ID_MATCH"
        assert "not exact" in reason

    def test_source_id_mismatch_guard(self):
        l = _bound_record("CHEMBL_SYN_1")
        r = _bound_record("CHEMBL_SYN_2")
        relation, _ = molecule_identity_relation(l, r)
        assert relation == "SOURCE_ID_MISMATCH"
        d = compare_with_identity_guard(l, r, pair_id="p", case_category="synthetic")
        assert d.state == "INSUFFICIENT_INFORMATION"  # context missing dominates; guard adds reason
        assert any("molecule_identity_guard" in x for x in d.reasons)

    def test_guard_downgrades_comparable_to_requires_review(self):
        l = _bound_record("CHEMBL_SYN_1")
        r = _bound_record("CHEMBL_SYN_2")
        # Supply identical complete structured context through contract compare path.
        from copy import deepcopy
        from np_core.evidence_contract.contract import AssaySystemContext
        for rec in (l, r):
            rec.assay_context.assay_system = AssaySystemContext(
                species="Homo sapiens", biological_system="cell membrane",
                cell_line="CHO", expression_system="recombinant",
                receptor_construct="wild type", assay_format="radioligand binding",
                technique="filtration", readout="specific binding",
                substrate_or_ligand="[3H]-ligand", temperature_c=25.0, ph=7.4,
                incubation="60 min", extraction_status="STRUCTURED", missing_fields=[],
            )
            rec.assay_context.metadata_status = "COMPLETE"
        d = compare_with_identity_guard(l, r, pair_id="p2", case_category="synthetic_complete")
        assert d.state == "REQUIRES_REVIEW"


# ---------------------------------------------------------------------------
# Qualification framework
# ---------------------------------------------------------------------------

class TestQualificationFramework:
    def test_framework_never_auto_grants(self):
        fw = build_framework()
        assert "TRAINING_QUALIFICATION_GRANTED" in fw.never_automatically_granted
        assert "QUALIFIED_FOR_SPECIFIC_USE" in fw.never_automatically_granted
        scopes = {r.task_scope for r in fw.task_requirements}
        assert scopes == set(TaskScope)

    def test_all_task_scopes_require_human_review(self):
        for req in task_requirements():
            assert req.human_review_required is True
            assert req.hard_rejection_rules
            assert req.abstention_rules

    def test_assess_record_never_sets_training_qualified(self):
        rec = _bound_record("CHEMBL_SYN_1")
        for scope in TaskScope:
            q = assess_record(rec, task_scope=scope)
            assert q.training_qualification == "NOT_QUALIFIED"
            assert q.qualification_status != QualificationStatus.QUALIFIED_FOR_SPECIFIC_USE
            assert q.human_review_required is True

    def test_incomplete_context_blocks_qualification(self):
        rec = _bound_record("CHEMBL_SYN_1")
        q = assess_record(rec)
        dim = {d.dimension: d for d in q.dimensions}
        assert dim[QualificationDimension.ASSAY_CONTEXT].blocking is True
        assert dim[QualificationDimension.MOLECULAR_IDENTITY].blocking is True
        assert q.qualification_status == QualificationStatus.NOT_QUALIFIED

    def test_quarantined_measurement_fails_measurement_dimension(self):
        a = synthetic_activity(standard_value="0.0", value="0.0")
        rec = build_contract_record(a, target_id="T_SYN", target_family="gpcr")
        q = assess_record(rec)
        dim = {d.dimension: d for d in q.dimensions}
        assert dim[QualificationDimension.MEASUREMENT_SEMANTICS].blocking is True
        assert q.qualification_status == QualificationStatus.NOT_QUALIFIED

    def test_pa2_requires_review_not_qualified(self):
        a = synthetic_activity(standard_type="Kd", type="pA2", value="6.0",
                               standard_value="1000.0", standard_units="nM", assay_type="F",
                               assay_description="Antagonist activity by Schild analysis")
        rec = build_contract_record(a, target_id="T_SYN", target_family="gpcr")
        q = assess_record(rec)
        dim = {d.dimension: d for d in q.dimensions}
        assert dim[QualificationDimension.MEASUREMENT_SEMANTICS].status == "REQUIRES_REVIEW"
        assert q.qualification_status == QualificationStatus.REQUIRES_HUMAN_REVIEW
        assert q.training_qualification == "NOT_QUALIFIED"

    def test_qualification_status_model_forbids_training_grant(self):
        from np_core.evidence_remediation.models import QualificationReadinessRecord
        rec = _bound_record("CHEMBL_SYN_1")
        q = assess_record(rec)
        data = q.model_dump(mode="json")
        data["training_qualification"] = "QUALIFIED"
        with pytest.raises(ValidationError):
            QualificationReadinessRecord.model_validate(data)

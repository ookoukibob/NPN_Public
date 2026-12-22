"""Phase 3.9.5 — Evidence Validation & Comparability Hardening tests.

Synthetic cases are labeled. Per-axis comparability v2 cases cover the adversarial matrix;
qualification gate cases are synthetic gate-behavior fixtures; identity mapping tests use the
existing resolver result shape without running RDKit on synthetic molecules; extraction
validation tests verify that no metric is fabricated without independent labels.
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

from np_core.evidence_contract import (  # noqa: E402
    ChemicalIdentityReference,
    IdentityStatus,
    build_contract_record,
)
from np_core.evidence_contract.contract import AssaySystemContext  # noqa: E402
from np_core.evidence_remediation.models import QualificationStatus, TaskScope  # noqa: E402
from np_core.evidence_validation.comparability_v2 import (  # noqa: E402
    assess_admissibility,
    assess_assay_context,
    assess_measurement,
    assess_molecular_identity,
    assess_provenance,
    evaluate_pair_v2,
)
from np_core.evidence_validation.extraction_validation import (  # noqa: E402
    ANNOTATION_FIELDS,
    build_blind_sample,
    evaluate_expression,
    stratum_for,
)
from np_core.evidence_validation.identity_full_resolution import (  # noqa: E402
    STATE_OUTCOME,
    result_to_record,
    split_rows,
)
from np_core.evidence_validation.models import (  # noqa: E402
    AnalysisUse,
    BlindAnnotationItem,
    ContextComparabilityState,
    IdentityCompatibilityState,
    LabelStatus,
    PairAdmissibilityState,
    ResolverOutcome,
)
from np_core.evidence_validation.pa2_adjudication import (  # noqa: E402
    build_manifest,
    build_queue_items,
)
from np_core.evidence_validation.qualification_gates import validate_gates  # noqa: E402


def synthetic_activity(**overrides):
    base = {
        "activity_id": 99500001,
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


def _with_complete_context(record, *, species="Homo sapiens", ph=7.4,
                           construct="wild type", temperature=25.0,
                           biological_system="cell membrane"):
    filled = AssaySystemContext(
        species=species,
        biological_system=biological_system,
        cell_line="CHO",
        tissue=None,
        expression_system="recombinant",
        receptor_construct=construct,
        isoform=None,
        assay_format="radioligand binding",
        technique="filtration",
        readout="specific binding",
        substrate_or_ligand="[3H]-ligand",
        temperature_c=temperature,
        ph=ph,
        incubation="60 min",
        extraction_status="STRUCTURED",
        missing_fields=[],
    )
    ctx = record.assay_context.model_copy(update={
        "assay_system": filled,
        "metadata_status": "COMPLETE",
    })
    return record.model_copy(update={"assay_context": ctx})


def _record(*, molecule="CHEMBL_SYN_1", smiles="CCO", value="10.0",
            standard_type="Ki", type_="Ki", assay_type="B",
            assay_description="Synthetic assay", target="CHEMBL_SYN_TARGET",
            identity_state="EXACT_IDENTITY", exact_ids=None, related=None,
            flags=None, activity_id=99500001):
    a = synthetic_activity(
        activity_id=activity_id,
        molecule_chembl_id=molecule,
        canonical_smiles=smiles,
        standard_value=value,
        value=value,
        standard_type=standard_type,
        type=type_,
        assay_type=assay_type,
        assay_description=assay_description,
        target_chembl_id=target,
    )
    resolution = None
    if identity_state is not None:
        resolution = {
            "state": identity_state,
            "exact_molecule_ids": exact_ids if exact_ids is not None else (
                [molecule] if identity_state == "EXACT_IDENTITY" else []
            ),
            "related_candidates": related or [],
            "source_structure_variants": [],
            "source_parent_variants": [],
        }
    rec = build_contract_record(a, identity_resolution=resolution,
                                target_id=target, target_family="gpcr")
    if flags:
        chem = rec.identity_references.chemical.model_copy(
            update={"provisional_policy_flags": list(flags)}
        )
        rec = rec.model_copy(update={
            "identity_references": rec.identity_references.model_copy(update={"chemical": chem})
        })
    return _with_complete_context(rec)


def _related_payload(candidate_id, state="STEREO_UNSPECIFIED_MATCH"):
    return [{
        "candidate_id": candidate_id,
        "state": state,
        "observations": ["STEREO_UNSPECIFIED"],
        "reason": "synthetic related candidate",
    }]


# ---------------------------------------------------------------------------
# Comparability v2 — context axis
# ---------------------------------------------------------------------------

class TestComparabilityV2Context:
    def test_same_context_same_molecule_is_context_comparable(self):
        l = _record()
        r = _record(activity_id=99500002)
        ctx = assess_assay_context(l, r)
        assert ctx.state == ContextComparabilityState.CONTEXT_COMPARABLE.value

    def test_context_axis_does_not_claim_identity(self):
        l = _record(molecule="CHEMBL_SYN_1")
        r = _record(molecule="CHEMBL_SYN_2", activity_id=99500002)
        ctx = assess_assay_context(l, r)
        # Assay context alone does not involve the molecule; it stays context-comparable.
        assert ctx.state == ContextComparabilityState.CONTEXT_COMPARABLE.value
        ident = assess_molecular_identity(l, r)
        assert ident.state != IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value

    def test_different_species_same_target_is_context_incompatible(self):
        l = _record()
        r = _with_complete_context(_record(activity_id=99500002), species="Rattus norvegicus")
        ctx = assess_assay_context(l, r)
        assert ctx.state == ContextComparabilityState.CONTEXT_INCOMPATIBLE.value
        assert any(d.dimension == "species" and d.relation == "MISMATCH" for d in ctx.dimensions)

    def test_same_target_different_construct_incompatible(self):
        l = _record()
        r = _with_complete_context(_record(activity_id=99500002), construct="mutant")
        assert assess_assay_context(l, r).state == ContextComparabilityState.CONTEXT_INCOMPATIBLE.value

    def test_same_target_different_assay_type_incompatible(self):
        l = _record(activity_id=99500001, assay_type="B")
        r = _record(activity_id=99500002, assay_type="F",
                    assay_description="Functional synthetic assay")
        ctx = assess_assay_context(l, r)
        assert ctx.state == ContextComparabilityState.CONTEXT_INCOMPATIBLE.value
        assert any(d.dimension == "assay_modality" and d.relation == "MISMATCH" for d in ctx.dimensions)

    def test_important_dimension_difference_conditional(self):
        l = _record()
        r = _with_complete_context(_record(activity_id=99500002), ph=6.8)
        assert assess_assay_context(l, r).state == ContextComparabilityState.CONTEXT_CONDITIONALLY_COMPARABLE.value

    def test_missing_metadata_insufficient(self):
        a = build_contract_record(synthetic_activity(), target_id="CHEMBL_SYN_TARGET",
                                  target_family="gpcr")
        b = build_contract_record(synthetic_activity(activity_id=99500002),
                                  target_id="CHEMBL_SYN_TARGET", target_family="gpcr")
        ctx = assess_assay_context(a, b)
        assert ctx.state == ContextComparabilityState.CONTEXT_INSUFFICIENT_INFORMATION.value


# ---------------------------------------------------------------------------
# Comparability v2 — identity axis
# ---------------------------------------------------------------------------

class TestComparabilityV2Identity:
    def test_exact_match_identical_exact_ids(self):
        l = _record()
        r = _record(activity_id=99500002)
        ident = assess_molecular_identity(l, r)
        assert ident.state == IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value
        assert ident.dimensions[0].relation == "MATCH"

    def test_exact_mismatch_enantiomers_different_exact_ids(self):
        l = _record(molecule="CHEMBL_SYN_R", smiles="C[C@H](O)CC", exact_ids=["CHEMBL_SYN_R"])
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_S", smiles="C[C@@H](O)CC",
                    exact_ids=["CHEMBL_SYN_S"])
        assert assess_molecular_identity(l, r).state == IdentityCompatibilityState.IDENTITY_MISMATCH.value

    def test_related_stereo_unspecified_not_exact(self):
        l = _record(molecule="CHEMBL_SYN_1")
        r = _record(
            activity_id=99500002, molecule="CHEMBL_SYN_2",
            identity_state="STEREO_UNSPECIFIED_MATCH", exact_ids=[],
            related=_related_payload("CHEMBL_SYN_1"),
        )
        ident = assess_molecular_identity(l, r)
        # one side exact, one related/unspecified -> unresolved, never exact
        assert ident.state == IdentityCompatibilityState.IDENTITY_UNRESOLVED.value

    def test_both_related_not_exact(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state="STEREO_UNSPECIFIED_MATCH",
                    exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_2",
                    identity_state="STEREO_UNSPECIFIED_MATCH", exact_ids=[],
                    related=_related_payload("CHEMBL_SYN_9"))
        ident = assess_molecular_identity(l, r)
        assert ident.state == IdentityCompatibilityState.IDENTITY_RELATED_ONLY.value

    def test_related_accepted_only_by_explicit_policy(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state="STEREO_UNSPECIFIED_MATCH",
                    exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_2",
                    identity_state="STEREO_UNSPECIFIED_MATCH", exact_ids=[],
                    related=_related_payload("CHEMBL_SYN_9"))
        ident = assess_molecular_identity(l, r, allow_related_for_scope=True)
        assert ident.state == IdentityCompatibilityState.IDENTITY_COMPATIBLE_FOR_SCOPE.value

    def test_same_source_id_only_not_exact(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state=None)
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1", identity_state=None)
        ident = assess_molecular_identity(l, r)
        assert ident.state == IdentityCompatibilityState.IDENTITY_SAME_SOURCE_RECORD_ONLY.value
        assert "exact structure identity" in " ".join(ident.reasons).lower()

    def test_same_source_id_different_records_unresolved(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state=None)
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_2", identity_state=None)
        assert assess_molecular_identity(l, r).state == IdentityCompatibilityState.IDENTITY_UNRESOLVED.value

    def test_ambiguous_requires_review(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state="AMBIGUOUS_IDENTITY",
                    exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1", identity_state="AMBIGUOUS_IDENTITY",
                    exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))
        assert assess_molecular_identity(l, r).state == IdentityCompatibilityState.IDENTITY_REQUIRES_REVIEW.value

    def test_isotope_or_mixture_flag_blocks_auto_compatibility(self):
        l = _record(flags=["B14_ISOTOPE_POLICY_PROVISIONAL"])
        r = _record(activity_id=99500002)
        assert assess_molecular_identity(l, r).state == IdentityCompatibilityState.IDENTITY_REQUIRES_REVIEW.value


# ---------------------------------------------------------------------------
# Comparability v2 — measurement, provenance, admissibility
# ---------------------------------------------------------------------------

class TestComparabilityV2Admissibility:
    def test_context_comparable_different_compounds_not_admissible_for_combination(self):
        l = _record(molecule="CHEMBL_SYN_1", exact_ids=["CHEMBL_SYN_1"])
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_2", exact_ids=["CHEMBL_SYN_2"])
        d = evaluate_pair_v2(l, r, pair_id="p", case_category="same_context_diff_compounds",
                             analysis_use=AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION)
        assert d.assay_context_state == ContextComparabilityState.CONTEXT_COMPARABLE.value
        assert d.molecular_identity_state == IdentityCompatibilityState.IDENTITY_MISMATCH.value
        assert d.admissibility_state == PairAdmissibilityState.INADMISSIBLE.value
        # v1's historical state is preserved, including its permissive target check.
        assert d.v1_state is not None

    def test_context_comparable_same_source_id_not_admissible_for_combination(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state=None)
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1", identity_state=None)
        d = evaluate_pair_v2(l, r, pair_id="p2", case_category="same_context_source_id_only",
                             analysis_use=AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION)
        assert d.assay_context_state == ContextComparabilityState.CONTEXT_COMPARABLE.value
        assert d.admissibility_state == PairAdmissibilityState.REQUIRES_REVIEW.value

    def test_context_comparable_same_molecule_for_descriptive_review(self):
        l = _record(molecule="CHEMBL_SYN_1")
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1")
        d = evaluate_pair_v2(l, r, pair_id="p3", case_category="same_context_same_molecule",
                             analysis_use=AnalysisUse.DESCRIPTIVE_PAIRWISE_REVIEW)
        assert d.assay_context_state == ContextComparabilityState.CONTEXT_COMPARABLE.value
        assert d.molecular_identity_state == IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value
        assert d.measurement_compatibility_state == "COMPATIBLE"
        assert d.admissibility_state == PairAdmissibilityState.ADMISSIBLE_FOR_SCOPE.value

    def test_different_context_same_molecule_not_comparable(self):
        l = _record(molecule="CHEMBL_SYN_1")
        r = _with_complete_context(_record(activity_id=99500002, molecule="CHEMBL_SYN_1"),
                                   species="Rattus norvegicus")
        d = evaluate_pair_v2(l, r, pair_id="p4", case_category="diff_context_same_molecule")
        assert d.assay_context_state == ContextComparabilityState.CONTEXT_INCOMPATIBLE.value
        assert d.admissibility_state == PairAdmissibilityState.INADMISSIBLE.value
        assert d.molecular_identity_state == IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value

    def test_endpoint_mismatch_measurement_incompatible(self):
        l = _record(standard_type="Ki", type_="Ki")
        r = _record(activity_id=99500002, standard_type="IC50", type_="IC50")
        d = evaluate_pair_v2(l, r, pair_id="p5", case_category="ki_vs_ic50")
        assert d.measurement_compatibility_state == "INCOMPATIBLE"
        assert d.admissibility_state == PairAdmissibilityState.INADMISSIBLE.value

    def test_censored_measurement_requires_review_for_combination(self):
        l = _record(molecule="CHEMBL_SYN_1", value="10.0")
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1", value="10.0")
        # make the right relation censored
        a2 = synthetic_activity(activity_id=99500002, molecule_chembl_id="CHEMBL_SYN_1",
                                standard_relation=">", relation=">", value="10.0")
        r = build_contract_record(a2, identity_resolution={
            "state": "EXACT_IDENTITY", "exact_molecule_ids": ["CHEMBL_SYN_1"],
            "related_candidates": [], "source_structure_variants": [], "source_parent_variants": [],
        }, target_id="CHEMBL_SYN_TARGET", target_family="gpcr")
        r = _with_complete_context(r)
        d = evaluate_pair_v2(l, r, pair_id="p6", case_category="censored",
                             analysis_use=AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION)
        assert d.measurement_compatibility_state == "CONDITIONALLY_COMPATIBLE"
        assert d.admissibility_state == PairAdmissibilityState.CONDITIONALLY_ADMISSIBLE_FOR_SCOPE.value

    def test_source_conflict_requires_review(self):
        l = _record()
        r = _record(activity_id=99500002)
        from np_core.evidence_contract.contract import ConflictValue, EvidenceConflict
        conflict = EvidenceConflict(
            conflict_id="c1", dimension="ACTIVITY_ABV", layer="layer_1_to_candidate_projection",
            values=[ConflictValue(source="raw", field="v", value="1"),
                    ConflictValue(source="candidate", field="v", value="2")],
            status="PRESERVED_UNRESOLVED", requires_review=True, note="synthetic conflict",
        )
        r = r.model_copy(update={"conflicts": [conflict]})
        prov = assess_provenance(l, r)
        assert prov.state == "REQUIRES_REVIEW"
        d = evaluate_pair_v2(l, r, pair_id="p7", case_category="source_conflict")
        assert d.admissibility_state == PairAdmissibilityState.REQUIRES_REVIEW.value

    def test_missing_measurement_insufficient(self):
        a = synthetic_activity(standard_value=None, value=None, standard_text_value="Not active")
        l = build_contract_record(a, identity_resolution={
            "state": "EXACT_IDENTITY", "exact_molecule_ids": ["CHEMBL_SYN_MOL"],
            "related_candidates": [], "source_structure_variants": [], "source_parent_variants": [],
        }, target_id="CHEMBL_SYN_TARGET", target_family="gpcr")
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_MOL")
        d = evaluate_pair_v2(l, r, pair_id="p8", case_category="missing_measurement")
        assert d.measurement_compatibility_state == "INSUFFICIENT_INFORMATION"
        assert d.admissibility_state == PairAdmissibilityState.INSUFFICIENT_INFORMATION.value

    def test_v1_result_preserved_and_unchanged_rule_version(self):
        l = _record()
        r = _record(activity_id=99500002)
        d = evaluate_pair_v2(l, r, pair_id="p9", case_category="same_context_same_molecule")
        assert d.v1_rule_version == "npn-assay-comparability-1.0.0"
        assert d.decision_version == "npn-comparability-v2.0.0"
        assert d.v1_state == "COMPARABLE"

    def test_v2_missing_identity_for_combination_is_not_admissible(self):
        l = _record(molecule="CHEMBL_SYN_1", identity_state="SOURCE_STRUCTURE_UNAVAILABLE",
                    exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))
        r = _record(activity_id=99500002, molecule="CHEMBL_SYN_1", identity_state=None)
        d = evaluate_pair_v2(l, r, pair_id="p10", case_category="missing_identity",
                             analysis_use=AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION)
        assert d.admissibility_state in (
            PairAdmissibilityState.REQUIRES_REVIEW.value,
            PairAdmissibilityState.INSUFFICIENT_INFORMATION.value,
            PairAdmissibilityState.INADMISSIBLE.value,
        )


# ---------------------------------------------------------------------------
# Identity full resolution mapping
# ---------------------------------------------------------------------------

class TestIdentityResolutionMapping:
    def test_exact_identity_maps_to_exact_outcome(self):
        row = {"molecule_id": "CHEMBL_SYN_1", "status": "OK", "raw_canonical_smiles": "CCO"}
        result = {
            "state": "EXACT_IDENTITY", "abstained": False, "abstention_reason": None,
            "exact_matches": [{"candidate_id": "CHEMBL_SYN_1", "resolution_state": "EXACT_IDENTITY"}],
            "related_candidates": [], "notes": [],
        }
        rec = result_to_record(row, result)
        assert rec.outcome == ResolverOutcome.EXACT_IDENTITY_ESTABLISHED
        assert rec.self_is_exact_candidate is True
        assert rec.exact_candidate_ids == ["CHEMBL_SYN_1"]

    def test_related_stereo_unspecified_not_exact(self):
        row = {"molecule_id": "CHEMBL_SYN_2", "status": "OK", "raw_canonical_smiles": "CCO"}
        result = {
            "state": "STEREO_UNSPECIFIED_MATCH", "abstained": True,
            "abstention_reason": "unspecified stereo", "exact_matches": [],
            "related_candidates": [{"candidate_id": "CHEMBL_SYN_1",
                                    "resolution_state": "STEREO_UNSPECIFIED_MATCH",
                                    "reason": "stereo unspecified"}],
            "notes": [],
        }
        rec = result_to_record(row, result)
        assert rec.outcome == ResolverOutcome.RELATED_IDENTITY_ESTABLISHED
        assert rec.exact_candidate_ids == []
        assert rec.abstained is True

    def test_ambiguous_maps_to_ambiguous_and_review_note(self):
        row = {"molecule_id": "CHEMBL_SYN_3", "status": "OK", "raw_canonical_smiles": "CCO"}
        result = {
            "state": "AMBIGUOUS_IDENTITY", "abstained": True, "abstention_reason": "two candidates",
            "exact_matches": [], "related_candidates": [
                {"candidate_id": "A", "resolution_state": "STEREO_UNSPECIFIED_MATCH", "reason": ""},
                {"candidate_id": "B", "resolution_state": "CONSTITUTION_ONLY_MATCH", "reason": ""},
            ], "notes": [],
        }
        rec = result_to_record(row, result)
        assert rec.outcome == ResolverOutcome.IDENTITY_AMBIGUOUS
        assert any("human review" in n for n in rec.notes)

    def test_unavailable_structure_maps_to_unavailable(self):
        row = {"molecule_id": "CHEMBL_SYN_4", "status": "SOURCE_STRUCTURE_UNAVAILABLE",
               "raw_canonical_smiles": None}
        result = {"state": "SOURCE_STRUCTURE_UNAVAILABLE", "abstained": True,
                  "abstention_reason": "no structure", "exact_matches": [], "related_candidates": []}
        rec = result_to_record(row, result)
        assert rec.outcome == ResolverOutcome.IDENTITY_UNAVAILABLE
        assert rec.self_is_exact_candidate is None
        assert rec.query_source.startswith("source_molecule_id")

    def test_parse_failed_maps_to_parse_failed(self):
        row = {"molecule_id": "CHEMBL_SYN_5", "status": "PARSE_OR_STANDARDIZE_FAILED",
               "raw_canonical_smiles": "X"}
        result = {"state": "PARSE_FAILED", "abstained": True,
                  "abstention_reason": "standardize failed", "exact_matches": [], "related_candidates": []}
        rec = result_to_record(row, result)
        assert rec.outcome == ResolverOutcome.PARSE_FAILED

    def test_multi_fragment_and_isotope_flags(self):
        row = {"molecule_id": "CHEMBL_SYN_6", "status": "OK",
               "raw_canonical_smiles": "[125I]c1ccccc1.Cl", "parent_molecule_id": "P"}
        rec = result_to_record(row, {"state": "NO_MATCH", "abstained": False,
                                     "abstention_reason": None, "exact_matches": [],
                                     "related_candidates": []})
        assert rec.multi_fragment is True
        assert rec.isotope_flagged is True
        assert rec.parent_differs is True

    def test_no_match_is_not_related_or_exact(self):
        row = {"molecule_id": "CHEMBL_SYN_7", "status": "OK", "raw_canonical_smiles": "CCO"}
        rec = result_to_record(row, {"state": "NO_MATCH", "abstained": False,
                                     "abstention_reason": None, "exact_matches": [],
                                     "related_candidates": []})
        assert rec.outcome == ResolverOutcome.NO_MATCH_WITHIN_POPULATION

    def test_split_rows(self):
        rows = [{"i": i} for i in range(7)]
        chunks = split_rows(rows, 3)
        assert [len(c) for c in chunks] == [3, 3, 1]
        assert sum(len(c) for c in chunks) == 7

    def test_state_outcome_covers_all_resolver_states(self):
        assert STATE_OUTCOME["EXACT_IDENTITY"] == "EXACT_IDENTITY_ESTABLISHED"
        for state in ("PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE", "TAUTOMER_DIFFERENCE",
                      "STEREOISOMER_DIFFERENCE", "STEREO_UNSPECIFIED_MATCH",
                      "CONSTITUTION_ONLY_MATCH"):
            assert STATE_OUTCOME[state] == "RELATED_IDENTITY_ESTABLISHED"
        assert STATE_OUTCOME["PARSE_FAILED"] == "PARSE_FAILED"


# ---------------------------------------------------------------------------
# Extraction validation protocol and blind sample
# ---------------------------------------------------------------------------

class TestExtractionValidation:
    def test_no_metrics_without_independent_labels(self):
        items = [
            BlindAnnotationItem(annotation_item_id="ae:1:0001", activity_id="1",
                                source_field="assay_description", original_text="Human receptor",
                                stratum="species_variation"),
            BlindAnnotationItem(annotation_item_id="ae:1:0002", activity_id="2",
                                source_field="assay_description", original_text="Rat receptor",
                                stratum="species_variation"),
        ]
        summary = evaluate_expression(items=items, extraction_records=[])
        assert summary.overall_validation_status == "PENDING_INDEPENDENT_ANNOTATION"
        assert all(m.validation_status == "INSUFFICIENT_VALIDATION_DATA" for m in summary.metrics)
        assert all(m.precision is None for m in summary.metrics)
        assert summary.false_extraction_rate is None

    def test_blind_sample_contains_no_extraction_output(self):
        activities = [
            {"activity_id": "1", "assay_description": "Human recombinant receptor in CHO cells by radioligand binding"},
            {"activity_id": "2", "assay_description": "Rat receptor by cAMP assay"},
            {"activity_id": "3", "assay_description": "x"},
        ]
        items, manifest = build_blind_sample(activities, seed=42, target_total=3)
        assert len(items) == len(manifest) == 3
        for item in items:
            dumped = item.model_dump(mode="json")
            assert "fields" not in dumped
            assert item.annotated_fields == []
            assert item.annotation_status == LabelStatus.PENDING_INDEPENDENT_ANNOTATION
        assert {m["source_field"] for m in manifest} == {"assay_description"}

    def test_strata_cover_expected_categories(self):
        cases = {
            "missing_metadata": "",
            "species_variation": "Binding at bovine receptor",
            "construct_or_isoform": "Mutant human receptor",
            "binding": "Radioligand binding at human receptor",
            "functional": "Agonist activity at human receptor by cAMP assay",
        }
        for expected, text in cases.items():
            assert stratum_for(text) == expected

    def test_metrics_computed_when_independent_labels_exist(self):
        # Synthetic independent labels are explicitly test fixtures, not real annotations.
        item = BlindAnnotationItem(
            annotation_item_id="ae:1:0001", activity_id="1",
            source_field="assay_description", original_text="Human receptor in CHO cells",
            stratum="species_variation",
            annotation_status=LabelStatus.INDEPENDENTLY_ANNOTATED,
            annotator_id="test_fixture",
            annotated_fields=[
                {"field_name": "species", "value": "Homo sapiens"},
                {"field_name": "cell_line", "value": "CHO"},
            ],
        )
        extraction_records = [{
            "activity_id": "1",
            "fields": [
                {"field_name": "species", "value": "Homo sapiens", "source_span": {"start": 0, "end": 5}},
                {"field_name": "cell_line", "value": "HEK293", "source_span": {"start": 6, "end": 9}},
            ],
        }]
        summary = evaluate_expression(items=[item], extraction_records=extraction_records)
        assert summary.overall_validation_status == "COMPUTED_FROM_INDEPENDENT_LABELS"
        by_field = {m.field: m for m in summary.metrics}
        assert by_field["species"].true_positive == 1
        assert by_field["species"].validation_status == "COMPUTED_FROM_INDEPENDENT_LABELS"
        assert by_field["cell_line"].false_positive == 1
        assert by_field["cell_line"].false_negative == 1
        # Fields with no annotated truth and no predictions remain insufficient.
        assert by_field["ph"].validation_status == "INSUFFICIENT_VALIDATION_DATA"

    def test_curated_promotion_never_happens_in_evaluation(self):
        items = [
            BlindAnnotationItem(
                annotation_item_id="ae:1:0001", activity_id="1",
                source_field="assay_description", original_text="Human receptor",
                stratum="species_variation",
                annotation_status=LabelStatus.PENDING_INDEPENDENT_ANNOTATION,
            )
        ]
        summary = evaluate_expression(items=items, extraction_records=[])
        assert "CURATED" not in summary.model_dump_json()


# ---------------------------------------------------------------------------
# pA2 adjudication queue
# ---------------------------------------------------------------------------

def _pa2_payload(activity_id, disposition, **overrides):
    base = {
        "activity_id": activity_id, "disposition": disposition,
        "source_file": "f.json", "raw_source_sha256": "0" * 64,
        "raw_type": "pA2", "raw_standard_type": "Kd", "raw_relation": "=",
        "raw_exponent_value": "8.0", "raw_standard_value": "10.0",
        "raw_standard_units": "nM", "assay_type": "B",
        "assay_description": "Schild analysis at human receptor",
        "data_validity_comment": None, "activity_comment": None,
    }
    base.update(overrides)
    return base


class TestPA2Adjudication:
    def test_priority_order_and_questions(self):
        records = [
            _pa2_payload("a", "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED"),
            _pa2_payload("b", "NON_EXACT_RELATION_REQUIRES_REVIEW"),
            _pa2_payload("c", "PARSER_QUARANTINED_REQUIRES_REVIEW"),
            _pa2_payload("d", "CONTEXT_DESCRIPTION_CONFLICT"),
            _pa2_payload("e", "REQUIRES_HUMAN_REVIEW"),
            _pa2_payload("f", "SOURCE_VALIDITY_FLAGGED"),
            _pa2_payload("g", "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED"),
        ]
        items = build_queue_items(records)
        priorities = [i.priority for i in items]
        assert priorities == sorted(priorities)
        assert items[0].activity_id == "c"  # parser quarantined first
        assert items[0].priority_group == "P1_parser_quarantined"
        assert items[0].review_status == "NOT_EXPERT_REVIEWED"
        assert items[1].priority_group == "P2_description_conflict"
        p5 = [i for i in items if i.priority == 5]
        assert p5 and ("bound direction" in p5[0].adjudication_question.lower() or "relation" in p5[0].adjudication_question.lower())
        for item in items:
            assert item.review_status == "NOT_EXPERT_REVIEWED"
            assert item.reviewer is None
            assert item.decision is None
            assert item.final_adjudication_status is None
            assert item.recommended_response_schema

    def test_manifest_sha_is_deterministic_and_no_expert_count(self):
        items = build_queue_items([_pa2_payload("a", "REQUIRES_HUMAN_REVIEW")])
        m1 = build_manifest(items=items, total_records=1195, queue_path="queue.json")
        m2 = build_manifest(items=items, total_records=1195, queue_path="queue.json")
        assert m1.queue_sha256 == m2.queue_sha256
        assert m1.expert_reviewed_count == 0
        assert m1.total_records == 1195


# ---------------------------------------------------------------------------
# Qualification gate validation
# ---------------------------------------------------------------------------

class TestQualificationGates:
    def _case(self, cid, category, record, scope=TaskScope.TARGET_SPECIFIC_AFFINITY):
        return {"case_id": cid, "category": category, "record": record, "scope": scope}

    def test_fully_valid_exact_identity_without_comparator_is_not_qualified(self):
        rec = _with_complete_context(_record(molecule="CHEMBL_SYN_1"))
        summary = validate_gates([self._case("c1", "fully_valid_exact_identity", rec)])
        assert summary.passed_cases == 1
        # Single-record comparability is not established, so the gate stays conservative.
        assert summary.cases[0].actual_gate_outcome == QualificationStatus.NOT_QUALIFIED.value
        assert summary.training_qualification_granted == 0

    def test_missing_structure_rejected(self):
        rec = _with_complete_context(_record(
            molecule="CHEMBL_SYN_1", identity_state="SOURCE_STRUCTURE_UNAVAILABLE",
            exact_ids=[], related=_related_payload("CHEMBL_SYN_9"),
        ))
        summary = validate_gates([self._case("c2", "missing_structure", rec)])
        assert summary.passed_cases == 1
        assert summary.cases[0].actual_gate_outcome != QualificationStatus.QUALIFICATION_CANDIDATE.value

    def test_related_molecule_rejected(self):
        rec = _with_complete_context(_record(
            molecule="CHEMBL_SYN_2", identity_state="STEREO_UNSPECIFIED_MATCH", exact_ids=[],
            related=_related_payload("CHEMBL_SYN_1"),
        ))
        summary = validate_gates([self._case("c3", "related_molecule", rec)])
        assert summary.passed_cases == 1
        assert summary.cases[0].actual_gate_outcome in (
            QualificationStatus.NOT_QUALIFIED.value,
            QualificationStatus.REQUIRES_HUMAN_REVIEW.value,
        )

    def test_pa2_requires_review(self):
        a = synthetic_activity(
            standard_type="Kd", type="pA2", value="6.0", standard_value="1000.0",
            standard_units="nM", assay_type="F",
            assay_description="Antagonist activity by Schild analysis",
        )
        rec = build_contract_record(a, target_id="CHEMBL_SYN_TARGET", target_family="gpcr")
        rec = _with_complete_context(rec)
        summary = validate_gates([self._case("c4", "pa2_record", rec)])
        assert summary.cases[0].actual_gate_outcome == QualificationStatus.REQUIRES_HUMAN_REVIEW.value

    def test_no_gate_ever_grants_qualified(self):
        records = [
            _with_complete_context(_record(molecule="CHEMBL_SYN_1")),
            _with_complete_context(_record(molecule="CHEMBL_SYN_2", identity_state=None)),
            _with_complete_context(_record(molecule="CHEMBL_SYN_3", identity_state="AMBIGUOUS_IDENTITY",
                                          exact_ids=[], related=_related_payload("CHEMBL_SYN_9"))),
        ]
        cases = [self._case(f"c{i}", "fully_valid_exact_identity", r) for i, r in enumerate(records)]
        summary = validate_gates(cases)
        for case in summary.cases:
            assert case.actual_gate_outcome != QualificationStatus.QUALIFIED_FOR_SPECIFIC_USE.value
        assert summary.training_qualification_granted == 0


# ---------------------------------------------------------------------------
# Artifact-backed checks (skip when git-ignored build outputs are absent)
# ---------------------------------------------------------------------------

ARTIFACT_DIR = ROOT / "data/experiments/phase_3_9_5/validation_build"


class TestArtifactBackedValidation:
    def test_pa2_review_queue_from_frozen_1195_dataset(self):
        path = ROOT / "docs/research/phase_3_9_4/pa2_review_records.json"
        if not path.exists():
            pytest.skip("frozen pA2 review dataset not present")
        records = json.loads(path.read_text(encoding="utf-8"))
        assert len(records) == 1195
        items = build_queue_items(records)
        by_group = {}
        for item in items:
            by_group[item.priority_group] = by_group.get(item.priority_group, 0) + 1
            assert item.review_status == "NOT_EXPERT_REVIEWED"
            assert item.reviewer is None and item.decision is None
        assert by_group["P1_parser_quarantined"] == 1
        assert by_group["P2_description_conflict"] == 6
        assert by_group["P3_source_validity_flagged"] == 6
        assert by_group["P4_unspecified_context"] == 8
        assert by_group["P5_non_exact_relation"] == 35
        assert sum(by_group.values()) == 136
        high_risk = {
            "PARSER_QUARANTINED_REQUIRES_REVIEW", "CONTEXT_DESCRIPTION_CONFLICT",
            "SOURCE_VALIDITY_FLAGGED", "REQUIRES_HUMAN_REVIEW",
            "NON_EXACT_RELATION_REQUIRES_REVIEW",
        }
        for item in items:
            if item.current_disposition in high_risk:
                assert item.priority <= 5

    def test_blind_sample_artifact_has_no_extraction_values(self):
        path = ARTIFACT_DIR / "assay_extraction_blind_sample.json"
        if not path.exists():
            pytest.skip("validation build artifacts not generated locally")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["sample_size"] == len(doc["items"])
        assert doc["sample_size"] <= 240
        for item in doc["items"]:
            assert "fields" not in item
            assert "extracted_value" not in item
            assert item["annotation_status"] == "PENDING_INDEPENDENT_ANNOTATION"
            assert item["source_field"] == "assay_description"

    def test_extraction_validation_artifact_reports_insufficient_data(self):
        path = ARTIFACT_DIR / "assay_extraction_validation.json"
        if not path.exists():
            pytest.skip("validation build artifacts not generated locally")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["overall_validation_status"] == "PENDING_INDEPENDENT_ANNOTATION"
        assert doc["label_status_counts"].get("PENDING_INDEPENDENT_ANNOTATION") == doc["sample_size"]
        for metric in doc["metrics"]:
            assert metric["validation_status"] == "INSUFFICIENT_VALIDATION_DATA"
            assert metric["precision"] is None
        assert doc.get("false_extraction_rate") is None

    def test_identity_full_resolution_manifest_if_present(self):
        path = ROOT / "data/experiments/phase_3_9_5/identity_full/identity_resolution_manifest.json"
        if not path.exists():
            pytest.skip("full-population identity resolution output not present")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["total_molecules"] == 208112
        assert manifest["processed_molecules"] == 208112
        assert manifest["input_index_sha256"] == (
            "e3dc43788fcd432b38ba18c26cdc6c9a1b7433d97bffa458e80d05bac805315a"
        )
        assert sum(manifest["outcome_counts"].values()) == 208112
        assert manifest["outcome_counts"].get("EXACT_IDENTITY_ESTABLISHED", 0) > 0
        assert manifest["resolver_state_counts"].get("EXACT_IDENTITY", 0) == manifest[
            "outcome_counts"
        ].get("EXACT_IDENTITY_ESTABLISHED", 0)

    def test_comparability_benchmark_v2_artifact_is_provisional(self):
        path = ARTIFACT_DIR / "comparability_benchmark_v2.json"
        if not path.exists():
            pytest.skip("validation build artifacts not generated locally")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["label_status"] == "RULE_BASED_PROVISIONAL"
        assert doc["independent_review_count"] == 0
        assert doc["pair_count"] == len(doc["pairs"])
        assert doc["pair_count"] >= 5
        for pair in doc["pairs"]:
            assert pair["decision_version"] == "npn-comparability-v2.0.0"
            assert pair["v1_rule_version"] == "npn-assay-comparability-1.0.0"
            assert pair["v1_state"] in (
                "COMPARABLE", "CONDITIONALLY_COMPARABLE", "NOT_COMPARABLE",
                "INSUFFICIENT_INFORMATION", "REQUIRES_REVIEW",
            )
            if pair["admissibility_state"] == "ADMISSIBLE_FOR_SCOPE":
                assert pair["molecular_identity_state"] == "IDENTITY_EXACT_MATCH"
            assert pair["benchmark_label_status"] == "RULE_BASED_PROVISIONAL"
            assert pair["knowledge_status"] == "RULE_BASED"

    def test_qualification_gate_artifact_no_grant(self):
        path = ARTIFACT_DIR / "qualification_gate_validation.json"
        if not path.exists():
            pytest.skip("validation build artifacts not generated locally")
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["training_qualification_granted"] == 0
        assert doc["failed_cases"] == 0
        for case in doc["cases"]:
            assert case["actual_gate_outcome"] != "QUALIFIED_FOR_SPECIFIC_USE"

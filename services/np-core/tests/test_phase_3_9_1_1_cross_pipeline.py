"""Cross-pipeline semantic round-trip on representative records from the Candidate.

Candidate row -> ExperimentalEvidence -> SQLite -> retrieval -> API/profile/graph/report.

Identity keys (compound_id, registry target_id) are mapped to the test compound ethanol
so the real API route can resolve the structure; every semantic value (endpoint, value,
unit, qualifier, technique, assay_type, source_action_type, target_family, assay_modality,
functional_effect, mechanism) is read from the committed Candidate row for the stated
activity_id. The committed Candidate parquet is tracked, so this test runs in CI too.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.chem.standardize import standardize  # noqa: E402
from np_core.evidence.model import (  # noqa: E402
    AssayContext,
    AssayTechnique,
    Endpoint,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    SourceAttribution,
    compound_key,
)
from np_core.mechanism.graph import MechanismGraph, link_compound_evidence  # noqa: E402
from np_core.profile.builder import build_profile  # noqa: E402
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

CANDIDATE = (
    ROOT / "data" / "candidates" / "cns_chembl_candidate_20261218"
    / "cns_chembl_candidate_20261218.activities.parquet"
)
pytestmark = pytest.mark.skipif(
    not CANDIDATE.is_file(),
    reason="full cns_chembl_candidate_20261218 Parquet is not included in this public copy; real-record cross-pipeline tests are deferred",
)

REGISTRY = ROOT / "data" / "targets" / "cns_targets.json"


def _row(activity_id: str) -> dict:
    frame = pd.read_parquet(CANDIDATE, filters=[("activity_id", "==", activity_id)])
    assert len(frame) == 1, f"activity_id {activity_id} not found exactly once"
    return frame.iloc[0].to_dict()


def _none_if_nan(value):
    return None if value is None or (isinstance(value, float) and value != value) else value


@pytest.fixture(scope="module")
def registry() -> TargetRegistry:
    return TargetRegistry.load(REGISTRY)


@pytest.fixture(scope="module")
def chembl_to_target(registry) -> dict:
    return {str(r.chembl_target_id).upper(): r for r in registry if r.chembl_target_id}


def _to_evidence(row: dict, registry_by_chembl: dict, compound_key_value: str) -> ExperimentalEvidence:
    target = registry_by_chembl[str(row["target_id"]).upper()]
    return ExperimentalEvidence(
        evidence_id=f"EV_CAND_{row['activity_id']}",
        compound_id=compound_key_value,
        target_id=target.target_id,
        endpoint=Endpoint(str(row["endpoint"])),
        value=float(row["value"]),
        unit=str(row["unit"]),
        qualifier=Qualifier(str(row["qualifier"])),
        mechanism=Mechanism(str(row["mechanism"])),
        assay=AssayContext(
            technique=AssayTechnique(str(row["technique"])),
            assay_type_raw=str(row["assay_type"]),
            assay_description=str(row["assay_description"]),
            target_organism=str(row.get("target_organism") or "") or None,
        ),
        attribution=SourceAttribution(
            source="chembl",
            source_name="ChEMBL",
            record_id=str(row["activity_id"]),
            license_notice=str(row.get("license_notice") or "CC BY-SA 3.0"),
        ),
        replication_group=str(row.get("document_chembl_id") or row["activity_id"]),
        source_action_type=_none_if_nan(row.get("source_action_type")),
        target_family=_none_if_nan(row.get("target_family")),
        assay_modality=_none_if_nan(row.get("assay_modality")),
        functional_effect=_none_if_nan(row.get("functional_effect")),
    )


def _records(ids: list[str], registry_by_chembl: dict, compound_key_value: str):
    return [_to_evidence(_row(aid), registry_by_chembl, compound_key_value) for aid in ids]


def _target_records(registry_by_chembl, chembl_ids: list[str]) -> list[dict]:
    out = []
    for cid in chembl_ids:
        out.append(registry_by_chembl[cid.upper()].to_dict())
    return out


def test_case_a_binding_receptor_annotation_full_pipeline(tmp_path, registry, chembl_to_target):
    """Actual candidate 24979907: GPR55 binding, source ANTAGONIST, functional_effect NULL."""
    ck = compound_key(standardize("CCO", compute_tautomer=False).inchikey, "CCO")
    rec = _records(["24979907"], chembl_to_target, ck)[0]
    assert rec.source_action_type == "ANTAGONIST"
    assert rec.target_family == "gpcr"
    assert rec.assay_modality == "binding"
    assert rec.functional_effect is None
    assert rec.mechanism is Mechanism.ANTAGONIST
    assert rec.mechanism_scope == "source_action_annotation_only"

    store = EvidenceStore(tmp_path / "a.sqlite")
    store.upsert_experimental([rec])
    back = store.experimental_for_compound(ck)[0]
    assert back.source_action_type == "ANTAGONIST"
    assert back.target_family == "gpcr"
    assert back.assay_modality == "binding"
    assert back.functional_effect is None
    assert back.mechanism_scope == "source_action_annotation_only"
    store.close()

    # Profile: the binding annotation is retained on the record but not dominant functional.
    structure = standardize("CCO", compute_tautomer=False)
    profile = build_profile(
        structure=structure,
        compound_id=ck,
        target_records=_target_records(chembl_to_target, ["CHEMBL1075322"]),
        predictions_by_model={},
        ensemble_results={},
        experimental=[rec],
        models_used=[],
    )
    target = profile.targets[0]
    assert target.assessment is not None
    assert target.assessment.mechanism is Mechanism.BINDING_ONLY
    assert target.experimental[0].source_action_type == "ANTAGONIST"

    # Graph: distinct annotation edge, not a functional-effect edge.
    g = MechanismGraph()
    link_compound_evidence(g, compound_id=ck, evidence_records=[rec])
    edge = g.edges[0]
    assert edge.relation == "source_action_annotation_on_binding_measurement"
    assert edge.evidence["mechanism_scope"] == "source_action_annotation_only"
    assert edge.evidence["source_action_type"] == "ANTAGONIST"
    assert edge.evidence["functional_effect"] is None


def test_case_b_binding_enzyme_inhibitor_full_pipeline(tmp_path, registry, chembl_to_target):
    """Actual candidate 22395219: BChE binding, source INHIBITOR -> enzyme_inhibitor."""
    ck = compound_key(standardize("CCO", compute_tautomer=False).inchikey, "CCO")
    rec = _records(["22395219"], chembl_to_target, ck)[0]
    assert rec.source_action_type == "INHIBITOR"
    assert rec.target_family == "enzyme"
    assert rec.mechanism is Mechanism.ENZYME_INHIBITOR
    assert rec.mechanism_scope == "source_action_annotation_only"
    assert rec.functional_effect is None
    store = EvidenceStore(tmp_path / "b.sqlite")
    store.upsert_experimental([rec])
    back = store.experimental_for_compound(ck)[0]
    assert back.mechanism is Mechanism.ENZYME_INHIBITOR
    assert back.target_family == "enzyme"
    assert back.mechanism_scope == "source_action_annotation_only"
    store.close()
    # No detailed inhibition mechanism is asserted anywhere.
    text = str(rec.to_dict()).lower()
    for detailed in ("atp-competitive", "covalent", "allosteric", "reversible"):
        assert detailed not in text


def test_case_c_functional_unknown_full_pipeline(tmp_path, chembl_to_target):
    """Actual candidate 5331676: GPR55 functional assay, no action -> explicit unknown."""
    ck = compound_key(standardize("CCO", compute_tautomer=False).inchikey, "CCO")
    rec = _records(["5331676"], chembl_to_target, ck)[0]
    assert rec.assay_modality == "functional"
    assert rec.functional_effect == "unknown"
    assert rec.mechanism is Mechanism.UNKNOWN
    assert rec.mechanism_scope == "functional_effect_unknown"
    store = EvidenceStore(tmp_path / "c.sqlite")
    store.upsert_experimental([rec])
    back = store.experimental_for_compound(ck)[0]
    assert back.functional_effect == "unknown"
    assert back.mechanism_scope == "functional_effect_unknown"
    store.close()


def test_case_d_functional_supported_full_pipeline(tmp_path, chembl_to_target):
    """Actual candidate 25641467: GPR55 functional agonist -> supported functional effect."""
    ck = compound_key(standardize("CCO", compute_tautomer=False).inchikey, "CCO")
    rec = _records(["25641467"], chembl_to_target, ck)[0]
    assert rec.assay_modality == "functional"
    assert rec.functional_effect == "agonist"
    assert rec.mechanism is Mechanism.AGONIST
    assert rec.mechanism_scope == "functional_effect_supported"
    store = EvidenceStore(tmp_path / "d.sqlite")
    store.upsert_experimental([rec])
    back = store.experimental_for_compound(ck)[0]
    assert back.functional_effect == "agonist"
    assert back.mechanism_scope == "functional_effect_supported"
    store.close()


def test_case_e_legacy_record_does_not_acquire_functional_meaning(tmp_path):
    """Legacy row with only mechanism=antagonist stays unclassified; not counted as functional."""
    store = EvidenceStore(tmp_path / "e.sqlite")
    legacy = ExperimentalEvidence(
        evidence_id="EV_LEGACY",
        compound_id="IK:TEST",
        target_id="TGT_GPR55_HUMAN",
        endpoint=Endpoint.KI,
        value=12.0,
        unit="nM",
        qualifier=Qualifier.EXACT,
        mechanism=Mechanism.ANTAGONIST,
        assay=AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING, assay_type_raw="B"),
        attribution=SourceAttribution(source="chembl", source_name="ChEMBL", record_id="1"),
    )
    assert legacy.source_action_type is None
    assert legacy.target_family is None
    assert legacy.assay_modality is None
    assert legacy.functional_effect is None
    assert legacy.mechanism_scope == "unclassified"
    store.upsert_experimental([legacy])
    back = store.experimental_for_compound("IK:TEST")[0]
    assert back.mechanism_scope == "unclassified"
    store.close()


def test_case_f_mixed_binding_and_functional_evidence(tmp_path, registry, chembl_to_target):
    """Actual candidate pair 23248471 (binding AGONIST) + 23248385 (functional agonist)."""
    ck = compound_key(standardize("CCO", compute_tautomer=False).inchikey, "CCO")
    recs = _records(["23248471", "23248385"], chembl_to_target, ck)
    assert {r.evidence_id for r in recs} == {"EV_CAND_23248471", "EV_CAND_23248385"}
    by_id = {r.attribution.record_id: r for r in recs}
    assert by_id["23248471"].mechanism_scope == "source_action_annotation_only"
    assert by_id["23248385"].mechanism_scope == "functional_effect_supported"
    store = EvidenceStore(tmp_path / "f.sqlite")
    store.upsert_experimental(recs)
    back = {r.attribution.record_id: r for r in store.experimental_for_compound(ck)}
    assert back["23248471"].functional_effect is None
    assert back["23248385"].functional_effect == "agonist"
    store.close()

    structure = standardize("CCO", compute_tautomer=False)
    profile = build_profile(
        structure=structure,
        compound_id=ck,
        target_records=_target_records(chembl_to_target, ["CHEMBL1805"]),
        predictions_by_model={},
        ensemble_results={},
        experimental=recs,
        models_used=[],
    )
    target = profile.targets[0]
    assert target.assessment is not None
    assert target.assessment.mechanism is Mechanism.AGONIST
    g = MechanismGraph()
    link_compound_evidence(g, compound_id=ck, evidence_records=recs)
    rels = {e.evidence["evidence_id"]: e.relation for e in g.edges}
    assert rels["EV_CAND_23248471"] == "source_action_annotation_on_binding_measurement"
    assert rels["EV_CAND_23248385"] == "experimentally_reported_functional_effect"

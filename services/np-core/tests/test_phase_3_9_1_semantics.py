"""Phase 3.9.1 G-02 / G-03 semantic remediation regression tests.

Covers the focused cases requested by the validated audit:
  * target-family-aware mechanism mapping (no empty-family receptor fallback;
    enzyme/kinase INHIBITOR never becomes antagonist; preserved source action);
  * assay modality vs endpoint vs functional effect separation;
  * binding_only only for binding assays with direct binding endpoints;
  * functional assay no-action rows never become binding_only;
  * G-01 state/abstention invariant under include_related (also in test_layer_a).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench import candidate_reconstruction as cr  # noqa: E402
from np_core.bench import versioning as ver  # noqa: E402
from np_core.data.chembl import (  # noqa: E402
    _mechanism_from_activity,
    activity_to_evidence,
    evidence_to_frame,
)
from np_core.evidence.model import Endpoint, Mechanism  # noqa: E402
from np_core.evidence.semantics import (  # noqa: E402
    action_type_text,
    assay_modality_for,
    functional_effect_for,
)


def _activity(**overrides) -> dict:
    base = {
        "activity_id": 990001,
        "assay_chembl_id": "CHEMBL_ASSAY",
        "assay_description": "synthetic fixture",
        "assay_type": "B",
        "target_chembl_id": "CHEMBL220",
        "target_organism": "Homo sapiens",
        "standard_type": "IC50",
        "standard_value": "100",
        "standard_units": "nM",
        "standard_relation": "=",
        "document_chembl_id": "CHEMBL_DOC",
        "canonical_smiles": "CC(=O)O",
        "action_type": None,
    }
    base.update(overrides)
    return base


class TestG02TargetFamilyAwareMechanism:
    def test_enzyme_inhibitor_is_never_antagonist(self):
        a = _activity(action_type={"action_type": "INHIBITOR"}, target_chembl_id="CHEMBL220")
        for assay_type in ("B", "F"):
            a["assay_type"] = assay_type
            ev, reason = activity_to_evidence(a, target_id="CHEMBL220", compound_key="K",
                                              target_family="enzyme")
            assert ev is not None and reason == ""
            assert ev.mechanism is Mechanism.ENZYME_INHIBITOR
            assert ev.mechanism is not Mechanism.ANTAGONIST
            assert ev.source_action_type == "INHIBITOR"
            assert ev.target_family == "enzyme"

    def test_kinase_inhibitor_is_enzyme_inhibitor_not_antagonist(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="INHIBITOR", target_chembl_id="CHEMBL262"),
            target_id="CHEMBL262", compound_key="K", target_family="kinase",
        )
        assert ev.mechanism is Mechanism.ENZYME_INHIBITOR
        assert ev.mechanism is not Mechanism.ANTAGONIST

    def test_transporter_inhibitor_is_transporter_inhibitor(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="INHIBITOR", target_chembl_id="CHEMBL1838", assay_type="F"),
            target_id="CHEMBL1838", compound_key="K", target_family="transporter",
        )
        assert ev.mechanism is Mechanism.TRANSPORTER_INHIBITOR

    def test_receptor_inhibitor_stays_unknown_and_raw_action_kept(self):
        for family in ("gpcr", "ion_channel", "nuclear_receptor", "other"):
            ev, _ = activity_to_evidence(
                _activity(action_type={"action_type": "INHIBITOR"}, target_chembl_id="X"),
                target_id="X", compound_key="K", target_family=family,
            )
            assert ev.mechanism is Mechanism.UNKNOWN
            assert ev.mechanism is not Mechanism.ANTAGONIST
            assert ev.source_action_type == "INHIBITOR"
            assert ev.target_family == family

    def test_missing_or_unknown_family_never_falls_back_to_receptor_antagonist(self):
        for family in (None, "", "unknown", "not_a_registry_family"):
            ev, _ = activity_to_evidence(
                _activity(action_type="INHIBITOR", target_chembl_id="X"),
                target_id="X", compound_key="K", target_family=family,
            )
            assert ev.mechanism is Mechanism.UNKNOWN
            assert ev.mechanism is not Mechanism.ANTAGONIST
            assert ev.target_family == "unknown"

    def test_explicit_receptor_antagonist_action_is_respected_on_gpcr(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="ANTAGONIST", assay_type="F", standard_type="IC50"),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        assert ev.mechanism is Mechanism.ANTAGONIST
        assert ev.source_action_type == "ANTAGONIST"
        assert ev.functional_effect == "antagonist"

    def test_source_action_type_verbatim_unwrapped(self):
        assert action_type_text({"action_type": "INHIBITOR", "description": "x"}) == "INHIBITOR"
        assert action_type_text("inhibitor") == "inhibitor"  # verbatim, no re-casing
        assert action_type_text(None) is None
        ev, _ = activity_to_evidence(
            _activity(action_type={"action_type": "inhibitor"}),
            target_id="T", compound_key="K", target_family="enzyme",
        )
        assert ev.source_action_type == "inhibitor"

    def test_old_predicate_regression(self):
        for family in (None, "gpcr", "enzyme", "transporter", "kinase"):
            assert _mechanism_from_activity(
                _activity(action_type="INHIBITOR"), Endpoint.IC50, family
            ) is not Mechanism.ANTAGONIST


class TestG03ModalityEndpointEffectSeparation:
    @pytest.mark.parametrize("code,expected", [
        ("B", "binding"), ("b", "binding"), ("F", "functional"),
        ("A", "adme"), ("T", "toxicity"), ("P", "physicochemical"),
        ("U", "unknown"), (None, "unknown"), ("?", "unknown"),
    ])
    def test_assay_modality_vocabulary(self, code, expected):
        assert assay_modality_for(code) == expected

    def test_239_binding_endpoint_family_rows_never_become_binding_only(self):
        # All historical 239 rows are B/T binding assays with IC50/EC50 and action
        # BINDING AGENT. Binding-only must not be derived from IC50/EC50 alone.
        for assay_type in ("B", "T"):
            for endpoint in ("IC50", "EC50"):
                ev, _ = activity_to_evidence(
                    _activity(assay_type=assay_type, standard_type=endpoint,
                              action_type={"action_type": "BINDING AGENT"}),
                    target_id="T", compound_key="K", target_family="gpcr",
                )
                assert ev.mechanism is Mechanism.UNKNOWN
                assert ev.mechanism is not Mechanism.BINDING_ONLY
                assert ev.assay_modality in ("binding", "toxicity")
                assert ev.functional_effect is None

    def test_binding_agent_plus_ki_or_kd_on_binding_assay_is_binding_only(self):
        for endpoint in ("Ki", "Kd"):
            ev, _ = activity_to_evidence(
                _activity(standard_type=endpoint, assay_type="B",
                          action_type={"action_type": "BINDING AGENT"}),
                target_id="T", compound_key="K", target_family="gpcr",
            )
            assert ev.mechanism is Mechanism.BINDING_ONLY
            assert ev.assay_modality == "binding"
            assert ev.functional_effect is None

    def test_binding_agent_on_functional_assay_is_not_binding_only(self):
        ev, _ = activity_to_evidence(
            _activity(assay_type="F", standard_type="Ki",
                      action_type="BINDING AGENT"),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        assert ev.mechanism is not Mechanism.BINDING_ONLY
        assert ev.mechanism is Mechanism.UNKNOWN
        assert ev.assay_modality == "functional"
        assert ev.functional_effect == "unknown"


class TestG03FunctionalAssayNoAction:
    @pytest.mark.parametrize("endpoint", ["Ki", "Kd", "IC50", "EC50"])
    def test_functional_assay_without_action_is_unknown_not_binding_only(self, endpoint):
        ev, _ = activity_to_evidence(
            _activity(assay_type="F", standard_type=endpoint, action_type=None),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        assert ev.mechanism is Mechanism.UNKNOWN
        assert ev.mechanism is not Mechanism.BINDING_ONLY
        assert ev.assay_modality == "functional"
        assert ev.functional_effect == "unknown"

    def test_binding_assay_without_action_ki_kd_is_binding_only_on_binding_modality(self):
        for endpoint in ("Ki", "Kd"):
            ev, _ = activity_to_evidence(
                _activity(assay_type="B", standard_type=endpoint, action_type=None),
                target_id="T", compound_key="K", target_family="gpcr",
            )
            assert ev.mechanism is Mechanism.BINDING_ONLY
            assert ev.assay_modality == "binding"
            assert ev.functional_effect is None

    @pytest.mark.parametrize("endpoint", ["ki_apparent", "kd_apparent"])
    def test_apparent_binding_constants_stay_unknown_in_mechanism_mapper(self, endpoint):
        # Native ChEMBL apparent endpoints are not accepted by the measurement
        # converter (unmapped_type), so a synthetic converter-level fixture goes
        # directly to the mechanism mapper.
        from np_core.evidence.model import Endpoint
        ep = Endpoint.KI_APPARENT if endpoint == "ki_apparent" else Endpoint.KD_APPARENT
        mech = _mechanism_from_activity(
            _activity(assay_type="B", standard_type=endpoint, action_type=None), ep, "gpcr"
        )
        assert mech is Mechanism.UNKNOWN

    def test_binding_assay_without_action_ic50_is_unknown(self):
        ev, _ = activity_to_evidence(
            _activity(assay_type="B", standard_type="IC50", action_type=None),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        assert ev.mechanism is Mechanism.UNKNOWN
        assert ev.assay_modality == "binding"
        assert ev.functional_effect is None

    def test_functional_effect_only_on_functional_modality(self):
        assert functional_effect_for(None, "binding") is None
        assert functional_effect_for("AGONIST", "binding") is None
        assert functional_effect_for(None, "functional") == "unknown"
        assert functional_effect_for("AGONIST", "functional") == "agonist"
        assert functional_effect_for("INHIBITOR", "functional") == "inhibitor"


class TestCandidateSemanticColumnsAndContract:
    def test_minimal_evidence_emits_four_semantic_columns(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="AGONIST", assay_type="F"),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        frame = evidence_to_frame([ev])
        for col in ("source_action_type", "target_family", "assay_modality", "functional_effect"):
            assert col in frame.columns, col
        row = frame.iloc[0]
        assert row["source_action_type"] == "AGONIST"
        assert row["target_family"] == "gpcr"
        assert row["assay_modality"] == "functional"
        assert row["functional_effect"] == "agonist"

    def test_dropped_row_also_carries_semantic_modality_without_inventing(self):
        row = cr._row_from_dropped(
            {"activity_id": "1", "standard_type": "IC50", "assay_type": "F",
             "action_type": None}, "no_value"
        )
        assert row["assay_modality"] == "functional"
        assert row["functional_effect"] == "unknown"
        assert row["source_action_type"] is None
        assert row["target_family"] == "unknown"
        assert row["measurement_present"] is False

    def test_builder_backfills_dropped_row_family_from_registry_map(self):
        payload = {
            "activity_id": 555,
            "standard_type": "IC50",
            "assay_type": "F",
            "target_chembl_id": "CHEMBL220",
            "action_type": {"action_type": "INHIBITOR", "description": "x"},
        }
        frame, summary = cr.build_candidate_frame(
            [], dropped=[(payload, "no_value")], emitter=lambda _: pd.DataFrame(),
            dropped_target_families={"CHEMBL220": "enzyme"},
        )
        row = frame.iloc[0]
        assert row["target_family"] == "enzyme"
        assert row["source_action_type"] == "INHIBITOR"
        assert row["assay_modality"] == "functional"
        assert row["functional_effect"] == "inhibitor"
        assert summary["semantic_coverage"]["target_family"] == 1

    def test_historical_schema_still_validates_under_new_consumer(self):
        old_cols = list(ver._REQUIRED_COLUMNS_1_0_0)
        frame = pd.DataFrame({
            "source_record_id": ["1"], "activity_id": ["1"], "compound_key": ["C"],
            "target_id": ["T"], "endpoint": ["ki"], "value": [1.0], "unit": ["nM"],
            "qualifier": ["="], "activity_comment": [None], "data_validity_comment": [None],
            "assay_type": ["B"], "assay_description": [None], "assay_chembl_id": ["A"],
            "document_chembl_id": ["D"], "assay_variant_mutation": [None],
            "assay_variant_accession": [None], "target_organism": ["Homo sapiens"],
            "pchembl_value": [6.0], "measurement_present": [True], "drop_reason": [None],
            "disposition": ["CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"],
        })
        manifest = {
            "schema_version": "cns-candidate-1.0.0",
            "semantic_contract_version": "cns-semantics-1.1.0",
            "transformation_version": "cns-transform-1.1.0",
            "columns": sorted(frame.columns),
            "population": {"rows_total": 1},
        }
        problems = ver.validate_frame_contract(frame, manifest)
        assert not any("required column missing" in p for p in problems), problems
        assert problems == [], problems

    def test_new_contract_requires_all_four_semantic_columns(self):
        frame = pd.DataFrame({c: ["x"] for c in ver.REQUIRED_COLUMNS})
        frame["qualifier"] = "="
        frame["disposition"] = "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"
        frame["population"] = 1
        manifest = {
            "schema_version": ver.SCHEMA_VERSION,
            "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
            "transformation_version": ver.TRANSFORMATION_VERSION,
            "columns": sorted(frame.columns),
            "population": {"rows_total": 1},
        }
        frame = pd.DataFrame({
            **{c: ["x"] for c in ver.REQUIRED_COLUMNS},
            "target_identity_status": ["RESOLVED"],
            "target_id": ["TGT_TEST"],
            "qualifier": ["="],
            "disposition": ["CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"],
        })
        manifest["columns"] = sorted(frame.columns)
        assert ver.validate_frame_contract(frame, manifest) == []

    def test_versions_move_together_and_historical_supported(self):
        assert ver.SEMANTIC_CONTRACT_VERSION == "cns-semantics-2.0.0"
        assert ver.TRANSFORMATION_VERSION == "cns-transform-2.0.0"
        assert ver.SCHEMA_VERSION == "cns-candidate-2.0.0"
        assert "cns-semantics-1.1.0" in ver.SUPPORTED_SEMANTIC_VERSIONS and "cns-semantics-1.2.0" in ver.SUPPORTED_SEMANTIC_VERSIONS
        assert "cns-transform-1.1.0" in ver.SUPPORTED_TRANSFORMATION_VERSIONS and "cns-transform-1.2.0" in ver.SUPPORTED_TRANSFORMATION_VERSIONS
        assert "cns-candidate-1.0.0" in ver.SUPPORTED_SCHEMA_VERSIONS
        assert ver.compatibility({"schema_version": "cns-candidate-1.0.0",
                                  "semantic_contract_version": "cns-semantics-1.1.0",
                                  "transformation_version": "cns-transform-1.1.0"})["readable"] is True


class TestEndToEndCacheRepresentatives:
    """Witness checks against the frozen cache payloads for the audit examples."""

    CACHE = ROOT / "data" / "cache" / "chembl_activities"

    @pytest.mark.skipif(not CACHE.is_dir(), reason="frozen cache not present")
    def test_ache_inhibitor_example_fixed(self):
        reg = json.loads((ROOT / "data" / "targets" / "cns_targets.json").read_text(encoding="utf-8"))
        fam = {t["chembl_target_id"]: t["family"] for t in reg["targets"] if t.get("chembl_target_id")}
        found = {}
        for path in sorted(self.CACHE.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for a in payload.get("activities", []):
                if str(a.get("activity_id")) in {"22837651", "22837652"}:
                    found[str(a["activity_id"])] = a
                if len(found) == 2:
                    break
            if len(found) == 2:
                break
        assert len(found) == 2
        for aid, a in found.items():
            target = str(a.get("target_chembl_id"))
            ev, reason = activity_to_evidence(a, target_id=target, compound_key="x",
                                               target_family=fam.get(target, "unknown"))
            assert ev is not None, reason
            assert ev.mechanism is Mechanism.ENZYME_INHIBITOR
            assert ev.mechanism is not Mechanism.ANTAGONIST
            assert ev.target_family == "enzyme"
            assert ev.source_action_type == "INHIBITOR"
            assert ev.target_id is None, "legacy caller passed a ChEMBL id; canonical target_id must stay null"
            assert ev.target_chembl_id == "CHEMBL220"
            assert ev.target_identity_status == "UNRESOLVED"

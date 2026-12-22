"""ChEMBL ingestion tests: unit conversion, qualifier handling, mechanism mapping.

These run against the *cached* ChEMBL payloads when they exist and fall back to
synthetic records that mimic the shapes actually observed in the API. The dict-typed
`action_type` case is a real regression: it silently dropped 55 targets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from np_core.data.chembl import (
    STANDARD_TYPE_MAP,
    TO_NM,
    _mechanism_from_activity,
    _qualifier,
    _text,
    activity_to_evidence,
)
from np_core.evidence.model import Endpoint, Mechanism, Qualifier

CACHE = Path(__file__).resolve().parents[3] / "data" / "cache" / "chembl_activities"


def activity(**overrides) -> dict:
    base = {
        "activity_id": 12345,
        "assay_chembl_id": "CHEMBL616136",
        "assay_description": "Affinity for 5-hydroxytryptamine 1A receptor subtype",
        "assay_type": "B",
        "target_chembl_id": "CHEMBL214",
        "target_organism": "Homo sapiens",
        "standard_type": "Ki",
        "standard_value": "72.0",
        "standard_units": "nM",
        "standard_relation": "=",
        "document_chembl_id": "CHEMBL1150041",
        "document_journal": "Bioorg Med Chem Lett",
        "document_year": 1997,
        "canonical_smiles": "COc1ccc(NC(=O)c2ccc(-c3ccc(-c4noc(C)n4)cc3C)cc2)cc1N1CCN(C)CC1",
        "action_type": None,
        "bao_label": "single protein format",
        "activity_comment": None,
        "data_validity_comment": None,
        "assay_variant_mutation": None,
    }
    base.update(overrides)
    return base


class TestFieldCoercion:
    def test_plain_string_passes_through(self):
        assert _text("Ki") == "Ki"

    def test_dict_shaped_action_type_is_unwrapped(self):
        """Regression: ChEMBL returns a nested object for annotated activities."""
        assert _text({"action_type": "BINDING AGENT", "description": "..."}) == "BINDING AGENT"

    def test_none_becomes_empty_string(self):
        assert _text(None) == ""

    def test_unrecognised_dict_shape_is_empty_not_crashing(self):
        assert _text({"weird": 1}) == ""


class TestUnitConversion:
    def test_molar_units_all_present(self):
        for unit in ("M", "mM", "uM", "µM", "μM", "nM", "pM", "fM"):
            assert unit in TO_NM, unit

    def test_conversion_factors_are_correct(self):
        assert TO_NM["M"] == 1e9
        assert TO_NM["uM"] == 1e3
        assert TO_NM["nM"] == 1.0
        assert TO_NM["pM"] == pytest.approx(1e-3)

    def test_value_is_converted_to_nM(self):
        rec, reason = activity_to_evidence(
            activity(standard_value="2.5", standard_units="uM"),
            target_id="TGT_HTR1A_HUMAN", compound_key="IK:X",
        )
        assert rec is not None and reason == ""
        assert rec.value == pytest.approx(2500.0)
        assert rec.unit == "nM"

    def test_unknown_unit_is_refused_not_guessed(self):
        rec, reason = activity_to_evidence(
            activity(standard_units="bananas"), target_id="T", compound_key="K"
        )
        assert rec is None
        assert reason == "unconvertible_unit"

    def test_percent_endpoints_are_not_converted(self):
        rec, reason = activity_to_evidence(
            activity(standard_type="% inhibition", standard_value="88", standard_units="%"),
            target_id="T", compound_key="K",
        )
        assert rec is not None
        assert rec.unit == "%"
        assert rec.value == 88.0


class TestQualifiersAndEndpoints:
    def test_qualifier_mapping(self):
        assert _qualifier("=") is Qualifier.EXACT
        assert _qualifier("<") is Qualifier.LESS_THAN
        assert _qualifier(">") is Qualifier.GREATER_THAN
        assert _qualifier(">=") is Qualifier.GREATER_EQUAL
        # An absent relation is a reported number *without* a stated relation: that is
        # not an equality, and it is not a parse failure either. See
        # `test_parser_integrity.TestAbsentRelation` for the measured consequence.
        assert _qualifier(None) is Qualifier.UNSPECIFIED
        assert _qualifier("") is Qualifier.UNSPECIFIED

    def test_censored_value_retains_its_qualifier(self):
        rec, _ = activity_to_evidence(
            activity(standard_value="10000", standard_relation=">"),
            target_id="T", compound_key="K",
        )
        assert rec.is_censored is True
        assert rec.qualifier is Qualifier.GREATER_THAN

    def test_endpoint_map_covers_the_four_constants(self):
        for t, e in [("Ki", Endpoint.KI), ("Kd", Endpoint.KD),
                     ("IC50", Endpoint.IC50), ("EC50", Endpoint.EC50)]:
            assert STANDARD_TYPE_MAP[t] is e

    def test_unmapped_type_is_dropped_with_a_reason(self):
        rec, reason = activity_to_evidence(
            activity(standard_type="Log K'"), target_id="T", compound_key="K"
        )
        assert rec is None
        assert reason == "unmapped_type"

    def test_missing_value_is_dropped_with_a_reason(self):
        rec, reason = activity_to_evidence(
            activity(standard_value=None), target_id="T", compound_key="K"
        )
        assert rec is None
        assert reason == "no_value"


class TestMechanismMapping:
    def test_binding_agent_maps_to_binding_only(self):
        assert _mechanism_from_activity(
            activity(action_type={"action_type": "BINDING AGENT"}), Endpoint.KI
        ) is Mechanism.BINDING_ONLY

    def test_agonist_annotation_is_respected(self):
        assert _mechanism_from_activity(
            activity(action_type="AGONIST", assay_type="B"), Endpoint.EC50, "gpcr"
        ) is Mechanism.AGONIST

    def test_antagonist_annotation_is_respected(self):
        assert _mechanism_from_activity(
            activity(action_type="ANTAGONIST", assay_type="B"), Endpoint.IC50, "gpcr"
        ) is Mechanism.ANTAGONIST

    def test_inhibitor_is_class_dependent(self):
        """The same `action_type` means different things on a GPCR and an enzyme.

        Regression: `INHIBITOR` mapped to ENZYME_INHIBITOR unconditionally, so a 5-HT2A
        antagonist was stored as an enzyme inhibitor; the assay-technique gate then judged
        a cAMP assay unable to observe it and the assessment abstained on real data.
        """
        # G-02: on a receptor, INHIBITOR alone is not a conventional antagonist
        # claim. The raw source annotation remains available in source_action_type;
        # the mechanism stays explicitly unknown.
        assert _mechanism_from_activity(
            activity(action_type="INHIBITOR", assay_type="F"), Endpoint.IC50, "gpcr"
        ) is Mechanism.UNKNOWN
        assert _mechanism_from_activity(
            activity(action_type="INHIBITOR", assay_type="F"), Endpoint.IC50, "enzyme"
        ) is Mechanism.ENZYME_INHIBITOR
        assert _mechanism_from_activity(
            activity(action_type="INHIBITOR", assay_type="F"), Endpoint.IC50, "transporter"
        ) is Mechanism.TRANSPORTER_INHIBITOR

    def test_blocker_is_only_a_channel_blocker_on_ion_channel(self):
        assert _mechanism_from_activity(
            activity(action_type="BLOCKER", assay_type="F"), Endpoint.IC50, "ion_channel"
        ) is Mechanism.CHANNEL_BLOCKER
        # Phase 3.9.1.1: receptor families do not acquire a channel-blocker label.
        for family in ("gpcr", "nuclear_receptor"):
            assert _mechanism_from_activity(
                activity(action_type="BLOCKER", assay_type="B"), Endpoint.KI, family
            ) is Mechanism.UNKNOWN

    def test_class_inconsistent_action_is_unknown(self):
        """An agonist annotation on an enzyme has no class-consistent reading."""
        assert _mechanism_from_activity(
            activity(action_type="AGONIST", assay_type="F"), Endpoint.EC50, "enzyme"
        ) is Mechanism.UNKNOWN

    def test_no_annotation_with_a_binding_endpoint_is_binding_only(self):
        assert _mechanism_from_activity(
            activity(action_type=None), Endpoint.KI
        ) is Mechanism.BINDING_ONLY

    def test_no_annotation_with_a_functional_endpoint_is_unknown(self):
        """A functional IC50 without an action label is not an antagonist call."""
        assert _mechanism_from_activity(
            activity(action_type=None), Endpoint.IC50
        ) is Mechanism.UNKNOWN


class TestRelationMapping:
    def test_unmapped_relation_is_refused_not_promoted(self):
        """`>>` means "not determined". Promoting it to "=" loses the censoring."""
        assert _qualifier(">>") is None
        assert _qualifier("approx") is None
        assert _qualifier("ND") is None

    def test_unmapped_relation_record_is_dropped_with_a_reason(self):
        rec, reason = activity_to_evidence(
            activity(standard_relation=">>"), target_id="T", compound_key="K"
        )
        assert rec is None
        assert reason == "unmapped_relation"


class TestRecordConstruction:
    def test_attribution_carries_the_licence_and_record_id(self):
        rec, _ = activity_to_evidence(activity(), target_id="TGT_HTR1A_HUMAN", compound_key="IK:X")
        assert rec.attribution.source == "chembl"
        assert rec.attribution.record_id == "12345"
        assert "CC BY-SA 3.0" in rec.attribution.license_notice
        assert rec.attribution.record_url.startswith("https://")

    def test_replication_group_is_the_document(self):
        rec, _ = activity_to_evidence(activity(), target_id="T", compound_key="K")
        assert rec.replication_group == "CHEMBL1150041"

    def test_transform_chain_records_the_conversion(self):
        rec, _ = activity_to_evidence(
            activity(standard_value="3", standard_units="uM"), target_id="T", compound_key="K"
        )
        joined = " ".join(rec.transform_chain)
        assert "uM->nM" in joined
        assert "Ki->endpoint:ki" in joined

    def test_evidence_id_is_deterministic_for_the_same_activity(self):
        a, _ = activity_to_evidence(activity(), target_id="T", compound_key="K")
        b, _ = activity_to_evidence(activity(), target_id="T", compound_key="K")
        assert a.evidence_id == b.evidence_id


@pytest.mark.skipif(not CACHE.exists(), reason="no cached ChEMBL payloads")
class TestRealCachedData:
    def test_cached_payloads_parse_end_to_end(self):
        files = sorted(CACHE.glob("chembl_act_*.json"))[:3]
        assert files, "expected cached payloads"
        total = 0
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for act in payload.get("activities", [])[:50]:
                rec, reason = activity_to_evidence(act, target_id="T", compound_key="K")
                if rec is not None:
                    total += 1
                    assert rec.unit in ("nM", "%")
                    assert rec.attribution.record_id
        assert total > 0

    def test_no_cached_activity_crashes_the_converter(self):
        """Every cached record must convert or be dropped with a stated reason."""
        path = sorted(CACHE.glob("chembl_act_*.json"))[0]
        payload = json.loads(path.read_text(encoding="utf-8"))
        for act in payload.get("activities", [])[:200]:
            rec, reason = activity_to_evidence(act, target_id="T", compound_key="K")
            assert (rec is None) != (reason == "")

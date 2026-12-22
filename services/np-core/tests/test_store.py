"""Store tests: persistence, idempotency and provenance round-trip.

The round-trip tests are the important ones. A provenance system whose stored form
does not serialise back to the same value is decorative.
"""

from __future__ import annotations

import json

import pytest

from np_core.chem.standardize import standardize
from np_core.evidence import (
    AssayContext,
    AssayTechnique,
    ComputationalEvidence,
    Endpoint,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    SourceAttribution,
    compound_key,
    make_evidence_id,
)
from np_core.store import EvidenceStore


@pytest.fixture()
def store(tmp_path):
    s = EvidenceStore(tmp_path / "test.sqlite")
    yield s
    s.close()


def _record(value: float = 12.0, group: str = "DOC1", **kw) -> ExperimentalEvidence:
    return ExperimentalEvidence(
        evidence_id=make_evidence_id("test", str(value), group),
        compound_id=kw.pop("compound_id", "IK:TEST"),
        target_id=kw.pop("target_id", "TGT_HTR2A_HUMAN"),
        endpoint=kw.pop("endpoint", Endpoint.KI),
        value=value,
        unit=kw.pop("unit", "nM"),
        qualifier=kw.pop("qualifier", Qualifier.EXACT),
        mechanism=kw.pop("mechanism", Mechanism.BINDING_ONLY),
        assay=kw.pop(
            "assay",
            AssayContext(
                technique=AssayTechnique.RADIOLIGAND_BINDING,
                assay_type_raw="B",
                assay_description="Affinity at human 5-HT2A",
                target_organism="Homo sapiens",
            ),
        ),
        attribution=kw.pop(
            "attribution",
            SourceAttribution(
                source="chembl",
                source_name="ChEMBL",
                record_id="12345",
                record_url="https://example.org/activity/12345",
                license_notice="CC BY-SA 3.0",
                license_url="https://example.org/licence",
                citation="J Med Chem 2001",
                source_version="34",
            ),
        ),
        replication_group=group,
        publication_pmid=kw.pop("publication_pmid", "11234567"),
        data_validity_comment=kw.pop("data_validity_comment", None),
        activity_comment=kw.pop("activity_comment", "reported as Ki"),
        transform_chain=kw.pop("transform_chain", ("units:uM->nM",)),
    )


class TestCompounds:
    def test_upsert_and_fetch(self, store):
        st = standardize("CN1C2CCC1CC(C2)OC(=O)c1ccccc1")
        key = store.upsert_compound(st, name="cocaine")
        assert key.startswith("IK:")
        row = store.get_compound(key)
        assert row is not None
        assert row["name"] == "cocaine"
        assert row["standardization"]["canonical_smiles"] == st.canonical_smiles

    def test_standardization_round_trips_including_transforms(self, store):
        st = standardize("CN1C2CCC1CC(C2)OC(=O)c1ccccc1.Cl")
        key = store.upsert_compound(st)
        row = store.get_compound(key)
        stored = row["standardization"]
        assert stored["removed_fragments"] == ["Cl"]
        assert len(stored["transforms"]) == len(st.to_dict()["transforms"])
        assert stored["warnings"] == list(st.warnings)
        assert stored["raw"] == st.raw

    def test_upsert_is_idempotent(self, store):
        st = standardize("CCO")
        k1 = store.upsert_compound(st)
        k2 = store.upsert_compound(st)
        assert k1 == k2
        assert store.stats().compounds == 1

    def test_find_by_inchikey(self, store):
        st = standardize("CCO")
        store.upsert_compound(st, name="ethanol")
        found = store.find_compound_by_inchikey(st.inchikey)
        assert found is not None
        assert found["name"] == "ethanol"


class TestTargets:
    def test_upsert_and_resolve_by_four_keys(self, store):
        class T:
            target_id = "TGT_HTR2A_HUMAN"
            gene_symbol = "HTR2A"
            protein_name = "5-hydroxytryptamine receptor 2A"
            family = "gpcr"
            subfamily = "serotonin"
            organism = "Homo sapiens"
            taxid = 9606
            uniprot_id = "P28223"
            chembl_target_id = "CHEMBL224"
            cns_role = "primary"
            systems = ("serotonergic",)

        store.upsert_targets([T()], registry_version="test-v1")
        for key in ("TGT_HTR2A_HUMAN", "HTR2A", "htr2a", "P28223", "CHEMBL224"):
            assert store.resolve_target(key) is not None, key

    def test_unknown_target_is_none(self, store):
        assert store.resolve_target("NOPE") is None


class TestEvidenceRoundTrip:
    def test_full_record_round_trips(self, store):
        rec = _record(value=12.0)
        store.upsert_experimental([rec])
        back = store.experimental_for_compound("IK:TEST")
        assert len(back) == 1
        r = back[0]
        assert r.evidence_id == rec.evidence_id
        assert r.value == rec.value
        assert r.unit == rec.unit
        assert r.endpoint is rec.endpoint
        assert r.qualifier is rec.qualifier
        assert r.mechanism is rec.mechanism
        assert r.assay.technique is rec.assay.technique
        assert r.assay.target_organism == rec.assay.target_organism
        assert r.assay.bao_label == rec.assay.bao_label
        assert r.attribution == rec.attribution
        assert r.transform_chain == rec.transform_chain

    def test_attribution_licence_survives(self, store):
        store.upsert_experimental([_record()])
        r = store.experimental_for_compound("IK:TEST")[0]
        assert r.attribution is not None
        assert r.attribution.license_notice == "CC BY-SA 3.0"
        assert r.attribution.record_id == "12345"
        assert r.attribution.source_version == "34"

    def test_ingestion_is_idempotent(self, store):
        rec = _record()
        store.upsert_experimental([rec])
        store.upsert_experimental([rec])
        assert store.stats().experimental_evidence == 1

    def test_conflicting_values_are_both_kept(self, store):
        a = _record(value=5.0, group="A")
        b = _record(value=5000.0, group="B")
        store.upsert_experimental([a, b])
        rows = store.experimental_for_compound("IK:TEST")
        assert len(rows) == 2
        assert sorted(r.value for r in rows) == [5.0, 5000.0]

    def test_filter_by_target(self, store):
        store.upsert_experimental([
            _record(value=1.0, target_id="TGT_A"),
            _record(value=2.0, target_id="TGT_B"),
        ])
        assert len(store.experimental_for_compound("IK:TEST", target_id="TGT_A")) == 1

    def test_summary_aggregates_without_averaging(self, store):
        store.upsert_experimental([
            _record(value=5.0, group="A"),
            _record(value=50.0, group="B"),
        ])
        summary = store.evidence_summary_by_target("IK:TEST")
        assert summary[0]["n"] == 2
        assert summary[0]["min_value"] == 5.0
        assert summary[0]["max_value"] == 50.0
        assert "mean" not in summary[0]

    def test_censored_record_is_readable(self, store):
        store.upsert_experimental([_record(value=10000.0, qualifier=Qualifier.GREATER_THAN)])
        r = store.experimental_for_compound("IK:TEST")[0]
        assert r.is_censored is True
        assert r.qualifier is Qualifier.GREATER_THAN


class TestComputationalEvidence:
    def test_round_trip_and_none_uncertainty(self, store):
        rec = ComputationalEvidence(
            evidence_id="EV_c1",
            compound_id="IK:TEST",
            target_id="TGT_HTR2A_HUMAN",
            model_id="sea_lite",
            model_version="1.0.0",
            task="target_classification",
            score=2.5,
            score_kind="z_score",
            uncertainty=None,
            in_domain=True,
            domain_detail={"max_similarity": 0.61},
            feature_set_version="ecfp4-2048",
        )
        store.upsert_computational([rec])
        rows = store.computational_for_compound("IK:TEST")
        assert len(rows) == 1
        assert rows[0]["score"] == 2.5
        assert rows[0]["uncertainty"] is None
        assert rows[0]["in_domain"] == 1
        assert rows[0]["domain_detail"]["max_similarity"] == 0.61

    def test_experimental_and_computational_are_separate_tables(self, store):
        store.upsert_experimental([_record()])
        store.upsert_computational([
            ComputationalEvidence(
                evidence_id="EV_c", compound_id="IK:TEST", target_id="T",
                model_id="m", model_version="1", task="x", score=0.1, score_kind="probability",
            )
        ])
        stats = store.stats()
        assert stats.experimental_evidence == 1
        assert stats.computational_evidence == 1


class TestRegistries:
    def test_dataset_registration_records_hash(self, store):
        store.register_dataset(
            dataset_id="ds1", name="test", version="v1", path="data/x.parquet",
            sha256="abc123", n_rows=10, n_targets=2, n_compounds=8,
        )
        rows = store.list_datasets()
        assert rows[0]["sha256"] == "abc123"

    def test_model_registration_keeps_metrics_and_calibration(self, store):
        store.register_model(
            model_id="sea_lite", version="1.0.0", task="target_classification", family=None,
            artifact_path="data/models/sea.pkl", artifact_sha256="deadbeef",
            training_dataset_id="ds1", metrics={"roc_auc": 0.83}, calibration={"method": "gumbel"},
        )
        models = store.list_models()
        assert models[0]["metrics"]["roc_auc"] == 0.83
        assert models[0]["calibration"]["method"] == "gumbel"

    def test_meta_round_trip(self, store):
        store.set_meta("registry_version", "cns-targets-v1")
        assert store.get_meta("registry_version") == "cns-targets-v1"
        store.set_meta("registry_version", "cns-targets-v2")
        assert store.get_meta("registry_version") == "cns-targets-v2"


class TestMechanismEdges:
    def test_edge_insert_and_read(self, store):
        store.add_mechanism_edge(
            edge_id="E1", source_node="cmpd", source_kind="compound",
            relation="predicted_to_act_on", target_node="TGT_HTR2A_HUMAN",
            target_kind="target", epistemic_status="computational",
            evidence={"model_id": "sea_lite"}, confidence_statement="a prediction",
        )
        edges = store.edges_from("cmpd")
        assert len(edges) == 1
        assert edges[0]["evidence"]["model_id"] == "sea_lite"
        assert edges[0]["epistemic_status"] == "computational"

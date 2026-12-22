"""Phase 3.9.1.1 semantic consistency regression tests.

Exercises the actual downstream consumers, SQLite persistence and API routes with
binding-source annotations, functional unknown effects, functional supported effects,
legacy rows and mixed evidence. The point is the end-to-end invariant:

    a source action annotation attached to a binding measurement is preserved, but it is
    never presented or aggregated as a functional effect demonstrated by that assay.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.chem.standardize import standardize  # noqa: E402
from np_core.data.chembl import _mechanism_from_activity, activity_to_evidence  # noqa: E402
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
from np_core.evidence.scoring import assess_evidence  # noqa: E402
from np_core.evidence.semantics import mechanism_scope_for  # noqa: E402
from np_core.mechanism.graph import MechanismGraph, link_compound_evidence  # noqa: E402
from np_core.profile.builder import _dominant_mechanism, build_profile  # noqa: E402
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402

TARGET_GPCR = "TGT_HTR2A_HUMAN"
TARGET_ENZYME = "TGT_ACHE_HUMAN"


def _activity(**overrides) -> dict:
    base = {
        "activity_id": 991001,
        "assay_chembl_id": "CHEMBL_ASSAY",
        "assay_description": "synthetic fixture",
        "assay_type": "B",
        "target_chembl_id": "CHEMBL224",
        "target_organism": "Homo sapiens",
        "standard_type": "Ki",
        "standard_value": "100",
        "standard_units": "nM",
        "standard_relation": "=",
        "document_chembl_id": "CHEMBL_DOC",
        "canonical_smiles": "CCO",
        "action_type": None,
    }
    base.update(overrides)
    return base


def _rec(
    *,
    eid: str,
    target_id: str = TARGET_GPCR,
    technique: AssayTechnique = AssayTechnique.RADIOLIGAND_BINDING,
    assay_type: str | None = "B",
    endpoint: Endpoint = Endpoint.KI,
    value: float = 10.0,
    mechanism: Mechanism = Mechanism.BINDING_ONLY,
    source_action: str | None = None,
    target_family: str | None = "gpcr",
    assay_modality: str | None = "binding",
    functional_effect: str | None = None,
    group: str = "DOC1",
) -> ExperimentalEvidence:
    return ExperimentalEvidence(
        evidence_id=eid,
        compound_id="IK:TEST",
        target_id=target_id,
        endpoint=endpoint,
        value=value,
        unit="nM",
        qualifier=Qualifier.EXACT,
        mechanism=mechanism,
        assay=AssayContext(
            technique=technique,
            assay_type_raw=assay_type,
            assay_description="synthetic fixture",
            target_organism="Homo sapiens",
        ),
        attribution=SourceAttribution(
            source="chembl",
            source_name="ChEMBL",
            record_id=eid,
            license_notice="CC BY-SA 3.0",
        ),
        replication_group=group,
        source_action_type=source_action,
        target_family=target_family,
        assay_modality=assay_modality,
        functional_effect=functional_effect,
    )


def binding_antagonist() -> ExperimentalEvidence:
    return _rec(
        eid="E_bind_ant", technique=AssayTechnique.RADIOLIGAND_BINDING,
        assay_type="B", endpoint=Endpoint.KI, mechanism=Mechanism.ANTAGONIST,
        source_action="ANTAGONIST", target_family="gpcr",
        assay_modality="binding", functional_effect=None,
    )


def binding_agonist() -> ExperimentalEvidence:
    return _rec(
        eid="E_bind_ago", technique=AssayTechnique.FILTER_BINDING,
        assay_type="B", endpoint=Endpoint.KI, mechanism=Mechanism.AGONIST,
        source_action="AGONIST", target_family="gpcr",
        assay_modality="binding", functional_effect=None,
    )


def binding_enzyme_inhibitor() -> ExperimentalEvidence:
    return _rec(
        eid="E_bind_enz", target_id=TARGET_ENZYME,
        technique=AssayTechnique.FILTER_BINDING, assay_type="B",
        endpoint=Endpoint.KI, mechanism=Mechanism.ENZYME_INHIBITOR,
        source_action="INHIBITOR", target_family="enzyme",
        assay_modality="binding", functional_effect=None,
    )


def functional_unknown() -> ExperimentalEvidence:
    return _rec(
        eid="E_func_unk", technique=AssayTechnique.FUNCTIONAL_CAMP,
        assay_type="F", endpoint=Endpoint.EC50, mechanism=Mechanism.UNKNOWN,
        source_action=None, target_family="gpcr",
        assay_modality="functional", functional_effect="unknown",
    )


def functional_agonist() -> ExperimentalEvidence:
    return _rec(
        eid="E_func_ago", technique=AssayTechnique.FUNCTIONAL_CAMP,
        assay_type="F", endpoint=Endpoint.EC50, mechanism=Mechanism.AGONIST,
        source_action="AGONIST", target_family="gpcr",
        assay_modality="functional", functional_effect="agonist",
    )


def legacy_unknown() -> ExperimentalEvidence:
    return _rec(
        eid="E_legacy", technique=AssayTechnique.RADIOLIGAND_BINDING,
        assay_type="B", endpoint=Endpoint.KI, mechanism=Mechanism.ANTAGONIST,
        source_action=None, target_family=None, assay_modality=None,
        functional_effect=None,
    )


class TestMappingCorrections:
    def test_activator_never_becomes_agonist_on_any_family(self):
        for family in ("gpcr", "ion_channel", "nuclear_receptor", "enzyme", "transporter"):
            ev, _ = activity_to_evidence(
                _activity(action_type="ACTIVATOR", assay_type="B"),
                target_id="T", compound_key="K", target_family=family,
            )
            assert ev is not None
            assert ev.mechanism is Mechanism.UNKNOWN, family
            assert ev.source_action_type == "ACTIVATOR"
            assert ev.target_family == family
            assert ev.assay_modality == "binding"
            assert ev.functional_effect is None

    def test_activator_on_functional_assay_keeps_effect_word_but_not_agonist_mechanism(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="ACTIVATOR", assay_type="F", standard_type="EC50"),
            target_id="T", compound_key="K", target_family="gpcr",
        )
        assert ev.mechanism is Mechanism.UNKNOWN
        assert ev.source_action_type == "ACTIVATOR"
        assert ev.functional_effect == "activator"
        assert ev.mechanism_scope == "functional_effect_supported"

    def test_nuclear_receptor_blocker_is_unknown_not_channel_blocker(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="BLOCKER", assay_type="B", standard_type="Ki"),
            target_id="T", compound_key="K", target_family="nuclear_receptor",
        )
        assert ev.mechanism is Mechanism.UNKNOWN
        assert ev.mechanism is not Mechanism.CHANNEL_BLOCKER
        assert ev.source_action_type == "BLOCKER"
        assert ev.target_family == "nuclear_receptor"

    def test_blocker_and_opener_only_map_on_ion_channel(self):
        for action, expected in (("BLOCKER", Mechanism.CHANNEL_BLOCKER),
                                 ("OPENER", Mechanism.CHANNEL_OPENER)):
            ev, _ = activity_to_evidence(
                _activity(action_type=action, assay_type="B", standard_type="Ki"),
                target_id="T", compound_key="K", target_family="ion_channel",
            )
            assert ev.mechanism is expected
            for family in ("gpcr", "nuclear_receptor"):
                bad, _ = activity_to_evidence(
                    _activity(action_type=action, assay_type="B", standard_type="Ki"),
                    target_id="T", compound_key="K", target_family=family,
                )
                assert bad.mechanism is Mechanism.UNKNOWN, (action, family)

    def test_kinase_inhibitor_is_enzyme_inhibitor_category_only(self):
        ev, _ = activity_to_evidence(
            _activity(action_type="INHIBITOR", assay_type="B", standard_type="Ki"),
            target_id="T", compound_key="K", target_family="kinase",
        )
        assert ev.mechanism is Mechanism.ENZYME_INHIBITOR
        assert ev.source_action_type == "INHIBITOR"
        # No detailed mechanism is asserted anywhere on the record.
        text = json.dumps(ev.to_dict()).lower()
        for detailed in ("atp-competitive", "covalent", "allosteric", "reversible"):
            assert detailed not in text

    def test_removed_modulator_aliases_stay_unknown_with_source_preserved(self):
        for action in ("POSITIVE MODULATOR", "NEGATIVE MODULATOR"):
            ev, _ = activity_to_evidence(
                _activity(action_type=action, assay_type="F", standard_type="EC50"),
                target_id="T", compound_key="K", target_family="gpcr",
            )
            assert ev.mechanism is Mechanism.UNKNOWN
            assert ev.source_action_type == action

    def test_ion_channel_agonist_and_antagonist_remain_mapped(self):
        for action, expected in (("AGONIST", Mechanism.AGONIST),
                                 ("ANTAGONIST", Mechanism.ANTAGONIST)):
            ev, _ = activity_to_evidence(
                _activity(action_type=action, assay_type="F", standard_type="EC50"),
                target_id="T", compound_key="K", target_family="ion_channel",
            )
            assert ev.mechanism is expected
            assert ev.source_action_type == action


class TestMechanismScope:
    @pytest.mark.parametrize("record,expected", [
        (binding_antagonist(), "source_action_annotation_only"),
        (binding_agonist(), "source_action_annotation_only"),
        (binding_enzyme_inhibitor(), "source_action_annotation_only"),
        (functional_unknown(), "functional_effect_unknown"),
        (functional_agonist(), "functional_effect_supported"),
        (legacy_unknown(), "unclassified"),
    ])
    def test_scope(self, record, expected):
        assert record.mechanism_scope == expected

    def test_binding_only_without_action_is_binding_observation(self):
        rec = _rec(eid="E_bo", mechanism=Mechanism.BINDING_ONLY, source_action=None)
        assert rec.mechanism_scope == "binding_observation"

    def test_null_vs_unknown_functional_effect(self):
        binding = _rec(eid="E_b", functional_effect=None)
        functional = _rec(eid="E_f", assay_modality="functional",
                          mechanism=Mechanism.UNKNOWN, functional_effect="unknown")
        assert binding.functional_effect is None
        assert functional.functional_effect == "unknown"
        assert mechanism_scope_for(
            assay_modality="functional", functional_effect=None,
            mechanism="unknown", source_action_type=None,
        ) == "functional_effect_unknown"


class TestProfileConsumer:
    @pytest.mark.parametrize("records,expected", [
        ([binding_antagonist()], Mechanism.BINDING_ONLY),
        ([binding_agonist()], Mechanism.BINDING_ONLY),
        ([binding_enzyme_inhibitor()], Mechanism.BINDING_ONLY),
        ([functional_unknown()], Mechanism.UNKNOWN),
        ([functional_agonist()], Mechanism.AGONIST),
        ([binding_agonist(), functional_agonist()], Mechanism.AGONIST),
        ([binding_agonist(), functional_unknown()], Mechanism.UNKNOWN),
        ([legacy_unknown()], Mechanism.UNKNOWN),
    ])
    def test_dominant_mechanism_ignores_binding_source_annotations(self, records, expected):
        assert _dominant_mechanism(records) is expected

    def test_assessment_from_binding_annotation_does_not_claim_agonist(self):
        records = [binding_agonist()]
        dominant = _dominant_mechanism(records)
        assert dominant is Mechanism.BINDING_ONLY
        assessment = assess_evidence(records, mechanism=dominant)
        assert assessment.mechanism is Mechanism.BINDING_ONLY
        # Binding observation itself is assessable; no functional conclusion is made.
        assert assessment.mechanism is not Mechanism.AGONIST

    def test_build_profile_keeps_source_annotation_but_dominant_is_binding_only(self):
        structure = standardize("CCO", compute_tautomer=False)
        rec = binding_antagonist()
        profile = build_profile(
            structure=structure,
            compound_id="IK:TEST",
            target_records=[{
                "target_id": TARGET_GPCR, "gene_symbol": "HTR2A",
                "protein_name": "5-HT2A", "family": "gpcr",
                "subfamily": "serotonin", "systems": ["serotonergic"],
            }],
            predictions_by_model={},
            ensemble_results={},
            experimental=[rec],
            models_used=[],
        )
        target = profile.targets[0]
        assert target.assessment is not None
        assert target.assessment.mechanism is Mechanism.BINDING_ONLY
        assert target.experimental[0].source_action_type == "ANTAGONIST"
        payload = profile.to_dict()
        entry = payload["targets"][0]
        assert entry["experimental"][0]["source_action_type"] == "ANTAGONIST"
        assert entry["experimental"][0]["mechanism_scope"] == "source_action_annotation_only"
        assert entry["experimental"][0]["functional_effect"] is None
        assert entry["assessment"]["mechanism"] == "binding_only"


class TestMechanismGraphConsumer:
    def test_binding_annotation_edge_is_distinct_and_not_a_functional_effect(self):
        g = MechanismGraph()
        link_compound_evidence(g, compound_id="IK:TEST", evidence_records=[binding_agonist()])
        e = g.edges[0]
        assert e.relation == "source_action_annotation_on_binding_measurement"
        assert e.evidence["mechanism"] == "agonist"
        assert e.evidence["mechanism_scope"] == "source_action_annotation_only"
        assert e.evidence["source_action_type"] == "AGONIST"
        assert e.evidence["functional_effect"] is None
        assert "not an agonism" in e.confidence_statement
        assert "binding" in e.confidence_statement

    def test_binding_observation_and_functional_effect_use_different_relations(self):
        g = MechanismGraph()
        binding = _rec(eid="E_bo", mechanism=Mechanism.BINDING_ONLY, source_action=None)
        link_compound_evidence(
            g, compound_id="IK:TEST",
            evidence_records=[binding, functional_agonist()],
        )
        rels = {e.evidence["evidence_id"]: e.relation for e in g.edges}
        assert rels["E_bo"] == "experimentally_measured_binding_observation"
        assert rels["E_func_ago"] == "experimentally_reported_functional_effect"

    def test_functional_unknown_relation_does_not_claim_effect(self):
        g = MechanismGraph()
        link_compound_evidence(
            g, compound_id="IK:TEST", evidence_records=[functional_unknown()]
        )
        e = g.edges[0]
        assert e.relation == "experimentally_measured_functional_effect_unknown"
        assert e.evidence["functional_effect"] == "unknown"
        assert e.evidence["mechanism_scope"] == "functional_effect_unknown"

    def test_path_caveat_mentions_annotation(self):
        g = MechanismGraph()
        link_compound_evidence(g, compound_id="IK:TEST", evidence_records=[binding_agonist()])
        paths = g.paths_from("IK:TEST")
        assert paths
        assert any("source-level annotation" in p.caveat for p in paths)


class TestSQLiteSemanticIntegrity:
    def test_roundtrip_preserves_all_semantic_fields(self, tmp_path):
        store = EvidenceStore(tmp_path / "s.sqlite")
        records = [binding_antagonist(), binding_agonist(), binding_enzyme_inhibitor(),
                   functional_unknown(), functional_agonist(), legacy_unknown()]
        store.upsert_experimental(records)
        back = {r.evidence_id: r for r in store.experimental_for_compound("IK:TEST")}
        for rec in records:
            got = back[rec.evidence_id]
            assert got.source_action_type == rec.source_action_type
            assert got.target_family == rec.target_family
            assert got.assay_modality == rec.assay_modality
            assert got.functional_effect == rec.functional_effect
            assert got.mechanism is rec.mechanism
            assert got.mechanism_scope == rec.mechanism_scope
        assert back["E_bind_ant"].source_action_type == "ANTAGONIST"
        assert back["E_bind_ant"].functional_effect is None
        assert back["E_func_unk"].functional_effect == "unknown"
        assert back["E_func_ago"].functional_effect == "agonist"
        store.close()

    def test_legacy_database_is_migrated_in_place_without_fabrication(self, tmp_path):
        db = tmp_path / "legacy.sqlite"
        con = sqlite3.connect(db)
        con.executescript("""
            CREATE TABLE experimental_evidence (
                evidence_id TEXT PRIMARY KEY, compound_key TEXT NOT NULL, target_id TEXT NOT NULL,
                endpoint TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL,
                qualifier TEXT NOT NULL, mechanism TEXT NOT NULL, technique TEXT NOT NULL,
                assay_json TEXT NOT NULL, source TEXT NOT NULL, source_record_id TEXT NOT NULL,
                attribution_json TEXT NOT NULL, replication_group TEXT, publication_doi TEXT,
                publication_pmid TEXT, data_validity_comment TEXT, activity_comment TEXT,
                transform_chain_json TEXT NOT NULL, payload_hash TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );
        """)
        assay = AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING,
                             assay_type_raw="B").to_dict()
        con.execute(
            "INSERT INTO experimental_evidence VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("E_old", "IK:TEST", TARGET_GPCR, "ki", 5.0, "nM", "=", "antagonist",
             "radioligand_binding", json.dumps(assay), "chembl", "1", "{}", "DOC", None, None,
             None, None, "[]", "hash", "2026-01-01"),
        )
        con.commit()
        con.close()

        store = EvidenceStore(db)
        cols = {row[1] for row in store._conn.execute(
            "PRAGMA table_info(experimental_evidence)").fetchall()}
        for c in ("source_action_type", "target_family", "assay_modality",
                  "functional_effect", "semantic_schema_version"):
            assert c in cols
        rows = store.experimental_for_compound("IK:TEST")
        assert len(rows) == 1
        old = rows[0]
        assert old.mechanism is Mechanism.ANTAGONIST
        assert old.source_action_type is None
        assert old.target_family is None
        assert old.assay_modality is None
        assert old.functional_effect is None
        assert old.mechanism_scope == "unclassified"
        assert store._conn.execute(
            "SELECT semantic_schema_version FROM experimental_evidence WHERE evidence_id='E_old'"
        ).fetchone()[0] == 1
        # Reopening must be idempotent and preserve the legacy row.
        store.close()
        store2 = EvidenceStore(db)
        assert len(store2.experimental_for_compound("IK:TEST")) == 1
        store2.close()

    def test_new_row_after_migration_gets_version_2_and_fields(self, tmp_path):
        db = tmp_path / "migrate.sqlite"
        EvidenceStore(db).close()
        store = EvidenceStore(db)
        store.upsert_experimental([binding_antagonist()])
        row = store.experimental_for_compound("IK:TEST")[0]
        assert row.source_action_type == "ANTAGONIST"
        assert row.target_family == "gpcr"
        assert row.assay_modality == "binding"
        assert row.functional_effect is None
        assert store._conn.execute(
            "SELECT semantic_schema_version FROM experimental_evidence WHERE evidence_id=?",
            (row.evidence_id,),
        ).fetchone()[0] == 2
        store.close()


class TestLoaderPassesTargetFamily:
    def test_main_passes_registry_family_to_ingest(self, tmp_path, monkeypatch):
        spec = importlib.util.spec_from_file_location(
            "load_evidence_under_test", ROOT / "scripts" / "load_evidence.py"
        )
        le = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(le)
        seen: list[dict] = []

        def fake_ingest(**kwargs):
            seen.append(kwargs)
            return [], {}

        monkeypatch.setattr(le, "ingest_target", fake_ingest)
        monkeypatch.setattr(le, "DB", tmp_path / "load.sqlite")
        monkeypatch.setattr(sys, "argv", ["load_evidence.py", "--limit-targets", "1"])
        rc = le.main()
        assert rc == 0
        assert len(seen) == 1
        assert seen[0]["target_family"] == "gpcr"


class TestAPIConsumer:
    @pytest.fixture()
    def client(self, tmp_path):
        from fastapi.testclient import TestClient
        from np_core.api import main as api_main
        from np_core.targets.registry import TargetRegistry

        store = EvidenceStore(tmp_path / "api.sqlite")
        records = [binding_antagonist(), binding_agonist(), binding_enzyme_inhibitor(),
                   functional_unknown(), functional_agonist()]
        structure = standardize("CCO", compute_tautomer=False)
        key = compound_key(structure.inchikey, structure.canonical_smiles)
        for r in records:
            r.compound_id = key
        store.upsert_experimental(records)
        registry = TargetRegistry.load(ROOT / "data" / "targets" / "cns_targets.json")

        class RT:
            pass

        rt = RT()
        rt.registry = registry
        rt.store = store
        rt.models = {}
        rt.model_status = {}
        rt.dataset_manifest = None
        rt.ensemble = None
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(api_main, "get_runtime", lambda: rt)
        with TestClient(api_main.app) as c:
            yield c, key
        monkeypatch.undo()
        store.close()

    def test_profile_api_preserves_fields_and_scope(self, client):
        c, key = client
        r = c.post("/api/profile", json={
            "structure": "CCO", "targets": ["HTR2A"], "max_targets": 1,
            "max_experimental_per_target": 10,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        target = body["profile"]["targets"][0]
        by_id = {e["evidence_id"]: e for e in target["experimental"]}
        assert by_id["E_bind_ant"]["source_action_type"] == "ANTAGONIST"
        assert by_id["E_bind_ant"]["assay_modality"] == "binding"
        assert by_id["E_bind_ant"]["functional_effect"] is None
        assert by_id["E_bind_ant"]["mechanism_scope"] == "source_action_annotation_only"
        assert by_id["E_func_unk"]["functional_effect"] == "unknown"
        assert by_id["E_func_unk"]["mechanism_scope"] == "functional_effect_unknown"
        assert by_id["E_func_ago"]["functional_effect"] == "agonist"
        assert by_id["E_func_ago"]["mechanism_scope"] == "functional_effect_supported"
        # Mixed evidence: only the functional agonist is eligible; binding annotations do not win.
        assert target["assessment"]["mechanism"] == "agonist"

    def test_report_api_labels_annotation_and_separates_columns(self, client):
        c, _ = client
        r = c.post("/api/report", json={
            "structure": "CCO", "targets": ["HTR2A"], "max_targets": 1,
            "max_experimental_per_target": 10,
        })
        assert r.status_code == 200, r.text
        text = r.text
        assert "| endpoint | value | unit | qualifier | assay modality | source action annotation |" in text
        assert "functional effect | mechanism | evidential scope | technique | source | record |" in text
        assert "source annotation only" in text
        assert "source action annotation on a binding-category assay" in text
        assert "functional_effect_supported" in text
        assert "E_bind_ant" in text

    def test_mechanism_api_edges_carry_scope_and_annotation_fields(self, client):
        c, _ = client
        r = c.post("/api/mechanism", json={"structure": "CCO"})
        assert r.status_code == 200, r.text
        body = r.json()
        edges = [e for p in body["paths"] for e in p["edges"]]
        assert edges
        ann = [e for e in edges
               if e["relation"] == "source_action_annotation_on_binding_measurement"]
        assert ann, "binding source annotation edge missing"
        ev = ann[0]["evidence"]
        assert ev["mechanism_scope"] == "source_action_annotation_only"
        assert ev["source_action_type"] in ("ANTAGONIST", "AGONIST", "INHIBITOR")
        assert ev["functional_effect"] is None
        assert ev["assay_modality"] == "binding"

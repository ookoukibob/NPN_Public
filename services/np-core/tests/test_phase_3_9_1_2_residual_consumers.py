"""Phase 3.9.1.2 — residual consumer audit regression tests.

Pins the semantic behavior of active consumers that Phase 3.9.1.1 did not comprehensively audit:
the shared functional-effect eligibility helper, training label provenance (mechanisms vs
mechanism_scopes vs functional_effect_mechanisms), the dataset manifest scope distribution, and
the legacy SQLite upgrade/idempotency behavior. Tests use synthetic fixtures and one legacy local
dataset, never the user's database.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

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
from np_core.evidence.semantics import (  # noqa: E402
    is_functional_effect_record,
    mechanism_scope_for,
)
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

REGISTRY = ROOT / "data" / "targets" / "cns_targets.json"
TARGET_GPCR = "TGT_HTR2A_HUMAN"


def _rec(evidence_id: str, *, mechanism: Mechanism, modality: str | None,
         effect: str | None, action: str | None, family: str | None = "gpcr") -> ExperimentalEvidence:
    return ExperimentalEvidence(
        evidence_id=evidence_id,
        compound_id="IK:TEST",
        target_id=TARGET_GPCR,
        endpoint=Endpoint.KI,
        value=10.0,
        unit="nM",
        qualifier=Qualifier.EXACT,
        mechanism=mechanism,
        assay=AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING, assay_type_raw="B"),
        attribution=SourceAttribution(source="chembl", source_name="ChEMBL", record_id=evidence_id),
        source_action_type=action,
        target_family=family,
        assay_modality=modality,
        functional_effect=effect,
    )


def test_shared_functional_eligibility_helper_separates_all_scopes():
    supported = _rec("supported", mechanism=Mechanism.AGONIST, modality="functional",
                     effect="agonist", action="AGONIST")
    unknown = _rec("unknown", mechanism=Mechanism.UNKNOWN, modality="functional",
                   effect="unknown", action=None)
    binding = _rec("binding", mechanism=Mechanism.ANTAGONIST, modality="binding",
                   effect=None, action="ANTAGONIST")
    binding_only = _rec("binding_only", mechanism=Mechanism.BINDING_ONLY, modality="binding",
                        effect=None, action=None)
    legacy = _rec("legacy", mechanism=Mechanism.AGONIST, modality=None, effect=None, action=None)
    for record in (supported,):
        assert is_functional_effect_record(record) is True
    for record in (unknown, binding, binding_only, legacy):
        assert is_functional_effect_record(record) is False
    # dict form (used by label aggregation rows) agrees with the object form
    assert is_functional_effect_record({
        "assay_modality": "functional", "functional_effect": "agonist",
        "mechanism": "agonist", "source_action_type": "AGONIST",
    }) is True
    assert is_functional_effect_record({
        "assay_modality": "binding", "functional_effect": None,
        "mechanism": "antagonist", "source_action_type": "ANTAGONIST",
    }) is False


def test_profile_dominant_mechanism_uses_the_shared_rule(monkeypatch):
    """A binding source annotation must not win, even when the functional assay is unknown."""
    from np_core.profile import builder
    binding = _rec("binding", mechanism=Mechanism.ANTAGONIST, modality="binding",
                   effect=None, action="ANTAGONIST")
    functional_unknown = _rec("unknown", mechanism=Mechanism.UNKNOWN, modality="functional",
                              effect="unknown", action=None)
    assert builder._dominant_mechanism([binding, functional_unknown]) is Mechanism.UNKNOWN
    assert builder._dominant_mechanism([binding]) is Mechanism.BINDING_ONLY


class TestTrainingLabelProvenance:
    def _load(self):
        spec = importlib.util.spec_from_file_location("tm_3912", ROOT / "scripts" / "train_models.py")
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def test_legacy_dataset_without_semantic_fields_still_builds_labels(self):
        acts = pd.read_parquet(ROOT / "data" / "datasets" / "cns_chembl_v1.activities.parquet")
        tm = self._load()
        frame, _notes = tm.build_pairs(acts, max_targets=2, per_target=10, scheme="uniform",
                                       ratio=1.0, seed=0)
        assert {"mechanisms", "mechanism_scopes", "functional_effect_mechanisms"}.issubset(frame.columns)
        # The legacy v1 artifact has no assay_modality/functional_effect, so no record can be
        # claimed as a demonstrated functional effect.
        assert (frame["functional_effect_mechanisms"].fillna("") == "").all()

    def test_new_schema_keeps_binding_annotation_out_of_functional_effects(self):
        acts = pd.DataFrame([
            # binding assay with source ANTAGONIST -> annotation, not a functional effect
            {"target_id": TARGET_GPCR, "compound_key": "C1", "endpoint": "ki", "value": 10.0,
             "unit": "nM", "qualifier": "=", "activity_comment": "active",
             "assay_type": "B", "assay_modality": "binding", "mechanism": "antagonist",
             "source_action_type": "ANTAGONIST", "functional_effect": None,
             "canonical_smiles": "CCO", "mol_weight": 46.0, "clogp": -0.3, "tpsa": 20.0},
            # functional assay with explicit agonist -> functional effect
            {"target_id": TARGET_GPCR, "compound_key": "C2", "endpoint": "ec50", "value": 15.0,
             "unit": "nM", "qualifier": "=", "activity_comment": "active",
             "assay_type": "F", "assay_modality": "functional", "mechanism": "agonist",
             "source_action_type": "AGONIST", "functional_effect": "agonist",
             "canonical_smiles": "CCCO", "mol_weight": 60.1, "clogp": 0.2, "tpsa": 20.0},
        ])
        tm = self._load()
        frame, _notes = tm.build_pairs(acts, max_targets=1, per_target=10, scheme="none",
                                       ratio=0.0, seed=0)
        by_key = frame.set_index("compound_key")
        assert by_key.loc["C1", "mechanism_scopes"] == "source_action_annotation_only"
        assert by_key.loc["C1", "functional_effect_mechanisms"] == ""
        assert by_key.loc["C2", "mechanism_scopes"] == "functional_effect_supported"
        assert by_key.loc["C2", "functional_effect_mechanisms"] == "agonist"


class TestDatasetManifestSemanticDistribution:
    def test_scope_counts_use_shared_helper_not_mechanism_word(self):
        spec = importlib.util.spec_from_file_location(
            "build_cns_3912", ROOT / "scripts" / "build_cns_dataset.py"
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        frame = pd.DataFrame([
            {"assay_modality": "binding", "functional_effect": None,
             "mechanism": "antagonist", "source_action_type": "ANTAGONIST"},
            {"assay_modality": "functional", "functional_effect": "agonist",
             "mechanism": "agonist", "source_action_type": "AGONIST"},
            {"assay_modality": "functional", "functional_effect": "unknown",
             "mechanism": "unknown", "source_action_type": None},
            {"assay_modality": "binding", "functional_effect": None,
             "mechanism": "binding_only", "source_action_type": None},
        ])
        assert module._scope_counts(frame) == {
            "binding_observation": 1,
            "functional_effect_supported": 1,
            "functional_effect_unknown": 1,
            "source_action_annotation_only": 1,
        }
        # legacy frame without semantic fields -> explicit empty map, never a guessed scope
        legacy = pd.DataFrame([{"mechanism": "agonist"}])
        assert module._scope_counts(legacy) == {}

    def test_api_manifest_projection_keeps_scope_distribution(self):
        from np_core.api import schemas
        out = schemas.sanitize_dataset_manifest({
            "dataset_id": "d", "per_mechanism": {"agonist": 2},
            "per_mechanism_scope": {"functional_effect_supported": 1,
                                    "source_action_annotation_only": 1},
            "mechanism_scope_note": "scope describes how mechanism may be read",
        })
        assert out["per_mechanism_scope"] == {
            "functional_effect_supported": 1, "source_action_annotation_only": 1,
        }
        assert out["projection_status"] == "complete"
        # a poisoned scope key is rejected, not silently admitted
        bad = schemas.sanitize_dataset_manifest({
            "dataset_id": "d",
            "per_mechanism_scope": {"functional_effect_supported": 1, "invented_scope": 2},
        })
        assert bad["projection_status"] == "partial"
        assert "invented_scope" not in bad["per_mechanism_scope"]


class TestLegacySQLiteUpgrade:
    def _legacy_db(self, path: Path) -> None:
        con = sqlite3.connect(path)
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
            INSERT INTO experimental_evidence VALUES(
                'E_old','IK:TEST','TGT_HTR2A_HUMAN','ki',5.0,'nM','=','antagonist',
                'radioligand_binding','{}','chembl','1','{}','DOC',NULL,NULL,NULL,NULL,'[]',
                'hash','2026-01-01'
            );
        """)
        con.commit()
        con.close()

    def test_legacy_rows_are_unclassified_and_never_enter_functional_aggregation(self, tmp_path):
        from np_core.profile.builder import _dominant_mechanism
        db = tmp_path / "legacy.sqlite"
        self._legacy_db(db)
        store = EvidenceStore(db)
        rows = store.experimental_for_compound("IK:TEST")
        assert len(rows) == 1
        row = rows[0]
        assert row.mechanism is Mechanism.ANTAGONIST
        assert row.mechanism_scope == "unclassified"
        assert not is_functional_effect_record(row)
        assert _dominant_mechanism(rows) is Mechanism.UNKNOWN
        assert store.semantic_version_counts() == {1: 1}
        store.close()

    def test_upsert_is_idempotent_and_preserves_legacy_row_until_reingested(self, tmp_path):
        from np_core.evidence.model import AssayContext, AssayTechnique, SourceAttribution
        db = tmp_path / "legacy.sqlite"
        self._legacy_db(db)
        store = EvidenceStore(db)
        # Same evidence_id as the legacy row: a re-ingested current record replaces that one row,
        # not duplicates it, and becomes version 2 with semantic fields populated.
        new = ExperimentalEvidence(
            evidence_id="E_old", compound_id="IK:TEST", target_id=TARGET_GPCR,
            endpoint=Endpoint.KI, value=5.0, unit="nM", qualifier=Qualifier.EXACT,
            mechanism=Mechanism.ANTAGONIST,
            assay=AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING, assay_type_raw="B"),
            attribution=SourceAttribution(source="chembl", source_name="ChEMBL", record_id="1"),
            source_action_type="ANTAGONIST", target_family="gpcr",
            assay_modality="binding", functional_effect=None,
        )
        store.upsert_experimental([new])
        store.upsert_experimental([new])
        rows = store.experimental_for_compound("IK:TEST")
        assert len(rows) == 1
        assert store.semantic_version_counts() == {2: 1}
        assert rows[0].mechanism_scope == "source_action_annotation_only"
        assert rows[0].source_action_type == "ANTAGONIST"
        store.close()

    def test_migration_is_transactional_and_repeatable(self, tmp_path):
        db = tmp_path / "legacy.sqlite"
        self._legacy_db(db)
        store = EvidenceStore(db)
        # Second open is a no-op; counts and version remain unchanged.
        before = store.semantic_version_counts()
        store.close()
        store2 = EvidenceStore(db)
        assert store2.semantic_version_counts() == before == {1: 1}
        store2.close()

    def test_upsert_targets_refreshes_all_metadata(self, tmp_path):
        registry = TargetRegistry.load(REGISTRY)
        target = registry.records[0]
        store = EvidenceStore(tmp_path / "t.sqlite")
        store.upsert_targets([target], registry_version="v1")
        # Simulate an older registry row with stale family/gene symbol and re-upsert the current one.
        store._conn.execute(
            "UPDATE target SET family='stale', gene_symbol='STALE' WHERE target_id=?",
            (target.target_id,),
        )
        store._conn.commit()
        store.upsert_targets([target], registry_version="v2")
        row = store.get_target(target.target_id)
        assert row["family"] == target.family
        assert row["gene_symbol"] == target.gene_symbol
        assert row["registry_version"] == "v2"
        store.close()

    def test_loader_has_explicit_db_option_and_summary(self):
        source = (ROOT / "scripts" / "load_evidence.py").read_text(encoding="utf-8")
        assert "--db" in source
        assert "semantic_schema_version counts" in source
        assert "before=" in source


class TestLoaderPartialFailure:
    def test_loader_returns_nonzero_when_a_target_fails(self, tmp_path, monkeypatch):
        spec = importlib.util.spec_from_file_location(
            "load_evidence_fail", ROOT / "scripts" / "load_evidence.py"
        )
        le = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(le)

        def failing(**kwargs):
            raise RuntimeError("cache miss")

        monkeypatch.setattr(le, "ingest_target", failing)
        monkeypatch.setattr(sys, "argv", ["load_evidence.py", "--limit-targets", "1",
                                          "--db", str(tmp_path / "partial.sqlite")])
        assert le.main() == 1

    def test_loader_accepts_an_explicit_db_path_without_touching_default(self, tmp_path, monkeypatch):
        spec = importlib.util.spec_from_file_location(
            "load_evidence_db", ROOT / "scripts" / "load_evidence.py"
        )
        le = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(le)
        target_db = tmp_path / "explicit.sqlite"
        monkeypatch.setattr(sys, "argv", ["load_evidence.py", "--limit-targets", "1",
                                          "--db", str(target_db)])
        monkeypatch.setattr(le, "ingest_target", lambda **kwargs: ([], {}))
        assert le.main() == 0
        assert target_db.exists()


class TestLegacyManifestCompatibility:
    def test_legacy_manifest_without_scope_fields_still_projects_complete(self):
        from np_core.api import schemas
        out = schemas.sanitize_dataset_manifest({
            "dataset_id": "cns_chembl_v1",
            "per_mechanism": {"binding_only": 1, "unknown": 1},
            "n_rows": 2,
        })
        assert out["projection_status"] == "complete"
        assert "per_mechanism_scope" not in out
        assert out["per_mechanism"] == {"binding_only": 1, "unknown": 1}

    def test_real_training_manifest_is_projected_without_scope_fabrication(self):
        from np_core.api import schemas
        manifest = json.loads(
            (ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
        )
        out = schemas.sanitize_dataset_manifest(manifest)
        assert out["projection_status"] == "complete", out.get("omitted_fields")
        # The tracked v1 manifest predates the scope distribution; projection must not invent it.
        if "per_mechanism_scope" not in manifest:
            assert "per_mechanism_scope" not in out
        assert "per_mechanism" in out

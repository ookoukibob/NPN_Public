"""Phase 3.9.7 contract tests: technique, endpoint, target namespace, quarantine, chain.

Every test pins one semantic decision introduced by Phase 3.9.7. Synthetic
fixtures are minimal and test-shaped; snapshot-backed assertions use the frozen
cache when present.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench import candidate_reconstruction as cr  # noqa: E402
from np_core.bench import compatibility as compat  # noqa: E402
from np_core.bench import versioning as ver  # noqa: E402
from np_core.data import technique as tech  # noqa: E402
from np_core.data.chembl import activity_to_evidence, evidence_to_frame  # noqa: E402
from np_core.evidence.model import AssayTechnique, Mechanism  # noqa: E402
from np_core.targets.identity import (  # noqa: E402
    TargetIdentityStatus,
    resolve_target_identity,
)
from np_core.targets.registry import TargetRecord  # noqa: E402


def _activity(**overrides):
    base = {
        "activity_id": 900001,
        "assay_chembl_id": "CHEMBL_ASSAY",
        "assay_description": "generic binding assay with no method phrase",
        "assay_type": "B",
        "target_chembl_id": "CHEMBL214",
        "target_organism": "Homo sapiens",
        "standard_type": "Ki",
        "standard_value": "10.0",
        "standard_units": "nM",
        "standard_relation": "=",
        "document_chembl_id": "CHEMBL_DOC",
        "canonical_smiles": "CCO",
        "action_type": None,
        "bao_label": "single protein format",
        "activity_comment": None,
        "data_validity_comment": None,
        "assay_variant_mutation": None,
        "record_id": 1,
        "src_id": 1,
        "target_pref_name": "Test target",
        "molecule_chembl_id": "CHEMBL_MOL",
    }
    base.update(overrides)
    return base


class TestTechniqueIsEvidenceFirst:
    def test_generic_binding_assay_is_unknown_not_filter_binding(self):
        d = tech.classify_technique(_activity(assay_type="B", assay_description="Binding assay"))
        assert d.technique is AssayTechnique.UNKNOWN
        assert "no_explicit_method" in d.basis
        ev, reason = activity_to_evidence(_activity(), target_id="TGT_X", compound_key="K")
        assert reason == ""
        assert ev.assay.technique is AssayTechnique.UNKNOWN
        assert ev.assay.technique_basis

    def test_generic_functional_assay_is_unknown_not_phenotypic(self):
        d = tech.classify_technique(
            _activity(assay_type="F", assay_description="Functional assay, no keyword")
        )
        assert d.technique is AssayTechnique.UNKNOWN

    @pytest.mark.parametrize(
        "description,expected",
        [
            ("Radioligand binding assay at 5-HT1A", AssayTechnique.RADIOLIGAND_BINDING),
            ("Filter binding assay", AssayTechnique.FILTER_BINDING),
            ("Scintillation proximity assay", AssayTechnique.SPA_BINDING),
            ("FRET binding assay", AssayTechnique.FRET_BINDING),
            ("CAMP accumulation assay", AssayTechnique.FUNCTIONAL_CAMP),
            ("Calcium mobilization assay", AssayTechnique.FUNCTIONAL_CALCIUM),
            ("Beta-arrestin recruitment", AssayTechnique.FUNCTIONAL_ARRESTIN),
            ("GTPgammaS binding", AssayTechnique.FUNCTIONAL_GTP_GAMMA_S),
            ("Whole-cell patch clamp electrophysiology", AssayTechnique.ELECTROPHYSIOLOGY),
            ("Transporter uptake assay", AssayTechnique.TRANSPORTER_UPTAKE),
            ("Transporter release assay", AssayTechnique.TRANSPORTER_RELEASE),
        ],
    )
    def test_explicit_method_phrases_are_classified(self, description, expected):
        assert tech.classify_technique(_activity(assay_description=description)).technique is expected

    def test_negated_method_phrase_is_not_claimed(self):
        d = tech.classify_technique(
            _activity(assay_description="assay not using radioligand displacement")
        )
        assert d.technique is AssayTechnique.UNKNOWN

    def test_assay_type_alone_never_names_a_technique(self):
        for assay_type in ("B", "F", "A", "T", "P", "U", "", None):
            d = tech.classify_technique(_activity(assay_type=assay_type, assay_description=""))
            assert d.technique is AssayTechnique.UNKNOWN


class TestEndpointContract:
    def test_acquisition_default_is_not_widened(self):
        assert tech.ACQUISITION_DEFAULT_ENDPOINTS == ("Ki", "Kd", "IC50", "EC50")

    def test_parser_capability_is_wider_than_acquisition(self):
        supported = set(tech.parser_supported_endpoints())
        assert set(tech.ACQUISITION_DEFAULT_ENDPOINTS) <= supported
        assert {"AC50", "Potency", "Emax", "% inhibition", "% activation"} <= supported
        assert tech.CANDIDATE_STAGE_ENDPOINT_FILTER == "none"


class _FakeRegistry:
    def __init__(self, records):
        self.records = records


def _record(target_id="TGT_HTR1A_HUMAN", chembl_target_id="CHEMBL214", family="gpcr"):
    return TargetRecord(
        target_id=target_id, gene_symbol="HTR1A", protein_name="5-HT1A",
        family=family, subfamily="serotonin", organism="Homo sapiens", taxid=9606,
        chembl_target_id=chembl_target_id,
    )


class TestTargetNamespace:
    def test_unique_match_returns_internal_target_id(self):
        reg = _FakeRegistry([_record()])
        ident = resolve_target_identity("CHEMBL214", reg)
        assert ident.status is TargetIdentityStatus.RESOLVED
        assert ident.target_id == "TGT_HTR1A_HUMAN"
        assert ident.target_chembl_id == "CHEMBL214"

    def test_no_match_is_unresolved_and_never_keeps_chembl_as_target_id(self):
        ident = resolve_target_identity("CHEMBL999999", _FakeRegistry([_record()]))
        assert ident.status is TargetIdentityStatus.UNRESOLVED
        assert ident.target_id is None
        assert ident.target_chembl_id == "CHEMBL999999"

    def test_duplicate_registry_entries_are_ambiguous_not_first_hit(self):
        reg = _FakeRegistry([
            _record("TGT_A", "CHEMBL214"),
            _record("TGT_B", "CHEMBL214", family="gpcr"),
        ])
        ident = resolve_target_identity("CHEMBL214", reg)
        assert ident.status is TargetIdentityStatus.AMBIGUOUS
        assert ident.target_id is None
        assert ident.candidates == ("TGT_A", "TGT_B")

    @pytest.mark.parametrize("value", [None, "", "not-a-chembl-id", "CHEMBL", "CHEMBLABC"])
    def test_missing_or_malformed_is_rejected(self, value):
        ident = resolve_target_identity(value, _FakeRegistry([_record()]))
        assert ident.status is TargetIdentityStatus.REJECTED
        assert ident.target_id is None

    def test_converter_never_promotes_chembl_target_id_into_target_id(self):
        ev, reason = activity_to_evidence(
            _activity(target_chembl_id="CHEMBL214"),
            target_id="CHEMBL214", compound_key="K",
        )
        assert reason == ""
        assert ev.target_id is None
        assert ev.target_chembl_id == "CHEMBL214"
        assert ev.target_identity_status == "UNRESOLVED"

    def test_historical_schema_adapter_preserves_legacy_id(self):
        frame = pd.DataFrame({
            "target_id": ["CHEMBL214"], "target_family": ["gpcr"],
            "activity_id": ["1"],
        })
        adapted, info = compat.adapt_candidate_frame(frame, schema_version="cns-candidate-1.1.0")
        assert info["adapter"] == "legacy-chembl-target-id-to-canonical"
        assert adapted.loc[0, "target_chembl_id"] == "CHEMBL214"
        assert pd.isna(adapted.loc[0, "target_id"]) or adapted.loc[0, "target_id"] is None
        assert adapted.loc[0, "target_identity_status"] == "UNRESOLVED"

    def test_canonical_schema_passthrough_does_not_rewrite(self):
        frame = pd.DataFrame({
            "target_id": ["TGT_HTR1A_HUMAN"], "target_chembl_id": ["CHEMBL214"],
            "target_identity_status": ["RESOLVED"],
        })
        adapted, info = compat.adapt_candidate_frame(frame, schema_version="cns-candidate-2.0.0")
        assert info["adapter"] == "canonical-passthrough"
        assert adapted.loc[0, "target_id"] == "TGT_HTR1A_HUMAN"

    def test_versions_move_and_historical_supported(self):
        assert ver.SCHEMA_VERSION == "cns-candidate-2.0.0"
        assert ver.SEMANTIC_CONTRACT_VERSION == "cns-semantics-2.1.0"
        assert ver.TRANSFORMATION_VERSION == "cns-transform-2.1.0"
        for v in ("1.0.0", "1.1.0"):
            assert f"cns-candidate-{v}" in ver.SUPPORTED_SCHEMA_VERSIONS
        for v in ("1.1.0", "1.2.0", "1.3.0"):
            assert f"cns-semantics-{v}" in ver.SUPPORTED_SEMANTIC_VERSIONS
            assert f"cns-transform-{v}" in ver.SUPPORTED_TRANSFORMATION_VERSIONS


class TestQuarantinePreservesProvenance:
    def test_quarantined_row_carries_full_raw_activity_json(self):
        payload = _activity(
            activity_id=777, standard_value=None, standard_text_value="Not Active",
            activity_comment="Not Determined", bao_endpoint="BAO_0000188",
            src_id=42, record_id=99, data_validity_comment="Potential missing data",
            target_chembl_id="CHEMBL214",
        )
        row = cr._row_from_dropped(payload, "no_value")
        assert json.loads(row["raw_activity_json"]) == payload
        assert row["measurement_present"] is False
        assert row["disposition"] == "QUARANTINED_UNRESOLVED_SEMANTICS"
        assert row["endpoint_raw"] == "Ki"
        # endpoint is the parsed endpoint label (the label is known even though the
        # measurement value is not); unit is null because no measurement was formed.
        assert row["endpoint"] == "ki"
        assert row["units_raw"] == "nM"
        assert row["unit"] is None
        assert row["value"] is None
        assert row["standard_text_value"] == "Not Active"
        assert row["standard_text_value_normalized"] == "Not Active"
        assert row["text_value"] is None
        assert row["source_record_id_secondary"] == "99"
        assert row["bao_endpoint"] == "BAO_0000188"
        assert row["src_id"] == "42"
        assert row["activity_comment_raw"] == "Not Determined"
        assert row["activity_comment"] == "Not Determined"
        assert row["target_chembl_id"] == "CHEMBL214"
        assert row["target_id"] is None
        assert row["target_identity_status"] == "UNRESOLVED"

    def test_quarantine_row_has_same_required_fields_as_accepted_row(self):
        payload = _activity(activity_id=778, standard_value=None)
        dropped_row = cr._row_from_dropped(payload, "no_value")
        ev, reason = activity_to_evidence(
            _activity(activity_id=779), target_id="TGT_X", compound_key="K"
        )
        assert reason == ""
        accepted = evidence_to_frame([ev]).to_dict("records")[0]
        # candidate-level columns set by build_candidate_frame
        accepted["measurement_present"] = True
        accepted["disposition"] = "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"
        accepted["drop_reason"] = None
        for col in ver.REQUIRED_COLUMNS:
            assert col in dropped_row, f"quarantined row lacks required column {col}"
            assert col in accepted, f"accepted row lacks required column {col}"

    def test_quarantined_text_values_are_not_destroyed(self):
        payload = _activity(
            activity_id=780, standard_value=None, standard_text_value="Not active",
            text_value="Not Active", activity_comment="nan",
        )
        row = cr._row_from_dropped(payload, "no_value")
        assert row["standard_text_value"] == "Not active"
        assert row["text_value"] == "Not Active"
        assert row["activity_comment_raw"] == "nan"
        assert row["activity_comment"] is None


def _endpoint_contract(observed=("Ki",)):
    return {
        "technique_classifier_version": tech.TECHNIQUE_CLASSIFIER_VERSION,
        "source_acquisition_filter": {
            "standard_types": list(tech.ACQUISITION_DEFAULT_ENDPOINTS),
            "source_parameter": "standard_type__in",
            "applied_at": "source_acquisition",
        },
        "candidate_stage_endpoint_filter": {"mode": "none"},
        "parser_supported_endpoints": {"endpoints": tech.parser_supported_endpoints()},
        "source_coverage_limitations": {
            "observed_cached_standard_types": list(observed),
            "not_acquired_in_this_snapshot": sorted(
                set(tech.parser_supported_endpoints())
                - set(tech.ACQUISITION_DEFAULT_ENDPOINTS)
            ),
        },
    }


CLEAN_BUILDER = {
    "commit": "a" * 40,
    "verifiable": True,
    "tree_dirty": False,
    "dirty_paths": [],
    "platform": "test",
    "python": "3.12",
    "note": "test builder",
}


def _minimal_frame():
    data = {col: [None] for col in ver.REQUIRED_COLUMNS}
    data.update({
        "source_record_id": ["1"],
        "activity_id": ["1"],
        "compound_key": ["K"],
        "target_id": ["TGT_HTR1A_HUMAN"],
        "target_chembl_id": ["CHEMBL214"],
        "target_identity_status": ["RESOLVED"],
        "target_identity_rule": ["registry_exact_unique"],
        "endpoint": ["ki"],
        "endpoint_raw": ["Ki"],
        "value": [10.0],
        "unit": ["nM"],
        "qualifier": ["="],
        "disposition": ["CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"],
        "measurement_present": [True],
        "technique": ["unknown"],
        "technique_basis": ["no_explicit_method_phrase_in_assay_description"],
        "assay_type": ["B"],
        "assay_description": ["generic assay"],
        "assay_chembl_id": ["CHEMBL_ASSAY"],
        "document_chembl_id": ["CHEMBL_DOC"],
        "target_organism": ["Homo sapiens"],
        "raw_activity_json": ['{"activity_id":1,"standard_type":"Ki"}'],
    })
    return pd.DataFrame(data)


def _write(tmp_path, dataset_id="cns_chembl_candidate_vnext_test", frame=None, **overrides):
    frame = _minimal_frame() if frame is None else frame
    kwargs = dict(
        dataset_id=dataset_id,
        staging_root=tmp_path / dataset_id,
        source_snapshot={"kind": "test", "cache_id": "chembl-snapshot-20261201T075425Z"},
        extraction={"version": "test", "endpoint_filter": "none"},
        summary={"rows_total": len(frame)},
        builder_identity=dict(CLEAN_BUILDER),
        endpoint_contract=_endpoint_contract(),
    )
    kwargs.update(overrides)
    return cr.write_candidate(frame, **kwargs)


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_candidate_artifact.py"), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=ROOT, timeout=120, check=False,
    )


class TestUnifiedArtifactVerification:
    def test_valid_chain_passes_component_and_cli(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        assert cr.verify_candidate(ds, tmp_path) == []
        r = _run_cli("--dataset-id", ds, "--root", str(tmp_path))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "VERIFICATION PASSED" in r.stdout
        assert "dataset      :" in r.stdout
        assert "manifest     :" in r.stdout
        assert "declaration  :" in r.stdout
        assert "artifact     :" in r.stdout
        assert "versions:" in r.stdout
        assert "endpoint contract:" in r.stdout

    def test_cli_requires_explicit_dataset_id(self, tmp_path):
        r = _run_cli("--root", str(tmp_path))
        assert r.returncode != 0
        assert "required" in (r.stderr + r.stdout).lower()

    def test_missing_pointer_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        (tmp_path / ds / "pointer.json").unlink()
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("pointer missing" in p for p in problems)

    def test_missing_manifest_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        (tmp_path / ds / f"{ds}.manifest.json").unlink()
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("manifest missing" in p for p in problems)

    def test_missing_declaration_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        (tmp_path / ds / "version_declaration.json").unlink()
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("version_declaration missing" in p for p in problems)

    def test_missing_artifact_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        (tmp_path / ds / f"{ds}.activities.parquet").unlink()
        r = _run_cli("--dataset-id", ds, "--root", str(tmp_path))
        assert r.returncode != 0
        assert "ARTIFACT MISSING" in r.stdout

    def test_corrupted_artifact_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / f"{ds}.activities.parquet"
        b = bytearray(p.read_bytes())
        b[0] ^= 0xFF
        p.write_bytes(bytes(b))
        r = _run_cli("--dataset-id", ds, "--root", str(tmp_path))
        assert r.returncode != 0
        out = (r.stdout + r.stderr).lower()
        assert "sha256 mismatch" in out or "parquet" in out

    def test_pointer_manifest_sha_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / "pointer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["manifest_sha256"] = "0" * 64
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("pointer manifest_sha256" in x for x in problems)

    def test_declaration_manifest_sha_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / "version_declaration.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["manifest_sha256"] = "1" * 64
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("version_declaration manifest_sha256" in x for x in problems)

    def test_pointer_version_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / "pointer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["semantic_contract_version"] = "cns-semantics-1.3.0"
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("pointer semantic_contract_version" in x for x in problems)

    def test_pointer_dataset_id_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / "pointer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["dataset_id"] = "other_dataset"
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("pointer dataset_id" in x for x in problems)

    def test_manifest_content_sha_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        _write(tmp_path, ds)
        p = tmp_path / ds / f"{ds}.manifest.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["content_sha256"] = "2" * 64
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("content digest mismatch" in x for x in problems)

    def test_canonical_target_id_with_chembl_value_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        frame = _minimal_frame()
        frame["target_id"] = ["CHEMBL214"]
        _write(tmp_path, ds, frame=frame)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("target_id contains ChEMBL" in x for x in problems)

    def test_unresolved_status_with_target_id_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        frame = _minimal_frame()
        frame["target_identity_status"] = ["UNRESOLVED"]
        _write(tmp_path, ds, frame=frame)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("unresolved/ambiguous/rejected" in x for x in problems)

    def test_endpoint_contract_missing_key_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        contract = _endpoint_contract()
        del contract["source_coverage_limitations"]
        _write(tmp_path, ds, endpoint_contract=contract)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("endpoint_contract lacks required key" in x for x in problems)

    def test_endpoint_contract_widened_acquisition_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        contract = _endpoint_contract()
        contract["source_acquisition_filter"]["standard_types"] = ["Ki", "Kd", "IC50", "EC50", "AC50"]
        _write(tmp_path, ds, endpoint_contract=contract)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("source_acquisition_filter.standard_types" in x for x in problems)

    def test_endpoint_observed_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        contract = _endpoint_contract(observed=("Ki", "Kd"))
        _write(tmp_path, ds, endpoint_contract=contract)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("observed_cached_standard_types" in x for x in problems)

    def test_label_column_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_test"
        frame = _minimal_frame()
        frame["label"] = [1]
        _write(tmp_path, ds, frame=frame)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("label" in x for x in problems)


class TestVNextCandidateArtifact:
    DATASET = "cns_chembl_candidate_vnext_20261225"

    @pytest.fixture(scope="class")
    def artifact_dir(self):
        d = ROOT / "data" / "candidates" / self.DATASET
        if not (d / f"{self.DATASET}.activities.parquet").exists():
            pytest.skip("vNext candidate artifact not present in this checkout")
        return d

    def test_vnext_chain_verifies(self, artifact_dir):
        problems = cr.verify_candidate(self.DATASET, ROOT / "data" / "candidates")
        assert problems == []

    def test_vnext_manifest_declares_canonical_versions_and_endpoint_contract(self, artifact_dir):
        manifest = json.loads(
            (artifact_dir / f"{self.DATASET}.manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["schema_version"] == "cns-candidate-2.0.0"
        assert manifest["semantic_contract_version"] == "cns-semantics-2.0.0"
        assert manifest["transformation_version"] == "cns-transform-2.0.0"
        assert manifest["dataset_status"] == "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING"
        ec = manifest["endpoint_contract"]
        assert ec["source_acquisition_filter"]["standard_types"] == ["Ki", "Kd", "IC50", "EC50"]
        assert ec["candidate_stage_endpoint_filter"]["mode"] == "none"
        assert "AC50" in ec["parser_supported_endpoints"]["endpoints"]
        assert ec["source_coverage_limitations"]["observed_cached_standard_types"] == [
            "EC50", "IC50", "Kd", "Ki"
        ]
        assert "AC50" in ec["source_coverage_limitations"]["not_acquired_in_this_snapshot"]

    def test_vnext_rows_use_canonical_target_namespace(self, artifact_dir):
        frame = pd.read_parquet(artifact_dir / f"{self.DATASET}.activities.parquet",
                                columns=["target_id", "target_chembl_id", "target_identity_status"])
        assert len(frame) == 548827
        assert set(frame["target_identity_status"]) == {"RESOLVED"}
        assert frame["target_id"].str.startswith("TGT_").all()
        assert frame["target_chembl_id"].str.startswith("CHEMBL").all()
        assert not frame["target_id"].str.match(r"^CHEMBL\d+$").any()

    def test_vnext_quarantine_preserves_raw_and_has_no_measurement(self, artifact_dir):
        frame = pd.read_parquet(
            artifact_dir / f"{self.DATASET}.activities.parquet",
            columns=["measurement_present", "raw_activity_json", "endpoint_raw", "unit",
                     "value", "standard_text_value", "text_value", "src_id", "record_id"
                     if False else "source_record_id_secondary"],
        )
        q = frame[~frame["measurement_present"].astype(bool)]
        assert len(q) == 80275
        assert q["raw_activity_json"].notna().all()
        assert q["unit"].isna().all()
        assert q["value"].isna().all()
        # raw source fields are still present on quarantined rows
        assert q["endpoint_raw"].notna().all()
        assert q["source_record_id_secondary"].notna().any()
        # spot-check raw JSON can be parsed and contains the original standard_type
        sample = json.loads(q.iloc[0]["raw_activity_json"])
        assert {"activity_id", "standard_type", "target_chembl_id"} <= set(sample)

    def test_vnext_technique_uses_unknown_for_generic_assays(self, artifact_dir):
        frame = pd.read_parquet(
            artifact_dir / f"{self.DATASET}.activities.parquet",
            columns=["assay_type", "technique", "technique_basis"],
        )
        generic_binding = frame[(frame["assay_type"] == "B") & frame["technique"].isna()]
        assert generic_binding.empty
        counts = frame["technique"].value_counts().to_dict()
        assert counts["unknown"] > 0
        # historical over-inference: filter_binding was 316,289; with evidence-first
        # classification explicit filter-binding descriptions only remain
        assert counts.get("filter_binding", 0) < 1000
        assert counts.get("phenotypic", 0) == 0
        assert frame["technique_basis"].notna().all()


class TestR1TechniqueBoundaryAndAmbiguity:
    def test_radioactive_alone_is_not_radioligand_binding(self):
        d = tech.classify_technique(_activity(assay_type="B", assay_description="radioactive assay"))
        assert d.technique is AssayTechnique.UNKNOWN

    def test_traceless_alone_is_not_fret(self):
        d = tech.classify_technique(_activity(assay_description="traceless assay"))
        assert d.technique is AssayTechnique.UNKNOWN

    def test_fret_at_start_of_description_is_detected(self):
        d = tech.classify_technique(_activity(assay_description="FRET binding assay at 5-HT1A"))
        assert d.technique is AssayTechnique.FRET_BINDING

    def test_conflicting_technique_cues_return_unknown(self):
        d = tech.classify_technique(
            _activity(assay_description="radioligand binding with calcium mobilization readout")
        )
        assert d.technique is AssayTechnique.UNKNOWN
        assert "ambiguous_conflicting_technique_cues" in d.basis

    def test_gcamp_and_enzyme_activity_have_explicit_rules(self):
        assert tech.classify_technique(
            _activity(assay_description="GCaMP6 calcium sensor assay")
        ).technique is AssayTechnique.FUNCTIONAL_GCAMP
        assert tech.classify_technique(
            _activity(assay_description="enzyme activity assay with substrate")
        ).technique is AssayTechnique.ENZYME_ACTIVITY

    def test_phenotypic_is_declared_unsupported_not_guessed(self):
        assert AssayTechnique.PHENOTYPIC in tech.UNSUPPORTED_TECHNIQUES
        d = tech.classify_technique(_activity(assay_type="F", assay_description="phenotypic screen"))
        assert d.technique is AssayTechnique.UNKNOWN

    def test_every_supported_has_positive_and_negative_case(self):
        positives = {
            AssayTechnique.RADIOLIGAND_BINDING: "radioligand binding assay",
            AssayTechnique.FILTER_BINDING: "filter binding assay",
            AssayTechnique.SPA_BINDING: "scintillation proximity assay",
            AssayTechnique.FRET_BINDING: "time-resolved FRET assay",
            AssayTechnique.FUNCTIONAL_CAMP: "cAMP accumulation assay",
            AssayTechnique.FUNCTIONAL_CALCIUM: "calcium flux assay",
            AssayTechnique.FUNCTIONAL_GCAMP: "GCaMP6 assay",
            AssayTechnique.FUNCTIONAL_ARRESTIN: "beta-arrestin recruitment",
            AssayTechnique.FUNCTIONAL_GTP_GAMMA_S: "GTPgammaS binding",
            AssayTechnique.ELECTROPHYSIOLOGY: "whole-cell patch clamp",
            AssayTechnique.TRANSPORTER_UPTAKE: "transporter uptake assay",
            AssayTechnique.TRANSPORTER_RELEASE: "transporter release assay",
            AssayTechnique.ENZYME_ACTIVITY: "enzyme activity assay",
        }
        assert set(positives) == set(tech.SUPPORTED_TECHNIQUES)
        for technique, phrase in positives.items():
            assert tech.classify_technique(_activity(assay_description=phrase)).technique is technique
            assert tech.classify_technique(_activity(assay_description="generic assay")).technique is AssayTechnique.UNKNOWN
        assert tech.UNSUPPORTED_TECHNIQUES == frozenset({AssayTechnique.PHENOTYPIC})


class TestR1DirectnessModalityBoundary:
    def _rec(self, technique, modality, mechanism=Mechanism.BINDING_ONLY):
        from np_core.evidence.model import ExperimentalEvidence, AssayContext, Endpoint, Qualifier, SourceAttribution
        return ExperimentalEvidence(
            evidence_id=f"E_{technique}_{modality}",
            compound_id="K",
            target_id="TGT_X",
            endpoint=Endpoint.KI,
            value=10.0,
            unit="nM",
            qualifier=Qualifier.EXACT,
            mechanism=mechanism,
            assay=AssayContext(technique=technique, assay_type_raw=modality),
            attribution=SourceAttribution(source="t", source_name="t", record_id="1", license_notice="x"),
            replication_group="G",
            assay_modality={"B": "binding", "F": "functional"}.get(modality, "unknown"),
        )

    def test_unknown_technique_generic_binding_is_modality_level_not_technique(self):
        from np_core.evidence.scoring import directness
        r = self._rec(AssayTechnique.UNKNOWN, "B")
        d = directness([r], Mechanism.BINDING_ONLY)
        assert d.inputs["modality_only_supporting"] == 1
        assert d.inputs["technique_supporting"] == 0
        assert d.inputs["per_record"][0]["technique_supports"] is False

    def test_unknown_technique_generic_functional_is_not_binding_support(self):
        from np_core.evidence.scoring import directness
        r = self._rec(AssayTechnique.UNKNOWN, "F")
        d = directness([r], Mechanism.BINDING_ONLY)
        assert d.inputs["supporting"] == 0
        assert d.score == 0.0

    def test_unknown_modality_is_conservative(self):
        from np_core.evidence.scoring import directness
        r = self._rec(AssayTechnique.UNKNOWN, None)
        d = directness([r], Mechanism.BINDING_ONLY)
        assert d.inputs["supporting"] == 0
        assert d.score == 0.0

    def test_technique_supports_unknown_no_binding_direct(self):
        from np_core.evidence.model import TECHNIQUE_SUPPORTS
        assert Mechanism.BINDING_ONLY not in TECHNIQUE_SUPPORTS[AssayTechnique.UNKNOWN]


class TestR1RegistryDuplicateChembl:
    def test_duplicate_chembl_target_id_is_rejected_at_registry_construction(self):
        from np_core.targets.registry import TargetRegistry
        import pytest as _pytest
        a = _record("TGT_A", "CHEMBL214")
        b = _record("TGT_B", "CHEMBL214")
        with _pytest.raises(ValueError, match="duplicate chembl_target_id"):
            TargetRegistry([a, b], version="t", source="mem")

    def test_resolver_ambiguous_for_direct_records_even_if_registry_instance_is_fake(self):
        class Fake:
            records = [_record("TGT_A", "CHEMBL214"), _record("TGT_B", "CHEMBL214")]
        ident = resolve_target_identity("CHEMBL214", Fake())
        assert ident.status is TargetIdentityStatus.AMBIGUOUS
        assert ident.target_id is None


class TestR1PointerFailClosed:
    def test_pointer_missing_manifest_sha256_fails_for_current_schema(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_pointer_fail"
        _write(tmp_path, ds)
        p = tmp_path / ds / "pointer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data.pop("manifest_sha256", None)
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("pointer manifest_sha256 is missing or invalid" in x for x in problems)

    def test_pointer_path_traversal_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_path_fail"
        _write(tmp_path, ds)
        p = tmp_path / ds / "pointer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        data["artifact_path"] = f"../{ds}/{ds}.activities.parquet"
        p.write_text(json.dumps(data), encoding="utf-8")
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("path traversal" in x for x in problems)

    def test_resolved_row_missing_target_chembl_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_chembl_fail"
        frame = _minimal_frame()
        frame["target_chembl_id"] = [None]
        _write(tmp_path, ds, frame=frame)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("RESOLVED rows are missing target_chembl_id" in x for x in problems)


class TestR1EndpointContractFailClosed:
    def test_manifest_parser_capability_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_cap_fail"
        ec = _endpoint_contract()
        ec["parser_supported_endpoints"]["endpoints"] = ["Ki"]
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("parser_supported_endpoints does not match" in x for x in problems)

    def test_manifest_acquisition_filter_widened_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_acq_fail"
        ec = _endpoint_contract()
        ec["source_acquisition_filter"]["standard_types"] = ["Ki", "Kd", "IC50", "EC50", "AC50"]
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("source_acquisition_filter.standard_types" in x for x in problems)

    def test_observed_coverage_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_obs_fail"
        ec = _endpoint_contract(observed=("Ki", "EC50"))
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("observed_cached_standard_types" in x for x in problems)

    def test_not_acquired_mismatch_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_not_fail"
        ec = _endpoint_contract()
        ec["source_coverage_limitations"]["not_acquired_in_this_snapshot"] = []
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("not_acquired_in_this_snapshot" in x for x in problems)

    def test_candidate_stage_filter_must_be_none(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_stage_fail"
        ec = _endpoint_contract()
        ec["candidate_stage_endpoint_filter"]["mode"] = "Ki only"
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("candidate_stage_endpoint_filter.mode must be 'none'" in x for x in problems)

    def test_stale_classifier_version_fails_for_current_semantics(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_cls_fail"
        ec = _endpoint_contract()
        ec["technique_classifier_version"] = "npn-technique-evidence-1.0.0"
        _write(tmp_path, ds, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("technique_classifier_version is stale" in x for x in problems)

    def test_artifact_endpoint_outside_declared_acquisition_fails(self, tmp_path):
        ds = "cns_chembl_candidate_vnext_ep_outside_fail"
        frame = _minimal_frame()
        frame["endpoint_raw"] = ["AC50"]
        ec = _endpoint_contract(observed=("AC50",))
        _write(tmp_path, ds, frame=frame, endpoint_contract=ec)
        problems = cr.verify_candidate(ds, tmp_path)
        assert any("outside the declared source acquisition filter" in x for x in problems)


class TestR1CandidateArtifact:
    DATASET = "cns_chembl_candidate_vnext_r1_20261227"

    @pytest.fixture(scope="class")
    def artifact_dir(self):
        d = ROOT / "data" / "candidates" / self.DATASET
        if not (d / f"{self.DATASET}.activities.parquet").exists():
            pytest.skip("R1 candidate artifact not present in this checkout")
        return d

    def test_r1_chain_verifies(self, artifact_dir):
        assert cr.verify_candidate(self.DATASET, ROOT / "data" / "candidates") == []

    def test_r1_versions_and_manifest_identity_counts(self, artifact_dir):
        manifest = json.loads((artifact_dir / f"{self.DATASET}.manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema_version"] == "cns-candidate-2.0.0"
        assert manifest["semantic_contract_version"] == "cns-semantics-2.1.0"
        assert manifest["transformation_version"] == "cns-transform-2.1.0"
        assert manifest["dataset_status"] == "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING"
        ec = manifest["endpoint_contract"]
        assert "target_identity_status_counts" not in ec
        assert ec["target_identity_status_counts_by_distinct_chembl_target"] == {"RESOLVED": 137}
        tr = manifest["extraction"]["target_registry"]
        assert tr["identity_status_counts_by_candidate_row"] == {"RESOLVED": 548827}
        assert tr["identity_status_counts_by_distinct_chembl_target"] == {"RESOLVED": 137}
        assert tr["distinct_chembl_targets_observed"] == 137
        assert tr["targets"] == 147 and tr["mapped_chembl_targets"] == 139

    def test_r1_technique_counts_evidence_first(self, artifact_dir):
        frame = pd.read_parquet(
            artifact_dir / f"{self.DATASET}.activities.parquet",
            columns=["assay_type", "technique", "technique_basis", "measurement_present"],
        )
        counts = frame["technique"].value_counts().to_dict()
        assert counts["unknown"] == 311995
        assert counts["enzyme_activity"] == 460
        assert counts["phenotypic"] if "phenotypic" in counts else 0 == 0
        assert counts["filter_binding"] == 678
        assert frame["technique_basis"].notna().all()
        assert len(frame) == 548827
        assert int(frame["measurement_present"].sum()) == 468552

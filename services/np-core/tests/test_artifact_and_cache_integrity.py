"""Phase 3.8.9 — artifact persistence, cache integrity, versioning and provenance contract.

Each test protects a demonstrated failure mode:

  * a digest with no artifact behind it (Phase 3.8.7);
  * a cache read with no verification (Phase 3.8.8);
  * a semantic change with an unchanged version (Phase 3.8.8);
  * a provenance matrix whose overall status was stronger than its weakest component.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench import cache_integrity as ci  # noqa: E402
from np_core.bench import provenance as prov  # noqa: E402
from np_core.bench import versioning as ver  # noqa: E402

CANDIDATES = ROOT / "data" / "candidates"
CANON = "cns_chembl_candidate_20261215"

# The public copy intentionally omits the full candidate Parquet population artifact.
# Keep the independent cache/versioning tests active, but do not pretend the absent
# persisted-artifact pointer/manifest can be verified from this reduced distribution.
PUBLIC_COPY_ARTIFACT_SKIP = pytest.mark.skipif(
    not (CANDIDATES / CANON / f"{CANON}.activities.parquet").is_file(),
    reason="full candidate Parquet artifact is not included in this public copy; artifact persistence checks are deferred",
)


# ------------------------------------------------------------------ artifact persistence
@PUBLIC_COPY_ARTIFACT_SKIP
class TestPersistedArtifactExists:
    def test_the_pointer_and_artifact_are_present(self):
        d = CANDIDATES / CANON
        assert (d / "pointer.json").exists(), "pointer.json is missing"
        assert (d / f"{CANON}.activities.parquet").exists(), "the artifact is missing"
        assert (d / f"{CANON}.manifest.json").exists(), "the manifest is missing"

    def test_pointer_digest_matches_the_file(self):
        d = CANDIDATES / CANON
        pointer = json.loads((d / "pointer.json").read_text(encoding="utf-8"))
        data = (d / f"{CANON}.activities.parquet").read_bytes()
        assert hashlib.sha256(data).hexdigest() == pointer["artifact_sha256"]
        assert len(data) == pointer["artifact_bytes"]

    def test_pointer_does_not_claim_a_label_or_training_qualification(self):
        pointer = json.loads((CANDIDATES / CANON / "pointer.json").read_text(encoding="utf-8"))
        assert pointer["dataset_status"] == "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING"

    def test_verify_script_passes(self):
        import subprocess
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_candidate_artifact.py"), "--dataset-id", CANON],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=ROOT, timeout=300, check=False)
        assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]


@PUBLIC_COPY_ARTIFACT_SKIP
class TestArtifactVerifierFailsClosed:
    def _copy(self, tmp_path):
        d = CANDIDATES / CANON
        t = tmp_path / CANON
        t.mkdir()
        for name in ("pointer.json", f"{CANON}.activities.parquet",
                     f"{CANON}.manifest.json", "version_declaration.json"):
            (t / name).write_bytes((d / name).read_bytes())
        return t

    def test_a_missing_artifact_fails(self, tmp_path):
        t = self._copy(tmp_path)
        (t / f"{CANON}.activities.parquet").unlink()
        import subprocess
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_candidate_artifact.py"),
             "--dataset-id", CANON, "--root", str(tmp_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=ROOT, timeout=300, check=False)
        assert r.returncode != 0
        assert "ARTIFACT MISSING" in r.stdout

    def test_a_corrupted_artifact_fails(self, tmp_path):
        t = self._copy(tmp_path)
        p = t / f"{CANON}.activities.parquet"
        b = bytearray(p.read_bytes())
        b[0] ^= 0xFF
        p.write_bytes(bytes(b))
        import subprocess
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_candidate_artifact.py"),
             "--dataset-id", CANON, "--root", str(tmp_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=ROOT, timeout=300, check=False)
        assert r.returncode != 0
        assert "sha256 mismatch" in r.stdout.lower() or "parquet" in r.stdout.lower()


@PUBLIC_COPY_ARTIFACT_SKIP
class TestVersionDeclarationSidecar:
    def test_it_records_all_five_axes(self):
        d = json.loads((CANDIDATES / CANON / "version_declaration.json").read_text(encoding="utf-8"))
        for k in ("schema_version", "semantic_contract_version", "transformation_version",
                  "dataset_id", "source_snapshot_id"):
            assert d.get(k), f"{k} missing from version_declaration.json"

    def test_the_historical_manifest_is_not_edited(self):
        """Its sha256 is recorded so a later edit would be detectable."""
        decl = json.loads((CANDIDATES / CANON / "version_declaration.json").read_text(encoding="utf-8"))
        raw = (CANDIDATES / CANON / f"{CANON}.manifest.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == decl["manifest_sha256"], (
            "the Phase 3.8.7 manifest was modified")


# ------------------------------------------------------------------ cache integrity
def _mini_cache(tmp_path: Path, n=3):
    d = tmp_path / "cache"
    d.mkdir()
    for i in range(n):
        (d / f"page_{i}.json").write_text(json.dumps({"activities": [], "i": i}), encoding="utf-8")
    return d


class TestCacheVerificationFailsClosed:
    def test_a_valid_cache_verifies(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        rep = ci.verify_cache(d, expected)
        assert rep.ok and rep.files == 3

    def test_a_modified_file_fails(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        (d / "page_1.json").write_text('{"activities": [], "i": 999}', encoding="utf-8")
        rep = ci.verify_cache(d, expected)
        assert not rep.ok
        assert any("page_1.json" in p for p in rep.problems)

    def test_a_missing_file_fails(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        (d / "page_2.json").unlink()
        rep = ci.verify_cache(d, expected)
        assert not rep.ok
        assert any("missing" in p.lower() for p in rep.problems)

    def test_an_extra_file_fails(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        (d / "extra.json").write_text('{"activities": []}', encoding="utf-8")
        rep = ci.verify_cache(d, expected)
        assert not rep.ok
        assert any("unexpected" in p.lower() for p in rep.problems)

    def test_a_directory_with_the_right_name_but_wrong_contents_fails(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        other = tmp_path / "lookalike"
        other.mkdir()
        for i in range(3):
            (other / f"page_{i}.json").write_text('{"activities": [], "i": 42}', encoding="utf-8")
        rep = ci.verify_cache(other, expected)
        assert not rep.ok, "a lookalike directory must not verify"

    def test_a_tampered_aggregate_digest_is_detected(self, tmp_path):
        """Even if the manifest's per-file entries were also tampered, the aggregate is recomputed."""
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        expected["cache_content_sha256"] = "0" * 64
        rep = ci.verify_cache(d, expected)
        assert not rep.ok
        assert any("aggregate" in p for p in rep.problems)

    def test_a_malformed_manifest_is_rejected(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        with pytest.raises(ci.CacheVerificationError):
            ci.load_expected_manifest(p)

    def test_require_raises_on_failure(self, tmp_path):
        d = _mini_cache(tmp_path)
        expected = ci.build_cache_manifest(d, snapshot_id="t")
        (d / "page_0.json").unlink()
        with pytest.raises(ci.CacheVerificationError):
            ci.verify_cache(d, expected).require()

    def test_there_is_no_silent_live_fallback_in_the_builder(self):
        src = (ROOT / "scripts" / "build_candidate_dataset.py").read_text(encoding="utf-8")
        assert "refusing to build" in src.lower() or "refusing to build" in src
        # the builder must not call the fetch path on verification failure
        assert "fetch_activities" not in src and "requests.get" not in src


class TestTrackedCacheManifest:
    def test_the_cache_manifest_exists_at_a_tracked_path(self):
        p = ROOT / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
        assert p.exists(), "the tracked cache manifest is missing"
        d = json.loads(p.read_text(encoding="utf-8"))
        assert len(d["cache_content_sha256"]) == 64
        assert len(d["files"]) == d["n_files"] == 634

    def test_the_recorded_digest_matches_the_builder_computation(self):
        """If they diverged, the manifest would no longer describe the cache the builder reads."""
        p = ROOT / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
        if not p.exists():
            pytest.skip("cache manifest absent")
        expected = ci.load_expected_manifest(p)
        cache = ROOT / "data" / "cache" / "chembl_activities"
        if not cache.exists():
            pytest.skip("cache absent in this checkout")
        actual, _n = ci.compute_cache_digest(cache)
        assert actual == expected["cache_content_sha256"]


# ------------------------------------------------------------------ versioning
class TestVersionAxesAreSeparate:
    def test_the_three_versions_exist_and_differ_in_meaning(self):
        assert ver.SCHEMA_VERSION and ver.SEMANTIC_CONTRACT_VERSION and ver.TRANSFORMATION_VERSION
        # semantic and transformation are not the same field as structural
        assert ver.SEMANTIC_CONTRACT_VERSION != ver.SCHEMA_VERSION or \
            ver.SEMANTIC_CONTRACT_VERSION.startswith("cns-semantics-")

    def test_the_semantic_version_is_not_the_old_1_0_0_default(self):
        assert ver.SEMANTIC_CONTRACT_VERSION != "cns-candidate-1.0.0"
        assert ver.SEMANTIC_CONTRACT_VERSION == "cns-semantics-2.0.0"

    def test_an_unsupported_semantic_version_is_rejected(self):
        m = {
            "schema_version": ver.SCHEMA_VERSION,
            "semantic_contract_version": "cns-semantics-9.9.9",
            "transformation_version": ver.TRANSFORMATION_VERSION,
        }
        problems = ver.validate_manifest_versions(m)
        assert any("semantic" in p for p in problems)

    def test_a_missing_semantic_version_is_rejected(self):
        m = {"schema_version": ver.SCHEMA_VERSION,
             "transformation_version": ver.TRANSFORMATION_VERSION}
        problems = ver.validate_manifest_versions(m)
        assert any("semantic_contract_version" in p for p in problems)

    def test_compatibility_reports_readable_false_on_unknown(self):
        rep = ver.compatibility({"schema_version": "x-9.9.9",
                                 "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
                                 "transformation_version": ver.TRANSFORMATION_VERSION})
        assert rep["readable"] is False


class TestFrameContractValidation:
    def _frame(self):
        return pd.DataFrame({
            "source_record_id": ["1"], "activity_id": ["1"], "compound_key": ["C"],
            "target_id": ["T"], "endpoint": ["ki"], "value": [1.0], "unit": ["nM"],
            "qualifier": ["="], "activity_comment": [None], "data_validity_comment": [None],
            "assay_type": ["B"], "assay_description": [None], "assay_chembl_id": ["A"],
            "document_chembl_id": ["D"], "assay_variant_mutation": [None],
            "assay_variant_accession": [None], "target_organism": ["Homo sapiens"],
            "pchembl_value": [6.0], "measurement_present": [True], "drop_reason": [None],
            "disposition": ["CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"],
            "source_action_type": [None], "target_family": ["gpcr"],
            "assay_modality": ["binding"], "functional_effect": [None],
            "target_chembl_id": ["CHEMBL214"], "target_identity_status": ["RESOLVED"],
            "target_identity_rule": ["registry_exact_unique"], "technique_basis": ["test"],
            "endpoint_raw": ["Ki"], "raw_activity_json": ["{}"],
        })

    def test_a_valid_frame_passes(self):
        f = self._frame()
        m = {"schema_version": ver.SCHEMA_VERSION,
             "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
             "transformation_version": ver.TRANSFORMATION_VERSION,
             "columns": sorted(f.columns), "population": {"rows_total": 1}}
        assert ver.validate_frame_contract(f, m) == []

    def test_an_unknown_qualifier_value_is_rejected(self):
        f = self._frame()
        f["qualifier"] = ["??"]
        m = {"schema_version": ver.SCHEMA_VERSION,
             "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
             "transformation_version": ver.TRANSFORMATION_VERSION,
             "columns": sorted(f.columns), "population": {"rows_total": 1}}
        problems = ver.validate_frame_contract(f, m)
        assert any("qualifier values outside" in p for p in problems)

    def test_a_label_column_is_rejected(self):
        f = self._frame()
        f["label"] = [1]
        m = {"schema_version": ver.SCHEMA_VERSION,
             "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
             "transformation_version": ver.TRANSFORMATION_VERSION,
             "columns": sorted(f.columns), "population": {"rows_total": 1}}
        problems = ver.validate_frame_contract(f, m)
        assert any("forbidden column" in p for p in problems)

    def test_a_missing_required_column_is_rejected(self):
        f = self._frame().drop(columns=["target_id"])
        m = {"schema_version": ver.SCHEMA_VERSION,
             "semantic_contract_version": ver.SEMANTIC_CONTRACT_VERSION,
             "transformation_version": ver.TRANSFORMATION_VERSION,
             "columns": sorted(f.columns), "population": {"rows_total": 1}}
        problems = ver.validate_frame_contract(f, m)
        assert any("required column missing: target_id" in p for p in problems)


# ------------------------------------------------------------------ provenance completeness
class TestProvenanceWeakestLink:
    def test_overall_is_the_minimum(self):
        comps = {k: "VERIFIED" for k in prov.REQUIRED_COMPONENTS}
        comps["cache_identity"] = "PARTIALLY_VERIFIED"
        r = prov.assess(comps)
        assert r["status"] == "PARTIALLY_VERIFIED"

    def test_an_unknown_component_downgrades_to_unknown(self):
        comps = {k: "VERIFIED" for k in prov.REQUIRED_COMPONENTS}
        comps["source_artifact_digest"] = "UNKNOWN"
        r = prov.assess(comps)
        assert r["status"] == "UNKNOWN"
        assert "source_artifact_digest" in r["unknown_components"]

    def test_not_applicable_does_not_weaken(self):
        comps = {k: "VERIFIED" for k in prov.REQUIRED_COMPONENTS}
        comps["working_tree_clean"] = "NOT_APPLICABLE"
        r = prov.assess(comps)
        assert r["status"] == "VERIFIED"

    def test_a_missing_component_is_unknown_not_verified(self):
        r = prov.assess({"source_snapshot": "VERIFIED"})
        assert r["status"] == "UNKNOWN"

    def test_an_unrecognised_state_raises(self):
        with pytest.raises(ValueError):
            prov.assess({"source_snapshot": "PROBABLY_FINE"})

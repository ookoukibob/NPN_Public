"""Layer A tests: offline, deterministic, and isolated from any database.

Fixtures are tracked subsets copied from the frozen candidate artifact and cache; they are test
fixtures, not population artifacts. Full frozen artifacts are verified read-only when present.

The identity validation dataset is ``fixtures/layer_a/identity_cases.json``; each case states the
expected candidate set, observations, resolution state(s) and abstention. A case may be real (from
the frozen cache) or explicitly labeled synthetic.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services" / "np-core"))
sys.path.insert(0, str(REPO / "services" / "np-core" / "tests"))

import layer_a_fixtures as fx  # noqa: E402
from np_core.chem import standardize  # noqa: E402
from np_core.layer_a import FROZEN_SOURCE_VERSION, IDENTITY_POLICY_VERSION  # noqa: E402
from np_core.layer_a.evidence import (  # noqa: E402
    CandidateIndex,
    FrozenEvidenceError,
    RawEvidenceStore,
    load_cache_records,
)
from np_core.layer_a.frozen_source import verify_cache, verify_candidate  # noqa: E402
from np_core.layer_a.identity import (  # noqa: E402
    Observation,
    ResolutionState,
    element_skeleton_isomorphic,
    graph_comparison,
    stereo_signature,
    tautomer_candidate_info,
    tautomer_candidate_smiles,
)
from np_core.layer_a.index import (  # noqa: E402
    IdentityIndex,
    IndexValidationError,
    standardize_molecule,
)
from np_core.layer_a.report import (  # noqa: E402
    build_evidence_report,
    build_id_evidence_report,
    build_mixed_evidence_report,
    report_markdown,
)
from np_core.layer_a.source_audit import (  # noqa: E402
    audit_cache_molecule_consistency,
    molecule_records_from_cache,
)
from np_core.layer_a.resolver import resolve_source_molecule_id, resolve_structure  # noqa: E402
from np_core.layer_a import service as layer_a_service  # noqa: E402

# Tests in this module are offline only and never import or open a database connection.

FIXTURE_DIR = fx.FIXTURE_DIR
CASES_FILE = FIXTURE_DIR / "identity_cases.json"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fixture_index() -> IdentityIndex:
    return IdentityIndex.build_from_molecule_records(
        fx.fixture_molecule_records(), source_provenance={"fixture": "layer_a_subset"}
    )


@pytest.fixture(scope="module")
def fixture_store(tmp_path_factory) -> RawEvidenceStore:
    tmp = tmp_path_factory.mktemp("layer_a_store")
    cache_dir = fx.write_fixture_cache_dir(tmp)
    cand_path = FIXTURE_DIR / "candidate_subset.parquet"
    cand_manifest = FIXTURE_DIR / "candidate_subset.manifest.json"
    return RawEvidenceStore.build(
        cache_dir=cache_dir,
        candidate_path=cand_path,
        snapshot_id="chembl-snapshot-20261201T075425Z",
        cache_manifest_path=cand_manifest,  # fixture marker; store does not trust it
        candidate_manifest_path=cand_manifest,
        cache_content_sha256=fx.sha256_file(cache_dir / "cache_page_1.json") + fx.sha256_file(cache_dir / "cache_page_2.json")[:0] or "fixture",
        cache_manifest_sha256=fx.sha256_file(cand_manifest),
        candidate_sha256=fx.sha256_file(cand_path),
        candidate_manifest_sha256=fx.sha256_file(cand_manifest),
    )


def _load_cases() -> list[dict]:
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))["cases"]


# ---------------------------------------------------------------------------
# Artifact integrity
# ---------------------------------------------------------------------------


class TestFixtureArtifactIntegrity:
    def test_candidate_subset_matches_its_fixture_manifest(self):
        manifest = fx.fixture_candidate_manifest_payload()
        path = FIXTURE_DIR / "candidate_subset.parquet"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["content_sha256"]
        df = pd.read_parquet(path)
        assert len(df) == manifest["rows"]
        assert list(df.columns) == manifest["columns_list"]

    def test_fixture_activity_ids_are_unique_and_present_in_candidate(self):
        records = fx.fixture_records()
        aids = [str(a["activity_id"]) for a in records]
        assert len(aids) == len(set(aids)), "fixture cache has duplicate activity_id"
        cand = pd.read_parquet(FIXTURE_DIR / "candidate_subset.parquet")
        assert set(aids) == set(cand["activity_id"].astype(str))
        assert cand["activity_id"].notna().all()

    def test_fixture_molecule_ids_are_all_present(self):
        records = fx.fixture_records()
        ids = {str(a["molecule_chembl_id"]) for a in records if a.get("molecule_chembl_id")}
        assert len(ids) == 38
        assert "CHEMBL42" in ids and "CHEMBL1458880" in ids


class TestFullFrozenArtifacts:
    """Read-only verification of the real frozen artifacts when the cache is present."""

    @pytest.mark.skipif(
        not (fx.FULL_CANDIDATE.exists() and fx.FULL_CANDIDATE_MANIFEST.exists()),
        reason="full frozen candidate artifact not present in this checkout (gitignored or not materialized)",
    )
    def test_full_candidate_sha_and_shape(self):
        ver = verify_candidate(fx.FULL_CANDIDATE, fx.FULL_CANDIDATE_MANIFEST)
        assert ver.ok, ver.to_dict()
        assert ver.sha256 == fx.EXPECTED_CANDIDATE_SHA256
        assert ver.rows == 548827
        assert ver.columns == 45

    @pytest.mark.skipif(not fx.FULL_CACHE.is_dir(), reason="full frozen cache not present in this checkout (gitignored)")
    def test_full_cache_manifest_and_aggregate(self):
        ver = verify_cache(
            fx.FULL_CACHE,
            fx.FULL_CACHE_MANIFEST,
            expected_snapshot_id="chembl-snapshot-20261201T075425Z",
        )
        assert ver.ok, ver.problems
        assert ver.files == 634
        assert ver.aggregate_sha256 == fx.EXPECTED_CACHE_SHA256

    @pytest.mark.skipif(
        not (fx.FULL_CACHE.is_dir() and fx.FULL_CANDIDATE.exists()),
        reason="full frozen cache/candidate not both present in this checkout",
    )
    def test_full_activity_ids_are_unique_and_sets_equal(self):
        records, _file_map, stats = load_cache_records(fx.FULL_CACHE)
        cand_ids = set(pd.read_parquet(fx.FULL_CANDIDATE, columns=["activity_id"])["activity_id"].astype(str))
        assert stats["activities"] == 548827
        assert len(records) == 548827
        assert set(records) == cand_ids


# ---------------------------------------------------------------------------
# Raw evidence adapter
# ---------------------------------------------------------------------------


class TestRawEvidenceAdapter:
    def test_artifact_integrity_proofs(self, fixture_store):
        prov = fixture_store.provenance()
        assert prov["join_key"] == "activity_id"
        assert prov["cache"]["activities"] == 1112
        assert prov["candidate"]["rows"] == 1112
        assert prov["raw_fields_from"].startswith("frozen_cache_payload")
        assert fixture_store.summary()["activity_id_set_equal"] is True

    def test_join_is_explicit_by_activity_id_and_sorted(self, fixture_store):
        result = fixture_store.retrieve_for_molecule_ids(["CHEMBL42"])
        assert result["requested_molecule_ids"] == ["CHEMBL42"]
        assert result["record_count"] == 531
        assert result["activity_ids"] == sorted(result["activity_ids"])
        assert len(result["records"]) == 531
        for rec in result["records"]:
            assert rec["activity_id"] == str(rec["raw_source_payload"]["activity_id"])
            assert rec["raw_source_payload"]["molecule_chembl_id"] == "CHEMBL42"

    def test_retrieved_record_from_cache_does_not_use_candidate_as_raw(self, fixture_store):
        # Activity 7599080 has text_value in cache lost in candidate.
        recs = fixture_store.retrieve_raw_records(["7599080"])
        rec = recs[0]
        assert rec["raw_source_payload"]["text_value"] == "Not Active"
        assert rec["raw_source_payload"]["standard_text_value"] == "Not active"
        assert rec["raw_source_payload"]["activity_comment"] == (
            "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured"
        )
        assert rec["candidate_metadata"]["text_value"] is None
        assert rec["raw_source_payload"] is not rec["candidate_metadata"]
        assert "raw_source_payload" in rec["field_origin"]

    def test_candidate_lost_fields_are_preserved_from_cache(self, fixture_store):
        # 42 NA activity_comments were normalised to null in candidate; source cache keeps "NA".
        recs = fixture_store.retrieve_raw_records(["24806646"])
        assert recs[0]["raw_source_payload"]["activity_comment"] == "NA"
        assert recs[0]["candidate_metadata"]["activity_comment"] is None
        # units_raw lost on dropped rows (activity 1418548 cache units nM, candidate units_raw None).
        recs2 = fixture_store.retrieve_raw_records(["1418548"])
        assert recs2[0]["raw_source_payload"]["standard_units"] == "nM"
        assert recs2[0]["candidate_metadata"]["units_raw"] is None
        # relation null vs empty string: cache has None, candidate relation_raw "" for 5663433.
        recs3 = fixture_store.retrieve_raw_records(["5663433"])
        assert recs3[0]["raw_source_payload"]["standard_relation"] is None
        assert recs3[0]["candidate_metadata"]["relation_raw"] == ""

    def test_raw_endpoint_casing_is_preserved(self, fixture_store):
        rec = fixture_store.retrieve_raw_records(["5331700"])[0]
        assert rec["raw_source_payload"]["standard_type"] == "EC50"
        assert rec["candidate_metadata"]["endpoint"] == "ec50", "candidate endpoint is a derived normalisation"

    def test_candidate_metadata_is_separate_and_derived(self, fixture_store):
        rec = fixture_store.retrieve_raw_records(["5331700"])[0]
        md = rec["candidate_metadata"]
        assert md["disposition"] in ("CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW", "QUARANTINED_UNRESOLVED_SEMANTICS")
        assert md["compound_key"] == rec["raw_source_payload"]["molecule_chembl_id"] == "CHEMBL1709590"
        assert "qualifier" in md
        # Raw payload must not gain derived keys
        assert "disposition" not in rec["raw_source_payload"]
        assert "qualifier" not in rec["raw_source_payload"]

    def test_quarantined_and_inactive_rows_are_retained(self, fixture_store):
        # 7599080 candidate disposition is QUARANTINED; still returned.
        recs = fixture_store.retrieve_raw_records(["7599080"])
        assert recs[0]["candidate_metadata"]["disposition"] == "QUARANTINED_UNRESOLVED_SEMANTICS"
        # find an inactive comment within fixture CHEMBL42 records? Just assert any comment preserved.
        block = fixture_store.retrieve_for_molecule_ids(["CHEMBL42"])
        assert block["record_count"] == 531
        assert any(r["raw_source_payload"].get("standard_relation") is None for r in block["records"])

    def test_unknown_activity_id_fails_closed(self, fixture_store):
        with pytest.raises(FrozenEvidenceError, match="not present in frozen cache"):
            fixture_store.retrieve_raw_records(["999999999"])

    def test_duplicate_cache_activity_id_fails_closed(self, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "page.json").write_text(
            json.dumps({"activities": [{"activity_id": 1}, {"activity_id": 1}]}), encoding="utf-8"
        )
        with pytest.raises(FrozenEvidenceError, match="duplicate activity_id"):
            load_cache_records(cache)

    def test_null_activity_id_fails_closed(self, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "page.json").write_text(json.dumps({"activities": [{"activity_id": None}]}), encoding="utf-8")
        with pytest.raises(FrozenEvidenceError, match="null activity_id"):
            load_cache_records(cache)

    def test_missing_cache_page_record_breaks_set_equality(self, tmp_path):
        cache = fx.write_fixture_cache_dir(tmp_path)
        # Remove one activity from page 1 -> candidate has an ID cache lacks; store must refuse.
        p1 = json.loads((cache / "cache_page_1.json").read_text(encoding="utf-8"))
        p1["activities"] = p1["activities"][1:]
        (cache / "cache_page_1.json").write_text(json.dumps(p1), encoding="utf-8")
        with pytest.raises(FrozenEvidenceError, match="sets differ"):
            RawEvidenceStore.build(
                cache_dir=cache,
                candidate_path=FIXTURE_DIR / "candidate_subset.parquet",
                snapshot_id="x",
                cache_manifest_path=FIXTURE_DIR / "candidate_subset.manifest.json",
                candidate_manifest_path=FIXTURE_DIR / "candidate_subset.manifest.json",
                cache_content_sha256="x",
                cache_manifest_sha256="x",
                candidate_sha256="x",
                candidate_manifest_sha256="x",
            )


# ---------------------------------------------------------------------------
# Identity resolution
# ---------------------------------------------------------------------------


class TestIdentityPrimitives:
    def test_inchikey_alone_is_not_exact_identity(self):
        # CHEMBL191083 and CHEMBL405110 share the same full InChIKey but different standardized
        # SMILES; the exact condition must also require equal standardized structure + graph.
        from rdkit import Chem

        a = standardize("CN(C)c1ccc2nc3ccc(=[N+](C)C)cc-3sc2c1", keep_all_fragments=True, compute_tautomer=False)
        b = standardize("CN(C)c1ccc2nc3ccc(N(C)C)cc3[s+]c2c1", keep_all_fragments=True, compute_tautomer=False)
        assert a.inchikey == b.inchikey
        assert a.canonical_smiles != b.canonical_smiles
        comp = graph_comparison(a.canonical_smiles, b.canonical_smiles)
        assert comp["graph_isomorphic"] is False

    def test_unspecified_stereo_is_flagged_not_assigned(self):
        st = standardize("CC(Nc1ccc(-c2cccnc2)cn1)c1ccc(F)cc1", compute_tautomer=False)
        sig = stereo_signature(st.canonical_smiles)
        assert sig["unspecified_count"] == 1
        assert sig["specified_count"] == 0

    def test_stereoisomers_are_not_graph_isomorphic_with_chirality(self):
        r = "C[C@@H](N)C(=O)O"
        s = "C[C@H](N)C(=O)O"
        comp = graph_comparison(r, s)
        assert comp["graph_isomorphic"] is True
        assert comp["graph_isomorphic_with_chirality"] is False
        assert comp["canonical_smiles_equal"] is False

    def test_formal_charge_is_never_neutralised_by_standardization(self):
        a = standardize("CC[NH3+]", compute_tautomer=False)
        b = standardize("CCN", compute_tautomer=False)
        assert a.formal_charge == 1 and b.formal_charge == 0
        assert a.canonical_smiles != b.canonical_smiles

    def test_fragment_selection_preserves_full_and_parent_views(self):
        st = standardize("CC(NCCC(c1ccccc1)c1ccccc1)c1ccccc1.Cl", keep_all_fragments=True, compute_tautomer=False)
        assert "." in st.canonical_smiles
        assert st.removed_fragments == []
        parent = standardize("CC(NCCC(c1ccccc1)c1ccccc1)c1ccccc1.Cl", keep_all_fragments=False, compute_tautomer=False)
        assert parent.canonical_smiles == "CC(NCCC(c1ccccc1)c1ccccc1)c1ccccc1"
        assert parent.removed_fragments == ["Cl"]


class TestIdentityValidationDataset:
    def test_dataset_has_at_least_20_real_and_synthetic_cases(self):
        cases = _load_cases()
        real = [c for c in cases if c["provenance"] == "real_frozen_cache"]
        synthetic = [c for c in cases if c["provenance"] == "synthetic"]
        assert len(cases) >= 20
        assert len(real) >= 15
        assert len(synthetic) >= 5
        ids = [c["case_id"] for c in cases]
        assert len(ids) == len(set(ids))

    def test_every_case_has_full_expected_record(self):
        for c in _load_cases():
            for key in (
                "case_id", "provenance", "input", "expected_exact_candidates",
                "expected_candidate_states", "expected_observations",
                "expected_top_state", "expected_abstained", "explanation", "evidence",
            ):
                assert key in c, f"{c['case_id']} missing {key}"
            assert isinstance(c["expected_abstained"], bool)
            assert isinstance(c["expected_exact_candidates"], list)

    @pytest.mark.parametrize(
        "case",
        [c for c in _load_cases() if c["provenance"] == "real_frozen_cache"],
        ids=[c["case_id"] for c in _load_cases() if c["provenance"] == "real_frozen_cache"],
    )
    def test_real_cases(self, case, fixture_index):
        result = resolve_structure(case["input"], fixture_index)
        self._assert_result(case, result)

    @pytest.mark.parametrize(
        "case", [c for c in _load_cases() if c["provenance"] == "synthetic"],
        ids=[c["case_id"] for c in _load_cases() if c["provenance"] == "synthetic"],
    )
    def test_synthetic_cases(self, case, tmp_path):
        # Synthetic cases run against a tiny index built from explicitly listed synthetic
        # molecules only; no real source record is invented.
        from np_core.layer_a.index import IdentityIndex as II, standardize_molecule

        entries = [standardize_molecule(m["molecule_id"], m.get("parent_id"), m["smiles"]) for m in case["index_molecules"]]
        index = II(entries)
        result = resolve_structure(case["input"], index)
        self._assert_result(case, result)

    @staticmethod
    def _assert_result(case, result):
        exact = sorted(v.candidate_id for v in result.exact_matches)
        assert exact == sorted(case["expected_exact_candidates"]), (
            f"{case['case_id']}: exact candidates {exact} != {case['expected_exact_candidates']}"
        )
        assert result.state == case["expected_top_state"], (
            f"{case['case_id']}: state {result.state} != {case['expected_top_state']}"
        )
        assert result.abstained is case["expected_abstained"], (
            f"{case['case_id']}: abstained {result.abstained} != {case['expected_abstained']}"
        )
        if result.abstained:
            assert result.abstention_reason, f"{case['case_id']}: abstention must state a reason"
        # candidate states: mapping candidate_id -> allowed states (exact + related)
        all_verdicts = list(result.exact_matches) + list(result.related_candidates)
        actual_states = {v.candidate_id: v.resolution_state.value for v in all_verdicts}
        expected_states = case["expected_candidate_states"]
        for cid, state in expected_states.items():
            assert actual_states.get(cid) == state, (
                f"{case['case_id']} candidate {cid}: state {actual_states.get(cid)} != {state}"
            )
        # No unexpected related candidates beyond declared candidate states (strictness)
        for cid in actual_states:
            assert cid in expected_states, f"{case['case_id']}: undeclared candidate {cid}"
        # observations: expected map candidate_id -> required observation set (subset)
        for cid, obs in case["expected_observations"].items():
            verdict = next(v for v in all_verdicts if v.candidate_id == cid)
            actual_obs = {o.value for o in verdict.observations}
            for required in obs:
                assert required in actual_obs, (
                    f"{case['case_id']} candidate {cid}: missing observation {required} in {actual_obs}"
                )
        # Zero false exact-identity merges: every exact candidate must be in expected exact list
        # and have EXACT_IDENTITY state (already enforced above).



class TestSourceStructureUnavailable:
    def test_missing_structure_molecules_list_by_id_but_abstain_on_structure(self, fixture_index):
        for mid in ("CHEMBL1458880", "CHEMBL1366"):
            res = resolve_source_molecule_id(mid, fixture_index)
            assert res["state"] == "SOURCE_STRUCTURE_UNAVAILABLE"
            assert res["abstained"] is True
            assert res["abstention_reason"]
            entry = fixture_index.get(mid)
            assert entry is not None and entry.status == "SOURCE_STRUCTURE_UNAVAILABLE"
            assert entry.raw_canonical_smiles is None

    def test_records_of_missing_structure_molecule_can_be_retrieved_by_id(self, fixture_store):
        # 78 records in real cache; fixture subset has 39 for CHEMBL1458880.
        result = fixture_store.retrieve_for_molecule_ids(["CHEMBL1458880"])
        assert result["record_count"] == 78
        assert all(r["raw_source_payload"]["canonical_smiles"] is None for r in result["records"])


class TestMissingAndFailureHandling:
    def test_invalid_input_parse_failed_with_reason(self, fixture_index):
        r = resolve_structure("not_a_smiles", fixture_index)
        assert r.state == "PARSE_FAILED"
        assert r.abstained is True
        assert r.abstention_reason
        assert not r.exact_matches and not r.related_candidates

    def test_inchikey_only_input_is_not_resolved_by_guess(self, fixture_index):
        r = resolve_structure("RYYVLZVUVIJVGH-UHFFFAOYSA-N", fixture_index)
        assert r.state == "PARSE_FAILED"
        assert r.abstained is True
        assert "INCHIKEY" in (r.abstention_reason or "").upper() or "parse" in (r.abstention_reason or "").lower()

    def test_no_match_is_not_absence_of_activity_claim(self, fixture_index):
        r = resolve_structure("CCO", fixture_index)
        assert r.state == "NO_MATCH"
        assert r.abstained is False
        assert r.notes and "not evidence of inactivity" in " ".join(r.notes)


# ---------------------------------------------------------------------------
# Report and API
# ---------------------------------------------------------------------------


class TestReport:
    def test_report_is_deterministic_for_exact_match(self, fixture_store, fixture_index):
        r1 = build_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", store=fixture_store, index=fixture_index
        )
        r2 = build_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", store=fixture_store, index=fixture_index
        )
        # Remove build-time-free fields: none for structure mode (all derived from files).
        assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
        md1 = report_markdown(r1)
        md2 = report_markdown(r2)
        assert md1 == md2

    def test_report_has_no_score_or_prediction_fields(self, fixture_store, fixture_index):
        report = build_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", store=fixture_store, index=fixture_index
        )
        text = json.dumps(report).lower()
        for banned in ("prediction", "roc_auc", "confidence", "evidence_strength", "affinity_score"):
            assert banned not in text, f"Layer A report contains banned prediction/scoring term: {banned}"
        block = report["evidence_by_candidate"][0]
        assert block["record_count"] == 531
        assert "raw_records" in block and "grouped_by_raw_fields" in block
        assert report["provenance"]["snapshot_id"] == "chembl-snapshot-20261201T075425Z"
        assert report["provenance"]["cache"]["content_sha256"]
        assert report["provenance"]["candidate"]["sha256"]
        assert report["limitations"]

    def test_report_preserves_raw_fields_and_labels_derived(self, fixture_store, fixture_index):
        report = build_evidence_report(
            "C[n+]1ccccc1/C=N/O.[Cl-]", store=fixture_store, index=fixture_index
        )
        # pralidoxime chloride exact -> CHEMBL748 records (47 in fixture)
        blocks = report["evidence_by_candidate"]
        assert [b["molecule_id"] for b in blocks] == ["CHEMBL748"]
        rec = blocks[0]["raw_records"][0]
        raw = rec["raw_source_payload"]
        for field in (
            "activity_id", "standard_type", "standard_relation", "standard_value", "standard_units",
            "activity_comment", "text_value", "standard_text_value", "data_validity_comment",
            "assay_chembl_id", "assay_description", "assay_type", "target_chembl_id",
            "document_chembl_id", "molecule_chembl_id", "parent_molecule_chembl_id",
        ):
            assert field in raw, f"raw field missing: {field}"
        assert rec["candidate_metadata"] is not None
        md = report_markdown(report)
        assert "Raw experimental evidence" in md and "source facts" in md and "Field origin" in md and "Limitations" in md
        assert "raw_source_payload" in md or "Provenance" in md
        assert "No prediction" not in md  # sanity: no disclaimer text, report states limitations only

    def test_report_with_ambiguous_input_does_not_assert_evidence_set(self, fixture_store, fixture_index):
        # Fendiline has an unspecified stereocentre: abstain, no exact evidence set.
        report = build_evidence_report(
            "CC(NCCC(c1ccccc1)c1ccccc1)c1ccccc1", store=fixture_store, index=fixture_index
        )
        assert report["identity_resolution"]["abstained"] is True
        assert report["identity_resolution"]["state"] == "AMBIGUOUS_IDENTITY"
        assert report["evidence_by_candidate"] == []

    def test_report_for_missing_structure_molecule_id_is_id_mode_not_parse_failure(self, fixture_store, fixture_index):
        report = build_evidence_report(
            "",
            store=fixture_store,
            index=fixture_index,
            molecule_ids_override=["CHEMBL1458880"],
        )
        assert report["query_mode"] == "explicit_molecule_ids"
        assert report["structure_resolution_requested"] is False
        assert "state" not in report["identity_resolution"], "ID mode must not fabricate a structure-query state"
        res = report["identity_resolution"]["results"][0]
        assert res["state"] == "SOURCE_STRUCTURE_UNAVAILABLE"
        assert res["abstained"] is True
        assert res["retrieval_blocked"] is False
        block = report["evidence_by_candidate"][0]
        assert block["record_count"] == 78
        assert block["retrieval_blocked"] is False
        md = report_markdown(report)
        assert "structure-based identity resolution was not requested" in md
        assert "PARSE_FAILED" not in md

    def test_report_provenance_completeness(self, fixture_store, fixture_index):
        report = build_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", store=fixture_store, index=fixture_index
        )
        prov = report["provenance"]
        for path in (
            ("cache", "files"), ("cache", "activities"), ("cache", "content_sha256"),
            ("cache", "manifest_sha256"), ("candidate", "sha256"), ("candidate", "rows"),
        ):
            node = prov
            for key in path:
                assert key in node, f"provenance missing {path}"
                node = node[key]
        assert prov["population_statement"]


class TestIsolationAndImports:
    def test_layer_a_package_has_no_database_or_prediction_imports(self):
        import ast

        pkg = REPO / "services" / "np-core" / "np_core" / "layer_a"
        forbidden = {
            "sqlite3", "psycopg", "psycopg2", "sqlalchemy", "requests", "urllib", "urllib.request",
            "httpx", "np_core.api", "np_core.store", "np_core.db", "np_core.models",
            "np_core.evidence", "np_core.profile", "np_core.mechanism",
        }
        for path in pkg.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    for bad in forbidden:
                        assert not (mod == bad or mod.startswith(bad + ".")), (
                            f"{path.name} imports forbidden module {mod}"
                        )

    def test_layer_a_service_exposes_no_legacy_runtime_or_model_objects(self):
        import ast

        src = (REPO / "services" / "np-core" / "np_core" / "layer_a" / "service.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        for bad in ("EvidenceStore", "sqlite3", "get_runtime", "EnsembleMetaModel", "AffinityRegressor",
                    "open_readonly_connection", "psycopg", "requests"):
            assert bad not in names, f"layer_a.service references forbidden name {bad}"
        for bad in ("EvidenceStore", "EnsembleMetaModel", "AffinityRegressor", "get_runtime"):
            assert not hasattr(layer_a_service, bad)


class TestLayerAApi:
    @pytest.fixture(scope="class")
    def client(self, tmp_path_factory):
        from fastapi.testclient import TestClient

        tmp = tmp_path_factory.mktemp("layer_a_api")
        cache = fx.write_fixture_cache_dir(tmp)
        cand_path = FIXTURE_DIR / "candidate_subset.parquet"
        cand_manifest = FIXTURE_DIR / "candidate_subset.manifest.json"
        store = RawEvidenceStore.build(
            cache_dir=cache,
            candidate_path=cand_path,
            snapshot_id="chembl-snapshot-20261201T075425Z",
            cache_manifest_path=cand_manifest,
            candidate_manifest_path=cand_manifest,
            cache_content_sha256=fx.sha256_file(cache / "cache_page_1.json") or "fixture",
            cache_manifest_sha256=fx.sha256_file(cand_manifest),
            candidate_sha256=fx.sha256_file(cand_path),
            candidate_manifest_sha256=fx.sha256_file(cand_manifest),
        )
        index = IdentityIndex.build_from_molecule_records(
            fx.fixture_molecule_records(), source_provenance={"fixture": "layer_a_subset"}
        )
        svc = layer_a_service.LayerAService(
            layer_a_service.ServiceState(store=store, index=index, snapshot_id="chembl-snapshot-20261201T075425Z")
        )
        layer_a_service.init_app(svc)
        return TestClient(layer_a_service.app)

    def test_health(self, client):
        r = client.get("/layer-a/health")
        assert r.status_code == 200
        j = r.json()
        assert j["mode"] == "offline_layer_a"
        assert j["layer_a_adapter_version"] == FROZEN_SOURCE_VERSION
        assert j["identity_policy_version"] == IDENTITY_POLICY_VERSION

    def test_standardize(self, client):
        r = client.post("/layer-a/standardize", json={"structure": "CC(=O)[O-].[Na+]"})
        assert r.status_code == 200
        j = r.json()
        assert j["ok"] is True
        assert j["full"]["canonical_smiles"] == "CC(=O)[O-].[Na+]"
        assert j["parent"]["canonical_smiles"] == "CC(=O)[O-]"
        assert j["full"]["formal_charge"] == 0
        assert j["parent"]["formal_charge"] == -1
        assert j["parent"]["removed_fragments"] == ["[Na+]"]
        # invalid input returns structured error, not 500
        r2 = client.post("/layer-a/standardize", json={"structure": "not_a_smiles"})
        assert r2.status_code == 200
        assert r2.json()["ok"] is False
        assert r2.json()["error"]["code"] == "PARSE_FAILED"

    def test_identity_resolve(self, client):
        r = client.post("/layer-a/identity/resolve", json={"structure": "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1"})
        assert r.status_code == 200
        j = r.json()
        assert j["state"] == "EXACT_IDENTITY"
        assert [v["candidate_id"] for v in j["exact_matches"]] == ["CHEMBL42"]
        assert j["abstained"] is False

    def test_evidence_raw_by_molecule_id(self, client):
        r = client.post("/layer-a/evidence/raw", json={"molecule_ids": ["CHEMBL42", "CHEMBL1458880"]})
        assert r.status_code == 200
        j = r.json()
        blocks = {b["molecule_id"]: b for b in j["blocks"]}
        assert blocks["CHEMBL42"]["record_count"] == 531
        assert blocks["CHEMBL42"]["retrieval_blocked"] is False
        # Missing structure: explicit IDs remain listable/retrievable; structure identity is unavailable.
        assert blocks["CHEMBL1458880"]["retrieval_blocked"] is False
        assert blocks["CHEMBL1458880"]["state"] == "SOURCE_STRUCTURE_UNAVAILABLE"
        assert blocks["CHEMBL1458880"]["record_count"] == 78
        assert j["provenance"]["snapshot_id"] == "chembl-snapshot-20261201T075425Z"

    def test_report_json_and_markdown(self, client):
        r = client.post("/layer-a/report/json", json={"structure": "C[n+]1ccccc1/C=N/O.[Cl-]"})
        assert r.status_code == 200
        j = r.json()
        assert j["identity_resolution"]["state"] == "EXACT_IDENTITY"
        assert j["evidence_by_candidate"][0]["molecule_id"] == "CHEMBL748"
        md = client.post("/layer-a/report/markdown", json={"structure": "C[n+]1ccccc1/C=N/O.[Cl-]"})
        assert md.status_code == 200
        assert "# Layer A Evidence Report" in md.text
        assert "Raw experimental evidence" in md.text

    def test_service_not_initialized_returns_503(self):
        from fastapi.testclient import TestClient

        old = layer_a_service._SERVICE
        try:
            layer_a_service._SERVICE = None
            c = TestClient(layer_a_service.app)
            assert c.get("/layer-a/health").status_code == 503
        finally:
            layer_a_service._SERVICE = old


# ===========================================================================
# Phase 3.8.12 review fixes: source consistency, index integrity, ID modes
# ===========================================================================


class TestSourceConsistencyAudit:
    def test_fixture_cache_has_no_source_variant_conflicts(self, tmp_path):
        cache = fx.write_fixture_cache_dir(tmp_path)
        audit = audit_cache_molecule_consistency(cache)
        assert audit["activities_total"] == 1112
        assert audit["molecule_ids_audited"] == 38
        assert audit["structure_conflict_count"] == 0
        assert audit["parent_conflict_count"] == 0
        assert audit["availability_conflict_count"] == 0
        assert audit["structure_conflicts"] == [] and audit["parent_conflicts"] == []

    def test_full_cache_consistency_audit(self):
        if not fx.FULL_CACHE.is_dir():
            pytest.skip("full frozen cache not present in this checkout (gitignored)")
        audit = audit_cache_molecule_consistency(fx.FULL_CACHE)
        assert audit["activities_total"] == 548827
        assert audit["molecule_ids_audited"] == 208112
        assert audit["activities_without_molecule_id"] == 0
        assert audit["structure_conflict_count"] == 0
        assert audit["parent_conflict_count"] == 0
        assert audit["availability_conflict_count"] == 0

    def _conflict_cache(self, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        rows = [
            {"activity_id": 1, "molecule_chembl_id": "M_CONSISTENT", "canonical_smiles": "CCO", "parent_molecule_chembl_id": "M_CONSISTENT"},
            {"activity_id": 2, "molecule_chembl_id": "M_CONSISTENT", "canonical_smiles": "CCO", "parent_molecule_chembl_id": "M_CONSISTENT"},
            {"activity_id": 3, "molecule_chembl_id": "M_SMILES_CONFLICT", "canonical_smiles": "CCO", "parent_molecule_chembl_id": "M_SMILES_CONFLICT"},
            {"activity_id": 4, "molecule_chembl_id": "M_SMILES_CONFLICT", "canonical_smiles": "CCN", "parent_molecule_chembl_id": "M_SMILES_CONFLICT"},
            {"activity_id": 5, "molecule_chembl_id": "M_PARENT_CONFLICT", "canonical_smiles": "CCC", "parent_molecule_chembl_id": "P1"},
            {"activity_id": 6, "molecule_chembl_id": "M_PARENT_CONFLICT", "canonical_smiles": "CCC", "parent_molecule_chembl_id": "P2"},
            {"activity_id": 7, "molecule_chembl_id": "M_AVAIL_CONFLICT", "canonical_smiles": None, "parent_molecule_chembl_id": "M_AVAIL_CONFLICT"},
            {"activity_id": 8, "molecule_chembl_id": "M_AVAIL_CONFLICT", "canonical_smiles": "CCCC", "parent_molecule_chembl_id": "M_AVAIL_CONFLICT"},
        ]
        (cache / "a.json").write_text(json.dumps({"activities": rows[:3]}), encoding="utf-8")
        (cache / "b.json").write_text(json.dumps({"activities": rows[3:]}), encoding="utf-8")
        return cache

    def test_conflicts_are_detected_with_variants_and_provenance(self, tmp_path):
        cache = self._conflict_cache(tmp_path)
        audit = audit_cache_molecule_consistency(cache)
        assert audit["structure_conflict_count"] == 2  # M_SMILES_CONFLICT + availability conflict
        assert audit["parent_conflict_count"] == 1
        assert audit["availability_conflict_count"] == 1
        sm = {c["molecule_id"]: c for c in audit["structure_conflicts"]}
        assert "M_SMILES_CONFLICT" in sm and "M_AVAIL_CONFLICT" in sm
        vs = {v["canonical_smiles"]: v for v in sm["M_SMILES_CONFLICT"]["structure_variants"]}
        assert vs["CCO"]["activity_ids"] == ["3"] and vs["CCN"]["activity_ids"] == ["4"]
        assert sm["M_SMILES_CONFLICT"]["source_files"] == ["a.json", "b.json"]
        avail = sm["M_AVAIL_CONFLICT"]
        assert avail["structure_availability_differs"] is True
        assert {v["canonical_smiles"] for v in avail["structure_variants"]} == {None, "CCCC"}
        par = audit["parent_conflicts"][0]
        assert par["molecule_id"] == "M_PARENT_CONFLICT"
        assert {v["parent_molecule_chembl_id"] for v in par["parent_variants"]} == {"P1", "P2"}

    def test_conflict_index_preserves_variants_and_abstains(self, tmp_path):
        cache = self._conflict_cache(tmp_path)
        idx = IdentityIndex.build_from_molecule_records(
            molecule_records_from_cache(cache), source_provenance={"fixture": "conflict"}
        )
        assert idx.manifest["counts"]["source_structure_conflicts"] == 2
        assert idx.manifest["counts"]["source_parent_conflicts"] == 1
        e = idx.get("M_SMILES_CONFLICT")
        assert e.status == "SOURCE_STRUCTURE_CONFLICT"
        assert e.raw_canonical_smiles is None, "conflict must not select a representative"
        assert set(e.structure_variants) == {"CCO", "CCN"}
        assert e.parent_variants == ["M_SMILES_CONFLICT"]
        a = idx.get("M_AVAIL_CONFLICT")
        assert a.status == "SOURCE_STRUCTURE_CONFLICT"
        assert a.structure_variants == [None, "CCCC"]
        p = idx.get("M_PARENT_CONFLICT")
        assert p.status == "SOURCE_PARENT_CONFLICT"
        assert p.parent_molecule_id is None and p.parent_variants == ["P1", "P2"]

        # Querying any variant must reach the conflict entry, never exact / never NO_MATCH.
        for structure in ("CCO", "CCN", "CCCC"):
            r = resolve_structure(structure, idx)
            conflict = [v for v in r.related_candidates if v.candidate_id in ("M_SMILES_CONFLICT", "M_AVAIL_CONFLICT")]
            assert conflict, f"{structure} did not surface a source-conflict candidate"
            assert r.exact_matches == () or all(v.candidate_id != "M_SMILES_CONFLICT" for v in r.exact_matches)
            assert all(v.candidate_id != "M_AVAIL_CONFLICT" for v in r.exact_matches)
            if any(v.candidate_id == "M_SMILES_CONFLICT" for v in conflict):
                assert r.abstained is True
                assert r.state in ("SOURCE_STRUCTURE_CONFLICT", "AMBIGUOUS_IDENTITY")
                assert all(v.candidate_id != "M_SMILES_CONFLICT" for v in r.exact_matches)
        r_n = resolve_structure("CCN", idx)
        assert r_n.state == "SOURCE_STRUCTURE_CONFLICT" and r_n.abstained
        assert "conflicting" in (r_n.abstention_reason or "")
        # ID mode also abstains for a conflicting ID.
        idres = resolve_source_molecule_id("M_SMILES_CONFLICT", idx)
        assert idres["state"] == "SOURCE_STRUCTURE_CONFLICT" and idres["abstained"] is True


def _mini_source(**overrides):
    base = {
        "snapshot_id": "test-snapshot",
        "cache_content_sha256": "a" * 64,
        "cache_manifest_sha256": "b" * 64,
        "candidate_sha256": "c" * 64,
        "candidate_manifest_sha256": "d" * 64,
    }
    base.update(overrides)
    return base


def _build_saved_mini_index(tmp_path):
    source = _mini_source()
    records = [
        {"molecule_id": "M1", "parent_molecule_id": "M1", "raw_canonical_smiles": "CCO"},
        {"molecule_id": "M2", "parent_molecule_id": "M2", "raw_canonical_smiles": "CCN"},
    ]
    idx = IdentityIndex.build_from_molecule_records(records, source_provenance=source)
    p = tmp_path / "identity_index.parquet"
    m = tmp_path / "identity_index.manifest.json"
    idx.save_parquet(p, m)
    return p, m, source


def _edit_manifest(manifest_path, **changes):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data.update(changes)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _rewrite_parquet_and_manifest(parquet_path, manifest_path, df, *, rows=None, columns=None, columns_list=None):
    df.to_parquet(parquet_path, index=False)
    sha = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["outputs"]["parquet_sha256"] = sha
    if rows is not None:
        data["outputs"]["rows"] = rows
    if columns is not None:
        data["outputs"]["columns"] = columns
    if columns_list is not None:
        data["outputs"]["columns_list"] = columns_list
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TestPersistedIndexValidation:
    def test_valid_index_loads_after_validation(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        loaded, summary = IdentityIndex.load_validated(
            p, m, expected_source=source, expected_snapshot_id="test-snapshot"
        )
        assert summary["ok"] is True
        assert summary["rows"] == 2
        assert set(loaded.entries) == {"M1", "M2"}
        assert summary["rdkit_version"]

    def test_missing_manifest_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        with pytest.raises(IndexValidationError, match="manifest"):
            IdentityIndex.load_validated(p, None, expected_source=source)
        with pytest.raises(IndexValidationError, match="manifest missing"):
            IdentityIndex.load_validated(p, tmp_path / "nope.json", expected_source=source)

    def test_corrupted_parquet_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        p.write_bytes(b"this is not a parquet file")
        with pytest.raises(IndexValidationError, match="SHA256 mismatch"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        # Even if the manifest hash is rewritten to match the corrupt bytes, the reader fails.
        _edit_manifest(m, outputs={**json.loads(m.read_text(encoding="utf-8"))["outputs"],
                                   "parquet_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        with pytest.raises(IndexValidationError):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_missing_output_hash_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        data = json.loads(m.read_text(encoding="utf-8"))
        data["outputs"].pop("parquet_sha256")
        m.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(IndexValidationError, match="parquet_sha256 missing"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_wrong_index_version_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        _edit_manifest(m, index_version="layer-a-identity-index-v999")
        with pytest.raises(IndexValidationError, match="index_version"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_wrong_policy_version_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        _edit_manifest(m, identity_policy_version="layer-a-identity-v999")
        with pytest.raises(IndexValidationError, match="identity_policy_version"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_old_v2_index_and_policy_are_rejected_under_v3(self, tmp_path):
        # Final review changed tautomer semantics: the v2 persisted index must not be silently
        # accepted under policy v3.
        p, m, source = _build_saved_mini_index(tmp_path)
        _edit_manifest(m, index_version="layer-a-identity-index-v2", identity_policy_version="layer-a-identity-v2")
        with pytest.raises(IndexValidationError, match="unsupported index_version"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        # Even if index_version is upgraded in the manifest, the policy version mismatch rejects.
        _edit_manifest(m, index_version="layer-a-identity-index-v3", identity_policy_version="layer-a-identity-v2")
        with pytest.raises(IndexValidationError, match="unsupported identity_policy_version"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_wrong_rdkit_version_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        _edit_manifest(m, rdkit_version="0.0.0")
        with pytest.raises(IndexValidationError, match="RDKit version mismatch"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        _edit_manifest(m, rdkit_version=None)
        with pytest.raises(IndexValidationError, match="no rdkit_version"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_stale_source_provenance_is_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        with pytest.raises(IndexValidationError, match="candidate_sha256"):
            IdentityIndex.load_validated(p, m, expected_source=_mini_source(candidate_sha256="e" * 64))
        with pytest.raises(IndexValidationError, match="cache_content_sha256"):
            IdentityIndex.load_validated(p, m, expected_source=_mini_source(cache_content_sha256="e" * 64))
        with pytest.raises(IndexValidationError, match="cache_manifest_sha256"):
            IdentityIndex.load_validated(p, m, expected_source=_mini_source(cache_manifest_sha256="e" * 64))
        with pytest.raises(IndexValidationError, match="snapshot_id"):
            IdentityIndex.load_validated(p, m, expected_source=source, expected_snapshot_id="other-snapshot")
        # Manifest carrying stale values (but hash-consistent parquet) is rejected against expected.
        data = json.loads(m.read_text(encoding="utf-8"))
        data["source_provenance"]["candidate_sha256"] = "f" * 64
        m.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(IndexValidationError, match="candidate_sha256"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_schema_mismatch_missing_and_unexpected_columns(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        df = pd.read_parquet(p)
        _rewrite_parquet_and_manifest(p, m, df.drop(columns=["skeleton_key"]))
        with pytest.raises(IndexValidationError, match="schema mismatch"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        # rebuild fresh for unexpected column
        d2 = tmp_path / "second"
        d2.mkdir()
        p2, m2, src2 = _build_saved_mini_index(d2)
        df2 = pd.read_parquet(p2)
        df2["unexpected_col"] = 1
        _rewrite_parquet_and_manifest(p2, m2, df2)
        with pytest.raises(IndexValidationError, match="schema mismatch"):
            IdentityIndex.load_validated(p2, m2, expected_source=src2)

    def test_row_count_and_duplicate_molecule_ids_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        df = pd.read_parquet(p)
        _rewrite_parquet_and_manifest(p, m, df.iloc[:1], rows=2)
        with pytest.raises(IndexValidationError, match="row count mismatch"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        d2 = tmp_path / "dup"
        d2.mkdir()
        p2, m2, src2 = _build_saved_mini_index(d2)
        df2 = pd.read_parquet(p2)
        dup = pd.concat([df2, df2.iloc[:1]], ignore_index=True)
        _rewrite_parquet_and_manifest(p2, m2, dup, rows=3)
        with pytest.raises(IndexValidationError, match="duplicate molecule_id"):
            IdentityIndex.load_validated(p2, m2, expected_source=src2)

    def test_invalid_status_and_missing_ok_field_rejected(self, tmp_path):
        p, m, source = _build_saved_mini_index(tmp_path)
        df = pd.read_parquet(p)
        df.loc[df.index[0], "status"] = "SOMETHING_ELSE"
        _rewrite_parquet_and_manifest(p, m, df)
        with pytest.raises(IndexValidationError, match="invalid status"):
            IdentityIndex.load_validated(p, m, expected_source=source)
        d2 = tmp_path / "okfield"
        d2.mkdir()
        p2, m2, src2 = _build_saved_mini_index(d2)
        df2 = pd.read_parquet(p2)
        df2.loc[df2.index[0], "full_smiles"] = None
        _rewrite_parquet_and_manifest(p2, m2, df2)
        with pytest.raises(IndexValidationError, match="missing required field"):
            IdentityIndex.load_validated(p2, m2, expected_source=src2)

    def test_conflict_rows_must_preserve_variants_and_no_representative(self, tmp_path):
        source = _mini_source()
        records = [
            {"molecule_id": "M_CONFLICT", "structure_variants": ["CCO", "CCN"], "parent_variants": ["M_CONFLICT"]},
        ]
        idx = IdentityIndex.build_from_molecule_records(records, source_provenance=source)
        p = tmp_path / "c.parquet"
        m = tmp_path / "c.manifest.json"
        idx.save_parquet(p, m)
        IdentityIndex.load_validated(p, m, expected_source=source)
        df = pd.read_parquet(p)
        df.loc[df.index[0], "structure_variants"] = json.dumps(["CCO"])
        _rewrite_parquet_and_manifest(p, m, df)
        with pytest.raises(IndexValidationError, match=">=2 distinct variants"):
            IdentityIndex.load_validated(p, m, expected_source=source)

    def test_service_fails_closed_and_never_silently_rebuilds(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        import np_core.layer_a.service as svc_mod

        candidate_manifest = tmp_path / "candidate.manifest.json"
        candidate_manifest.write_text("{}", encoding="utf-8")
        source = _mini_source(candidate_manifest_sha256=hashlib.sha256(candidate_manifest.read_bytes()).hexdigest())
        idx = IdentityIndex.build_from_molecule_records(
            [{"molecule_id": "M1", "parent_molecule_id": "M1", "raw_canonical_smiles": "CCO"}],
            source_provenance=source,
        )
        p = tmp_path / "identity_index.parquet"
        m = tmp_path / "identity_index.manifest.json"
        idx.save_parquet(p, m)

        fake_cache = SimpleNamespace(
            ok=True, aggregate_sha256=source["cache_content_sha256"], files=1, activities=1,
            manifest_sha256=source["cache_manifest_sha256"], problems=(), to_dict=lambda: {},
        )
        fake_cand = SimpleNamespace(
            ok=True, sha256=source["candidate_sha256"], rows=1, columns=45, to_dict=lambda: {},
        )
        fake_store = SimpleNamespace(provenance=lambda: {})

        def fake_verify_cache(*a, **kw):
            return fake_cache

        def fake_verify_candidate(*a, **kw):
            return fake_cand

        monkeypatch.setattr(svc_mod, "EXPECTED_CACHE_SHA256", source["cache_content_sha256"])
        monkeypatch.setattr(svc_mod, "EXPECTED_CANDIDATE_SHA256", source["candidate_sha256"])
        monkeypatch.setattr(svc_mod, "verify_cache", fake_verify_cache)
        monkeypatch.setattr(svc_mod, "verify_candidate", fake_verify_candidate)
        monkeypatch.setattr(svc_mod.RawEvidenceStore, "build", staticmethod(lambda **kw: fake_store))

        ok_svc = svc_mod.LayerAService.open(
            candidate_manifest=candidate_manifest,
            built_index_path=p,
            built_index_manifest=m,
            snapshot_id="test-snapshot",
        )
        assert ok_svc.state.integrity["identity_index"]["source"] == "validated_built_parquet"
        with pytest.raises(IndexValidationError, match="manifest"):
            svc_mod.LayerAService.open(
                candidate_manifest=candidate_manifest,
                built_index_path=p,
                built_index_manifest=None,
                snapshot_id="test-snapshot",
            )
        # Hash-corrupted index must fail closed, not fall back to rebuild.
        p.write_bytes(b"corrupted")
        with pytest.raises(IndexValidationError, match="SHA256 mismatch"):
            svc_mod.LayerAService.open(
                candidate_manifest=candidate_manifest,
                built_index_path=p,
                built_index_manifest=m,
                snapshot_id="test-snapshot",
            )


class TestExplicitIdQuerySemantics:
    def test_id_only_report_does_not_fabricate_parse_failure(self, fixture_store, fixture_index):
        report = build_id_evidence_report(
            store=fixture_store, index=fixture_index, molecule_ids=["CHEMBL42"]
        )
        assert report["query_mode"] == "explicit_molecule_ids"
        assert report["structure_resolution_requested"] is False
        assert "state" not in report["identity_resolution"]
        assert report["identity_resolution"]["results"][0]["state"] == "SOURCE_MOLECULE_RECORD"
        assert report["evidence_by_candidate"][0]["record_count"] == 531
        md = report_markdown(report)
        assert "Not applicable: no structure was supplied or standardized" in md
        assert "PARSE_FAILED" not in md

    def test_unknown_id_is_explicit_not_found_not_zero_success(self, fixture_store, fixture_index):
        report = build_id_evidence_report(
            store=fixture_store, index=fixture_index, molecule_ids=["CHEMBL_DOES_NOT_EXIST"]
        )
        res = report["identity_resolution"]["results"][0]
        assert res["state"] == "NOT_FOUND"
        assert res["abstained"] is True and res["retrieval_blocked"] is True
        assert res["abstention_reason"]
        block = report["evidence_by_candidate"][0]
        assert block["retrieval_blocked"] is True and block["record_count"] == 0

    def test_missing_source_structure_id_allows_explicit_raw_retrieval(self, fixture_store, fixture_index):
        report = build_id_evidence_report(
            store=fixture_store, index=fixture_index, molecule_ids=["CHEMBL1458880"]
        )
        res = report["identity_resolution"]["results"][0]
        assert res["state"] == "SOURCE_STRUCTURE_UNAVAILABLE"
        assert res["abstained"] is True
        assert res["retrieval_blocked"] is False
        assert report["evidence_by_candidate"][0]["record_count"] == 78

    def test_standardization_failure_state_and_id_retrieval(self, fixture_store):
        idx = IdentityIndex([standardize_molecule("BAD_SOURCE", "BAD_SOURCE", "not_a_smiles")])
        res = resolve_source_molecule_id("BAD_SOURCE", idx)
        assert res["state"] == "PARSE_FAILED" and res["abstained"] is True
        report = build_id_evidence_report(store=fixture_store, index=idx, molecule_ids=["BAD_SOURCE"])
        item = report["identity_resolution"]["results"][0]
        assert item["state"] == "PARSE_FAILED"
        assert item["retrieval_blocked"] is False
        assert report["structure_resolution_requested"] is False

    def test_unexpected_identity_check_exception_fails_closed(self, fixture_store, fixture_index, monkeypatch):
        import np_core.layer_a.report as report_mod

        called = {"retrieve": 0}
        real_retrieve = fixture_store.retrieve_for_molecule_ids

        def tracking_retrieve(mids):
            called["retrieve"] += 1
            return real_retrieve(mids)

        def boom(*a, **kw):
            raise RuntimeError("identity check exploded")

        monkeypatch.setattr(report_mod, "_id_resolution_entry", boom)
        monkeypatch.setattr(fixture_store, "retrieve_for_molecule_ids", tracking_retrieve)
        with pytest.raises(RuntimeError, match="identity check exploded"):
            build_id_evidence_report(store=fixture_store, index=fixture_index, molecule_ids=["CHEMBL42"])
        assert called["retrieve"] == 0, "retrieval must not run after an identity check exception"

    def test_mixed_query_keeps_structure_and_ids_separate(self, fixture_store, fixture_index):
        report = build_mixed_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
            store=fixture_store,
            index=fixture_index,
            molecule_ids=["CHEMBL_ABSENT"],
        )
        assert report["query_mode"] == "structure_and_explicit_molecule_ids"
        assert report["structure_resolution_requested"] is True
        assert report["identity_resolution"]["state"] == "EXACT_IDENTITY"
        assert [b["molecule_id"] for b in report["evidence_by_candidate"]] == ["CHEMBL42"]
        assert report["explicit_id_resolution"]["results"][0]["state"] == "NOT_FOUND"
        assert report["explicit_id_evidence"][0]["retrieval_blocked"] is True

    def test_api_id_only_query(self, fixture_store, fixture_index):
        from fastapi.testclient import TestClient

        old = layer_a_service._SERVICE
        try:
            layer_a_service.init_app(
                layer_a_service.LayerAService(
                    layer_a_service.ServiceState(
                        store=fixture_store, index=fixture_index, snapshot_id="chembl-snapshot-20261201T075425Z"
                    )
                )
            )
            c = TestClient(layer_a_service.app)
            r = c.post("/layer-a/report/json", json={"molecule_ids": ["CHEMBL42"]})
            assert r.status_code == 200
            j = r.json()
            assert j["query_mode"] == "explicit_molecule_ids"
            assert j["identity_resolution"]["results"][0]["state"] == "SOURCE_MOLECULE_RECORD"
            md = c.post("/layer-a/report/markdown", json={"molecule_ids": ["CHEMBL42"]})
            assert md.status_code == 200 and "structure-based identity resolution was not requested" in md.text
            # unknown IDs explicit
            r2 = c.post("/layer-a/report/json", json={"molecule_ids": ["NOPE"]})
            assert r2.json()["identity_resolution"]["results"][0]["state"] == "NOT_FOUND"
            # evidence raw unknown is NOT_FOUND not zero-record success
            r3 = c.post("/layer-a/evidence/raw", json={"molecule_ids": ["NOPE"]})
            b = r3.json()["blocks"][0]
            assert b["state"] == "NOT_FOUND" and b["retrieval_blocked"] is True
            # missing manifest for built index at service level is covered in TestPersistedIndexValidation
        finally:
            layer_a_service._SERVICE = old

    def test_api_unexpected_resolver_exception_fails_closed(self, fixture_store, fixture_index, monkeypatch):
        from fastapi.testclient import TestClient

        import np_core.layer_a.service as svc_mod

        old = layer_a_service._SERVICE
        called = {"retrieve": 0}
        real_retrieve = fixture_store.retrieve_for_molecule_ids

        def tracking_retrieve(mids):
            called["retrieve"] += 1
            return real_retrieve(mids)

        def boom(*a, **kw):
            raise RuntimeError("resolver exploded")

        monkeypatch.setattr(svc_mod, "resolve_source_molecule_id", boom)
        monkeypatch.setattr(fixture_store, "retrieve_for_molecule_ids", tracking_retrieve)
        try:
            layer_a_service.init_app(
                layer_a_service.LayerAService(
                    layer_a_service.ServiceState(
                        store=fixture_store, index=fixture_index, snapshot_id="chembl-snapshot-20261201T075425Z"
                    )
                )
            )
            c = TestClient(layer_a_service.app, raise_server_exceptions=True)
            with pytest.raises(RuntimeError, match="resolver exploded"):
                c.post("/layer-a/evidence/raw", json={"molecule_ids": ["CHEMBL42"]})
            assert called["retrieve"] == 0
        finally:
            layer_a_service._SERVICE = old


class TestNoIdentifierOnlyRelationshipProof:
    def test_same_parent_inchikey_different_structure_never_exact_or_parent_salt(self, fixture_index):
        # CHEMBL191083 and CHEMBL405110 share parent InChIKey RBTBFTRPCNLSDE-UHFFFAOYSA-N but
        # standardized parent structures are graph-non-isomorphic (full InChIKeys differ too).
        e1 = fixture_index.get("CHEMBL191083")
        e2 = fixture_index.get("CHEMBL405110")
        assert e1.parent_inchikey == e2.parent_inchikey == "RBTBFTRPCNLSDE-UHFFFAOYSA-N"
        assert e1.parent_smiles != e2.parent_smiles
        comp = graph_comparison(e1.parent_smiles, e2.parent_smiles)
        assert comp["graph_isomorphic"] is False
        r = resolve_structure(e1.full_smiles, fixture_index)
        assert [v.candidate_id for v in r.exact_matches] == ["CHEMBL191083"]
        rel = {v.candidate_id: v for v in r.related_candidates}
        assert "CHEMBL405110" in rel
        assert rel["CHEMBL405110"].resolution_state is not ResolutionState.PARENT_OR_SALT_RELATION
        assert rel["CHEMBL405110"].resolution_state is ResolutionState.CONSTITUTION_ONLY_MATCH
        assert Observation.PARENT_INCHIKEY_MATCH in rel["CHEMBL405110"].observations

    def test_shared_parent_inchikey_with_noniso_parent_is_not_parent_salt(self, fixture_index):
        # CHEMBL1237146 (dibromide) and CHEMBL498770 share parent InChIKey but parent graphs differ.
        e1 = fixture_index.get("CHEMBL1237146")
        e2 = fixture_index.get("CHEMBL498770")
        assert e1.parent_inchikey == e2.parent_inchikey
        assert e1.parent_smiles != e2.parent_smiles
        r = resolve_structure(e2.full_smiles, fixture_index)
        assert [v.candidate_id for v in r.exact_matches] == ["CHEMBL498770"]
        rel = [v for v in r.related_candidates if v.candidate_id == "CHEMBL1237146"]
        assert rel, "same-InChIKey related candidate must be listed"
        assert rel[0].resolution_state is not ResolutionState.PARENT_OR_SALT_RELATION
        assert Observation.PARENT_INCHIKEY_MATCH in rel[0].observations
        assert rel[0].resolution_state in (ResolutionState.CONSTITUTION_ONLY_MATCH, ResolutionState.STEREO_UNSPECIFIED_MATCH)

    def test_parent_salt_requires_graph_isomorphism_not_identifier(self):
        idx = IdentityIndex([
            standardize_molecule("A_PARENT", "A_PARENT", "c1ccccc1"),
            standardize_molecule("A_ATTACHED", "A_PARENT", "c1ccccc1C"),
            standardize_molecule("A_SUBJ", "A_SUBJ", "c1ccccc1.Cl"),
        ])
        # 'c1ccccc1C' should not be treated as toluene parent equivalent, and graph mismatch persists.
        r = resolve_structure("c1ccc(C)cc1Cl", idx)  # chlorotoluene is not a salt of toluene/benzene
        assert r.exact_matches == ()
        for v in r.related_candidates:
            assert v.resolution_state is not ResolutionState.EXACT_IDENTITY
            assert v.resolution_state is not ResolutionState.PARENT_OR_SALT_RELATION


# ===========================================================================
# Final review fixes: request validation, mixed Markdown, tautomer stereo guard
# ===========================================================================


class TestReportRequestValidation:
    @pytest.fixture()
    def client_and_spy(self, fixture_store, fixture_index, monkeypatch):
        from fastapi.testclient import TestClient

        import np_core.layer_a.service as svc_mod

        calls = {"retrieve": 0, "resolve": 0}
        real_retrieve = fixture_store.retrieve_for_molecule_ids
        real_resolve = svc_mod.resolve_structure

        def tracked_retrieve(mids):
            calls["retrieve"] += 1
            return real_retrieve(mids)

        def tracked_resolve(*a, **kw):
            calls["resolve"] += 1
            return real_resolve(*a, **kw)

        monkeypatch.setattr(fixture_store, "retrieve_for_molecule_ids", tracked_retrieve)
        monkeypatch.setattr(svc_mod, "resolve_structure", tracked_resolve)
        old = layer_a_service._SERVICE
        layer_a_service.init_app(
            layer_a_service.LayerAService(
                layer_a_service.ServiceState(
                    store=fixture_store, index=fixture_index, snapshot_id="chembl-snapshot-20261201T075425Z"
                )
            )
        )
        try:
            yield TestClient(layer_a_service.app), calls
        finally:
            layer_a_service._SERVICE = old

    @pytest.mark.parametrize("endpoint", ["/layer-a/report/json", "/layer-a/report/markdown"])
    @pytest.mark.parametrize("body", [{"structure": ""}, {"structure": "   "}, {"structure": "\t\n"}])
    def test_empty_and_whitespace_structure_rejected_without_retrieval(self, client_and_spy, endpoint, body):
        client, calls = client_and_spy
        r = client.post(endpoint, json=body)
        assert r.status_code == 422
        if endpoint.endswith("json"):
            detail = r.json()["detail"]
            assert isinstance(detail, list) and any("non-empty" in e.get("msg", "") for e in detail)
        assert calls["retrieve"] == 0
        assert calls["resolve"] == 0
        assert "PARSE_FAILED" not in r.text

    @pytest.mark.parametrize("endpoint", ["/layer-a/report/json", "/layer-a/report/markdown"])
    def test_null_structure_with_valid_ids_is_accepted(self, client_and_spy, endpoint):
        client, _ = client_and_spy
        r = client.post(endpoint, json={"structure": None, "molecule_ids": ["CHEMBL42"]})
        assert r.status_code == 200
        if endpoint.endswith("json"):
            j = r.json()
            assert j["query_mode"] == "explicit_molecule_ids"
            assert j["structure_resolution_requested"] is False
            assert j["evidence_by_candidate"][0]["record_count"] == 531
        else:
            assert "explicit_molecule_ids" in r.text or "mode: explicit_molecule_ids" in r.text

    @pytest.mark.parametrize("endpoint", ["/layer-a/report/json", "/layer-a/report/markdown"])
    def test_valid_structure_only_and_mixed_accepted(self, client_and_spy, endpoint):
        client, _ = client_and_spy
        r = client.post(endpoint, json={"structure": "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1"})
        assert r.status_code == 200
        r2 = client.post(endpoint, json={"structure": "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", "molecule_ids": ["CHEMBL42"]})
        assert r2.status_code == 200
        if endpoint.endswith("json"):
            j = r2.json()
            assert j["query_mode"] == "structure_and_explicit_molecule_ids"
            assert j["evidence_by_candidate"][0]["record_count"] == 531
            assert j["explicit_id_evidence"][0]["molecule_id"] == "CHEMBL42"

    @pytest.mark.parametrize("endpoint", ["/layer-a/report/json", "/layer-a/report/markdown"])
    def test_missing_both_structure_and_ids_still_422(self, client_and_spy, endpoint):
        client, calls = client_and_spy
        r = client.post(endpoint, json={})
        assert r.status_code == 422
        assert calls["retrieve"] == 0

    def test_raw_structure_whitespace_preserved_for_valid_input(self, client_and_spy):
        # Leading/trailing whitespace around a valid structure is not stripped from provenance.
        client, _ = client_and_spy
        raw = " CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1 "
        r = client.post("/layer-a/report/json", json={"structure": raw})
        # Whatever the parser accepts, input provenance must retain the exact submitted string.
        assert r.status_code == 200
        assert r.json()["input"]["raw"] == raw


class TestMixedMarkdownExplicitEvidence:
    def test_mixed_markdown_contains_separate_explicit_id_section_and_matches_json(self, fixture_store, fixture_index):
        structure = "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1"
        mixed = build_mixed_evidence_report(
            structure, store=fixture_store, index=fixture_index, molecule_ids=["CHEMBL41"]
        )
        md = report_markdown(mixed)
        assert "## Explicit molecule-ID evidence" in md
        assert "### Requested molecule ID `CHEMBL41`" in md
        # structure section has only CHEMBL42, explicit section has CHEMBL41, no cross-duplication
        struct_part = md.split("## Explicit molecule-ID evidence")[0]
        id_part = md.split("## Explicit molecule-ID evidence", 1)[1]
        raw_struct = struct_part.split("## Raw experimental evidence")[1]
        assert "### Source molecule `CHEMBL42`" in raw_struct
        assert "### Source molecule `CHEMBL41`" not in raw_struct
        assert "### Requested molecule ID `CHEMBL41`" in id_part
        assert "### Source molecule `CHEMBL42`" not in id_part
        # counts/hash in markdown match JSON for the explicit block
        json_block = mixed["explicit_id_evidence"][0]
        assert f"- Record count: {json_block['record_count']}" in id_part
        assert f"`{json_block['activity_ids_sha256']}`" in id_part
        assert json_block["record_count"] > 0

    def test_mixed_markdown_unknown_id_blocked_honestly(self, fixture_store, fixture_index):
        mixed = build_mixed_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
            store=fixture_store,
            index=fixture_index,
            molecule_ids=["CHEMBL_UNKNOWN_FINAL"],
        )
        md = report_markdown(mixed)
        id_part = md.split("## Explicit molecule-ID evidence", 1)[1]
        assert "Requested molecule ID `CHEMBL_UNKNOWN_FINAL`" in id_part
        assert "Retrieval state: `NOT_FOUND`".replace("Retrieval state", "Resolution state") in id_part
        assert "Retrieval blocked: `True`" in id_part
        assert "Record count: 0" in id_part
        assert "Activity ID set SHA256: not available (retrieval blocked)" in id_part
        json_block = mixed["explicit_id_evidence"][0]
        assert json_block["retrieval_blocked"] is True

    def test_mixed_markdown_unavailable_structure_retrievable_and_distinguishable(self, fixture_store, fixture_index):
        mixed = build_mixed_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
            store=fixture_store,
            index=fixture_index,
            molecule_ids=["CHEMBL1458880", "CHEMBL_UNKNOWN_FINAL"],
        )
        md = report_markdown(mixed)
        id_part = md.split("## Explicit molecule-ID evidence", 1)[1]
        assert "Requested molecule ID `CHEMBL1458880`" in id_part
        assert "Resolution state: `SOURCE_STRUCTURE_UNAVAILABLE`" in id_part
        assert "Retrieval blocked: `False`" in id_part
        assert "Record count: 78" in id_part
        assert "Resolution state: `NOT_FOUND`" in id_part
        assert "Retrieval blocked: `True`" in id_part
        # JSON and Markdown agree on the hash for CHEMBL1458880
        b = next(x for x in mixed["explicit_id_evidence"] if x["molecule_id"] == "CHEMBL1458880")
        assert f"`{b['activity_ids_sha256']}`" in id_part
        # never combined into structure evidence
        assert [b["molecule_id"] for b in mixed["evidence_by_candidate"]] == ["CHEMBL42"]

    def test_mixed_markdown_source_conflict_id(self, fixture_store, fixture_index):
        from np_core.layer_a.index import IndexedMolecule, IdentityIndex as II

        entries = [e for e in fixture_index.entries.values() if e.molecule_id != "CHEMBL41"]
        conflict = IndexedMolecule(
            molecule_id="CHEMBL41",
            parent_molecule_id="CHEMBL41",
            raw_canonical_smiles=None,
            status="SOURCE_STRUCTURE_CONFLICT",
            error_code="SOURCE_STRUCTURE_CONFLICT",
            error_message="synthetic conflict for report rendering test",
            structure_variants=["CCO", "CCN"],
            parent_variants=["CHEMBL41"],
        )
        idx = II(entries + [conflict])
        mixed = build_mixed_evidence_report(
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
            store=fixture_store,
            index=idx,
            molecule_ids=["CHEMBL41"],
        )
        id_block = mixed["explicit_id_evidence"][0]
        assert id_block["state"] == "SOURCE_STRUCTURE_CONFLICT"
        assert id_block["retrieval_blocked"] is False
        md = report_markdown(mixed)
        id_part = md.split("## Explicit molecule-ID evidence", 1)[1]
        assert "Resolution state: `SOURCE_STRUCTURE_CONFLICT`" in id_part
        assert f"- Record count: {id_block['record_count']}" in id_part
        assert f"`{id_block['activity_ids_sha256']}`" in id_part
        assert "not a structure-based identity assertion" in md
        assert "CHEMBL42" not in id_part


class TestG01IncludeRelatedIsDisplayOnly:
    """G-01 regression: omit-related display must not change state or abstention.

    Every case runs both include_related values against the same index and asserts
    state, abstention and considered-candidate ids are invariant; only the returned
    related list changes.
    """

    @pytest.mark.parametrize(
        "smiles",
        [
            "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",  # exact clozapine
            "CC(N)Cc1ccccc1",                         # unspecified stereo (racemic amphetamine class)
            "C[C@H](N)Cc1ccccc1",                      # specified stereo + related enantiomer
            "C[C@H](O)C(=O)O",                         # stereo-unspecified match
            "O=c1cccc[nH]1",                           # tautomer-related
            "CCO",                                     # genuine no match
            "not_a_smiles",                            # parse failure
        ],
    )
    def test_state_and_abstention_are_invariant(self, smiles, fixture_index):
        shown = resolve_structure(smiles, fixture_index, include_related=True)
        hidden = resolve_structure(smiles, fixture_index, include_related=False)
        assert shown.state == hidden.state
        assert shown.abstained is hidden.abstained
        assert shown.abstention_reason == hidden.abstention_reason
        assert [v.candidate_id for v in shown.exact_matches] == [
            v.candidate_id for v in hidden.exact_matches
        ]
        assert shown.query.get("candidate_ids_considered") == hidden.query.get(
            "candidate_ids_considered"
        )
        if shown.related_candidates:
            assert hidden.related_candidates == ()
            assert any("include_related=False" in n for n in hidden.notes)
        else:
            assert hidden.related_candidates == ()
        if shown.abstained:
            assert hidden.abstained is True
            assert hidden.abstention_reason

    def test_ambiguous_multi_candidate_stays_ambiguous_when_related_hidden(self):
        # Two source molecules with the same unspecified stereochemistry: a
        # multi-candidate bucket. Hiding related must never collapse it to NO_MATCH.
        from np_core.layer_a.index import IdentityIndex as II, standardize_molecule
        idx = II([
            standardize_molecule("A", "A", "CC(N)Cc1ccccc1"),
            standardize_molecule("B", "B", "CC(N)Cc1ccccc1"),
        ])
        shown = resolve_structure("CC(N)Cc1ccccc1", idx, include_related=True)
        hidden = resolve_structure("CC(N)Cc1ccccc1", idx, include_related=False)
        assert shown.state == hidden.state == "AMBIGUOUS_IDENTITY"
        assert shown.abstained is hidden.abstained is True
        assert len(shown.related_candidates) == 2
        assert hidden.related_candidates == ()
        assert "2 related candidate(s)" in " ".join(hidden.notes)
        assert all(v.resolution_state is not ResolutionState.EXACT_IDENTITY
                   for v in shown.related_candidates)

    def test_exact_match_hidden_related_keeps_exact_and_records_omission(self):
        from np_core.layer_a.index import IdentityIndex as II, standardize_molecule
        idx = II([
            standardize_molecule("EXACT", "EXACT", "C[C@H](N)Cc1ccccc1"),
            standardize_molecule("ENANT", "ENANT", "C[C@@H](N)Cc1ccccc1"),
        ])
        shown = resolve_structure("C[C@H](N)Cc1ccccc1", idx, include_related=True)
        hidden = resolve_structure("C[C@H](N)Cc1ccccc1", idx, include_related=False)
        assert shown.state == hidden.state == "EXACT_IDENTITY"
        assert hidden.abstained is False
        assert [v.candidate_id for v in hidden.exact_matches] == ["EXACT"]
        assert shown.related_candidates and hidden.related_candidates == ()
        assert "1 related candidate(s)" in " ".join(hidden.notes)

    def test_no_match_remains_explicit_with_both_flags(self, fixture_index):
        for flag in (True, False):
            r = resolve_structure("CCO", fixture_index, include_related=flag)
            assert r.state == "NO_MATCH" and r.abstained is False
            assert r.exact_matches == () and r.related_candidates == ()
            assert "not evidence of inactivity" in " ".join(r.notes)

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[3] / "data" / "layer_a_identity_index" / "identity_index.parquet").exists()
        or not (Path(__file__).resolve().parents[3] / "data" / "layer_a_identity_index" / "identity_index.manifest.json").exists(),
        reason="full frozen identity index v3 not present in this checkout",
    )
    def test_full_frozen_index_racemic_amphetamine_never_false_no_match(self):
        """Audit G-01 witness: the real v3 index must keep AMBIGUOUS_IDENTITY/abstained
        with both include_related values and the same two candidates considered."""
        root = Path(__file__).resolve().parents[3]
        idx_dir = root / "data" / "layer_a_identity_index"
        manifest = json.loads((idx_dir / "identity_index.manifest.json").read_text(encoding="utf-8"))
        sp = manifest["source_provenance"]
        expected = {k: sp[k] for k in (
            "snapshot_id", "cache_content_sha256", "cache_manifest_sha256",
            "candidate_sha256", "candidate_manifest_sha256",
        )}
        index, _ = IdentityIndex.load_validated(
            idx_dir / "identity_index.parquet",
            idx_dir / "identity_index.manifest.json",
            expected_source=expected,
            expected_snapshot_id="chembl-snapshot-20261201T075425Z",
        )
        shown = resolve_structure("CC(N)Cc1ccccc1", index, include_related=True)
        hidden = resolve_structure("CC(N)Cc1ccccc1", index, include_related=False)
        assert shown.state == hidden.state == "AMBIGUOUS_IDENTITY"
        assert shown.abstained is hidden.abstained is True
        assert shown.abstention_reason == hidden.abstention_reason
        assert [v.candidate_id for v in shown.exact_matches] == []
        assert [v.candidate_id for v in hidden.exact_matches] == []
        assert [v.candidate_id for v in shown.related_candidates] == ["CHEMBL19393", "CHEMBL612"]
        assert hidden.related_candidates == ()
        assert set(shown.query["candidate_ids_considered"]) == {"CHEMBL19393", "CHEMBL612"}
        assert hidden.query["candidate_ids_considered"] == shown.query["candidate_ids_considered"]
        assert "2 related candidate(s)" in " ".join(hidden.notes)


class TestTautomerStereoGuard:
    def test_rdkit_tautomer_canonicalization_loses_stereo_in_known_cases(self):
        # Actual RDKit behavior in this environment: alpha-chiral ketone/enol loses specified
        # tetrahedral config during canonicalization; E-oxime E/Z is flattened.
        a = tautomer_candidate_info("C[C@H](C(=O)C)N")
        b = tautomer_candidate_info("C[C@H](C(O)=C)N")
        assert a["candidate_smiles"] == b["candidate_smiles"] == "CC(=O)C(C)N"
        assert a["stereo_preserved"] is False and b["stereo_preserved"] is False
        assert a["specified_before"] and not a["specified_after"]
        ox = tautomer_candidate_info("C/C=N/O")
        assert ox["stereo_preserved"] is False
        assert ox["specified_before"] == [["Bond_Double", 1, "Bond_Trans"]]
        assert ox["specified_after"] == []

    def test_safe_tautomer_pair_without_stereo_still_tautomer_candidate(self):
        idx = IdentityIndex([
            standardize_molecule("SYN_PYR", "SYN_PYR", "O=c1cccc[nH]1"),
            standardize_molecule("SYN_HYD", "SYN_HYD", "Oc1ccccn1"),
        ])
        info = tautomer_candidate_info("Oc1ccccn1")
        assert info["stereo_preserved"] is True
        r = resolve_structure("O=c1cccc[nH]1", idx)
        assert [v.candidate_id for v in r.exact_matches] == ["SYN_PYR"]
        rel = {v.candidate_id: v for v in r.related_candidates}["SYN_HYD"]
        assert rel.resolution_state is ResolutionState.TAUTOMER_DIFFERENCE
        assert Observation.TAUTOMER_CANDIDATE in rel.observations

    def test_tautomer_pair_with_chiral_substituent_preserved_stays_tautomer_difference(self):
        idx = IdentityIndex([
            standardize_molecule("PYR_R", "PYR_R", "C[C@@H](N)c1cccc(=O)[nH]1"),
            standardize_molecule("HYD_R", "HYD_R", "C[C@@H](N)c1cccc(O)n1"),
        ])
        r = resolve_structure("C[C@@H](N)c1cccc(=O)[nH]1", idx)
        assert [v.candidate_id for v in r.exact_matches] == ["PYR_R"]
        rel = {v.candidate_id: v for v in r.related_candidates}["HYD_R"]
        assert rel.resolution_state is ResolutionState.TAUTOMER_DIFFERENCE
        assert rel.details["query_tautomer_stereo_preserved"] is True
        assert rel.details["candidate_tautomer_stereo_preserved"] is True

    def test_tautomer_candidates_match_but_stereo_lost_abstains(self):
        # alpha-chiral keto/enol: candidates coincide (CC(=O)C(C)N), but both lose the specified
        # tetrahedral centre: must be AMBIGUOUS_IDENTITY + TAUTOMER_STEREO_UNSAFE, no TAUTOMER_DIFFERENCE.
        idx = IdentityIndex([
            standardize_molecule("KETO_R", "KETO_R", "C[C@H](C(=O)C)N"),
            standardize_molecule("ENOL_R", "ENOL_R", "C[C@H](C(O)=C)N"),
        ])
        r = resolve_structure("C[C@H](C(=O)C)N", idx)
        assert [v.candidate_id for v in r.exact_matches] == ["KETO_R"]
        rel = {v.candidate_id: v for v in r.related_candidates}["ENOL_R"]
        assert rel.resolution_state is ResolutionState.AMBIGUOUS_IDENTITY
        assert rel.resolution_state is not ResolutionState.TAUTOMER_DIFFERENCE
        assert Observation.TAUTOMER_CANDIDATE in rel.observations
        assert Observation.TAUTOMER_STEREO_UNSAFE in rel.observations
        assert rel.details["query_tautomer_stereo_preserved"] is False
        assert "lost or altered" in rel.reason

    def test_stereoisomer_pair_must_not_become_tautomer_relationship(self):
        idx = IdentityIndex([
            standardize_molecule("R", "R", "C[C@@H](N)C(=O)O"),
            standardize_molecule("S", "S", "C[C@H](N)C(=O)O"),
            standardize_molecule("U", "U", "CC(N)C(=O)O"),
        ])
        r = resolve_structure("C[C@@H](N)C(=O)O", idx)
        assert [v.candidate_id for v in r.exact_matches] == ["R"]
        rels = {v.candidate_id: v for v in r.related_candidates}
        assert rels["S"].resolution_state is ResolutionState.STEREOISOMER_DIFFERENCE
        assert rels["U"].resolution_state is ResolutionState.STEREO_UNSPECIFIED_MATCH
        assert all(v.resolution_state is not ResolutionState.TAUTOMER_DIFFERENCE for v in r.related_candidates)

    def test_ez_pair_and_oxime_isomer_not_tautomer_relationship(self):
        for a, b in (("C/C=C/C(=O)O", "C/C=C\\C(=O)O"), ("C/C=N/O", "C/C=N\\O")):
            idx = IdentityIndex([
                standardize_molecule("A", "A", a),
                standardize_molecule("B", "B", b),
            ])
            r = resolve_structure(a, idx)
            assert [v.candidate_id for v in r.exact_matches] == ["A"]
            rel = {v.candidate_id: v for v in r.related_candidates}["B"]
            assert rel.resolution_state is ResolutionState.STEREOISOMER_DIFFERENCE
            assert rel.resolution_state is not ResolutionState.TAUTOMER_DIFFERENCE

    def test_unspecified_stereo_abstains_not_tautomer(self):
        idx = IdentityIndex([
            standardize_molecule("A", "A", "CC(N)c1ccccc1"),
            standardize_molecule("B", "B", "CC(=N)c1ccccc1"),
        ])
        r = resolve_structure("CC(N)c1ccccc1", idx)
        rels = r.related_candidates
        assert all(v.resolution_state is not ResolutionState.EXACT_IDENTITY for v in rels)
        assert all(v.resolution_state is not ResolutionState.TAUTOMER_DIFFERENCE for v in rels)
        if not r.exact_matches:
            assert r.abstained is True

    def test_chiral_amide_imid_tautomer_candidates_coincide_but_abstain(self):
        # Real RDKit case: C[C@@H](N)C(N)=O and C[C@@H](N)C(=N)O share amide/imine
        # connectivity and identical tautomer candidate CC(N)C(N)=O; unspecified stereo
        # triggers STEREO_UNSPECIFIED_MATCH abstention before tautomer interpretation.
        idx = IdentityIndex([
            standardize_molecule("AMIDE", "AMIDE", "C[C@@H](N)C(N)=O"),
            standardize_molecule("IMID", "IMID", "C[C@@H](N)C(=N)O"),
        ])
        assert tautomer_candidate_smiles("C[C@@H](N)C(N)=O") == "CC(N)C(N)=O"
        assert tautomer_candidate_smiles("C[C@@H](N)C(=N)O") == "CC(N)C(N)=O"
        r = resolve_structure("C[C@@H](N)C(=N)O", idx)
        assert r.exact_matches == ()
        assert r.abstained is True
        assert r.state == "AMBIGUOUS_IDENTITY"
        assert all(v.resolution_state is not ResolutionState.TAUTOMER_DIFFERENCE for v in r.related_candidates)
        assert all(v.resolution_state is not ResolutionState.EXACT_IDENTITY for v in r.related_candidates)

    def test_tautomer_relation_requires_safe_audit_even_when_candidates_equal(self):
        # Synthetic guard check: equal candidates with unsafe flags must never be TAUTOMER_DIFFERENCE.
        import np_core.layer_a.resolver as rmod

        def unsafe_info(smiles):
            return {
                "candidate_smiles": "CC(=O)C(C)N",
                "stereo_preserved": False,
                "stereo_unsafe": True,
                "specified_before": [["Atom_Tetrahedral", 1, "Tet_CW"]],
                "specified_after": [],
            }

        orig = rmod.tautomer_candidate_info
        try:
            rmod.tautomer_candidate_info = unsafe_info
            idx = IdentityIndex([
                standardize_molecule("KETO", "KETO", "C[C@H](C(=O)C)N"),
                standardize_molecule("ENOL", "ENOL", "C[C@H](C(O)=C)N"),
            ])
            r = resolve_structure("C[C@H](C(=O)C)N", idx)
            for v in r.related_candidates:
                if v.candidate_id == "ENOL":
                    assert v.resolution_state is ResolutionState.AMBIGUOUS_IDENTITY
                    assert Observation.TAUTOMER_STEREO_UNSAFE in v.observations
        finally:
            rmod.tautomer_candidate_info = orig

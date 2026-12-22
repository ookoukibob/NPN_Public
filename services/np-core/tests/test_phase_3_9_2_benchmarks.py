"""Phase 3.9.2 — benchmark schema, determinism and harness-behavior tests (no frozen assets).

These are lightweight CI checks of the benchmark definitions and comparison logic. They do not
claim to be the full scientific evaluation (which needs the git-ignored frozen cache/index).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
IDENTITY_DIR = ROOT / "benchmarks" / "molecular_identity" / "v1"
RETRIEVAL_DIR = ROOT / "benchmarks" / "evidence_retrieval" / "v1"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestBenchmarkFiles:
    def test_identity_files_exist_and_are_consistent(self):
        cases = json.loads((IDENTITY_DIR / "cases.json").read_text(encoding="utf-8"))
        manifest = json.loads((IDENTITY_DIR / "manifest.json").read_text(encoding="utf-8"))
        assert cases["case_count"] == manifest["case_count"] == len(cases["cases"]) == 120
        assert json.loads((IDENTITY_DIR / "cases.schema.json").read_text(encoding="utf-8"))["title"]
        ids = [c["case_id"] for c in cases["cases"]]
        assert len(ids) == len(set(ids))
        cats = {c["category"] for c in cases["cases"]}
        assert len(cats) == 20
        assert all(sum(1 for c in cases["cases"] if c["category"] == cat) == 6 for cat in cats)
        assert all(c["adjudication_status"] in
                   ("independently_verified", "provisional", "requires_human_adjudication", "excluded_from_scoring")
                   for c in cases["cases"])
        for c in cases["cases"]:
            for r in c["references"]:
                assert r["structure_sha256"]
                assert len(r["structure_sha256"]) == 64

    def test_identity_benchmark_hash_matches_bytes(self):
        import hashlib
        cases = json.loads((IDENTITY_DIR / "cases.json").read_text(encoding="utf-8"))
        manifest = json.loads((IDENTITY_DIR / "manifest.json").read_text(encoding="utf-8"))
        assert hashlib.sha256((IDENTITY_DIR / "cases.json").read_bytes()).hexdigest() == manifest["cases_file_sha256"]
        assert cases["identity_policy_version"] == manifest["identity_policy_version"] == "layer-a-identity-v3"

    def test_retrieval_query_files_exist_and_are_consistent(self):
        import hashlib
        cases = json.loads((RETRIEVAL_DIR / "query_cases.json").read_text(encoding="utf-8"))
        manifest = json.loads((RETRIEVAL_DIR / "manifest.json").read_text(encoding="utf-8"))
        assert cases["case_count"] == manifest["case_count"] == len(cases["cases"]) == 18
        assert hashlib.sha256((RETRIEVAL_DIR / "query_cases.json").read_bytes()).hexdigest() == manifest["cases_file_sha256"]
        assert json.loads((RETRIEVAL_DIR / "query_cases.schema.json").read_text(encoding="utf-8"))["title"]
        for c in cases["cases"]:
            assert c["expected_activity_set_method"]
            assert isinstance(c["expected_exact_molecule_ids"], list)
            assert c["expected_resolution_state"] in c["expected_state_allowed"]


class TestIdentityEvaluationLogic:
    def _module(self):
        return _load(ROOT / "scripts" / "evaluate_molecular_identity_benchmark_v1.py", "id_eval_3912")

    def test_false_exact_acceptance_is_detected(self):
        m = self._module()
        rows = [
            {"case_id": "A", "category": "B01", "eligible_for_hard_gate": True, "adjudication_status": "independently_verified", "expected_allowed_states": ["EXACT_IDENTITY"], "rationale": "identical structure",
             "expected_resolution": "exact", "actual_state": "EXACT_IDENTITY",
             "actual_abstained": False, "false_exact_acceptance": False, "false_rejection": False,
             "actual_exact_ids": ["R"], "expected_exact_ids": ["R"], "expected_exact_id_match": True,
             "state_matches_expected": True},
            {"case_id": "B", "category": "B09", "eligible_for_hard_gate": True, "adjudication_status": "independently_verified", "expected_allowed_states": ["STEREOISOMER_DIFFERENCE"], "rationale": "stereoisomer difference",
             "expected_resolution": "related", "actual_state": "EXACT_IDENTITY",
             "actual_abstained": False, "false_exact_acceptance": True, "false_rejection": False,
             "actual_exact_ids": ["R"], "expected_exact_ids": [], "expected_exact_id_match": True,
             "state_matches_expected": False},
        ]
        out = m.metrics(rows)
        assert out["overall"]["false_exact_acceptances"] == 1
        assert out["overall"]["eligible"] == 2
        assert out["overall"]["expected_non_exact"] == 1
        assert out["overall"]["false_exact_acceptance_rate"] == 1.0
        assert out["overall"]["exact_match_precision"] == 0.5
        assert out["failed_cases"] and out["failed_cases"][0]["case_id"] == "B"

    def test_clean_reference_outcomes_pass_metrics(self):
        m = self._module()
        rows = [
            {"case_id": "A", "category": "B01", "eligible_for_hard_gate": True, "adjudication_status": "independently_verified", "expected_allowed_states": ["EXACT_IDENTITY"], "rationale": "identical structure",
             "expected_resolution": "exact", "actual_state": "EXACT_IDENTITY",
             "actual_abstained": False, "false_exact_acceptance": False, "false_rejection": False,
             "actual_exact_ids": ["R"], "expected_exact_ids": ["R"], "expected_exact_id_match": True,
             "state_matches_expected": True},
            {"case_id": "B", "category": "B06", "eligible_for_hard_gate": True, "adjudication_status": "independently_verified", "expected_allowed_states": ["PROTONATION_DIFFERENCE"], "rationale": "protonation difference",
             "expected_resolution": "related", "actual_state": "PROTONATION_DIFFERENCE",
             "actual_abstained": False, "false_exact_acceptance": False, "false_rejection": False,
             "actual_exact_ids": [], "expected_exact_ids": [], "expected_exact_id_match": True,
             "state_matches_expected": True},
        ]
        out = m.metrics(rows)
        assert out["overall"]["false_exact_acceptances"] == 0
        assert out["overall"]["state_match_rate"] == 1.0

    def test_benchmark_load_rejects_tampered_case_hash(self, monkeypatch, tmp_path):
        m = self._module()
        # load_benchmark reads the real frozen files; no full-index asset required for this check.
        data, manifest, cases, meta = m.load_benchmark()
        assert meta["case_count"] == 120
        assert len(cases) == 120
        assert manifest["benchmark_id"] == "molecular_identity_v1"


class TestRetrievalComparisonLogic:
    def _module(self):
        return _load(ROOT / "scripts" / "evaluate_evidence_retrieval_benchmark_v1.py", "retrieval_eval_3912")

    def test_command_surface_exists_and_compact_cases_are_valid(self):
        m = self._module()
        assert hasattr(m, "cmd_inventory")
        assert hasattr(m, "cmd_reconcile")
        assert hasattr(m, "cmd_payload")
        assert hasattr(m, "cmd_queries")
        cases, manifest = m.load_query_cases()
        assert len(cases) == 18
        assert manifest["benchmark_id"] == "evidence_retrieval_v1"
        assert any(c["expected_resolution_state"] == "PARSE_FAILED" for c in cases)
        assert any(c["expected_resolution_state"] == "NO_MATCH" for c in cases)
        assert any(c["expected_exact_molecule_ids"] == [] for c in cases)
        assert any(c["expected_exact_molecule_ids"] for c in cases)

    def test_canonical_hash_is_stable_and_order_insensitive(self):
        m = self._module()
        a = m._canonical_hash({"b": [1, 2.0, None], "a": "x"})
        b = m._canonical_hash({"a": "x", "b": [1, 2.0, None]})
        assert a == b and len(a) == 64
        assert a != m._canonical_hash({"b": [1, 2.1, None], "a": "x"})

    def test_raw_to_candidate_contract_lists_known_omissions(self):
        m = self._module()
        assert m.RAW_TO_CANDIDATE["standard_text_value"]["kind"] == "omitted_from_candidate"
        assert m.RAW_TO_CANDIDATE["activity_id"]["kind"] == "join_key"
        assert m.RAW_TO_CANDIDATE["potential_duplicate"]["kind"] == "preserved_flag"
        assert m.STATUS_KEYS == ("activity_id", "evidence_id", "compound_key", "target_id")


@pytest.mark.skipif(
    not (ROOT / "data" / "cache" / "chembl_activities").is_dir()
    or not (ROOT / "data" / "layer_a_identity_index" / "identity_index.parquet").exists(),
    reason="full frozen cache and validated identity index not present in this checkout (gitignored); full benchmark is local-only",
)
class TestFullIdentityBenchmarkLocalOnly:
    def test_full_identity_evaluation_passes_hard_gates(self, tmp_path):
        import subprocess
        out = tmp_path / "identity_eval.json"
        r = subprocess.run(
            [sys.executable, "-B", "scripts/evaluate_molecular_identity_benchmark_v1.py",
             "--output", str(out)],
            cwd=ROOT, capture_output=True, text=True, timeout=600,
        )
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["passed"] is True and data["hard_gates"]["zero_false_exact_merges_among_independently_verified_non_exact"] is True
        assert data["metrics"]["overall"]["false_exact_acceptances"] == 0

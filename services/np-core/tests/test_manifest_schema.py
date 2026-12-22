"""The manifest schema must be enforced, not decorative.

These tests validate every real manifest against `schemas/reproducibility-manifest.schema.json`, and prove the
validator catches the defect classes this phase actually hit:

  * a manifest hashing a HISTORICAL query instead of the live one (found in review: write_repro_manifests
    hardcoded eligible_v2/exclusions_v3 while KCNH2 runs eligible_v3/exclusions_v4, and one hardcoded file
    does not even execute on PostgreSQL 18);
  * a null dataset hash presented as if it were a field that failed rather than a non-applicable one;
  * an artifact recorded as committed;
  * a missing environment component.

The validator reads the schema file, so editing the schema changes what is enforced.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manifest_schema import load_schema, validate_manifest  # noqa: E402

MANIFESTS = ROOT / "data" / "experiments" / "phase-03.8" / "manifests"
INDEX = ROOT / "docs" / "validation" / "reproducibility-index.json"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"


def _manifests() -> list[dict]:
    if not MANIFESTS.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(MANIFESTS.glob("*.repro.json"))]


class TestSchemaFileItself:

    def test_schema_is_valid_json_and_declares_the_version(self):
        s = load_schema()
        assert s["$schema"].startswith("https://json-schema.org/")
        assert s["properties"]["manifest_version"]["const"] == "npn-repro-1.0.0"
        assert s["required"], "the schema declares no required fields"

    def test_schema_requires_the_fields_the_brief_lists(self):
        """Every field the task names must appear in required or in a conditional branch."""
        s = load_schema()
        text = json.dumps(s)
        for field in ("manifest_version", "git", "commit", "snapshot_id", "dataset_sha256",
                      "sql", "feature_set_version", "artifact", "seed", "environment"):
            assert field in text, f"schema never mentions {field!r}"


class TestRealManifestsValidate:

    def test_every_manifest_passes_the_schema(self):
        ms = _manifests()
        if not ms:
            pytest.skip("manifests not generated in this checkout")
        for m in ms:
            errs = validate_manifest(m)
            assert not errs, f"{m.get('cohort') or m.get('model_id')}: {errs}"

    def test_regression_manifest_states_why_dataset_hash_is_absent(self):
        """A null hash must be explained, not silently null."""
        ms = [m for m in _manifests() if m.get("kind") == "regression_model"]
        if not ms:
            pytest.skip("no regression manifest")
        ds = ms[0]["dataset"]
        if ds["dataset_sha256"] is None:
            assert ds["persisted_dataset"] is False
            assert ds.get("dataset_note"), "null dataset hash without an explanation"


class TestSqlIdentityIsTheLiveQuery:
    """The defect found in review: manifests hashed historical SQL."""

    def test_every_manifest_sql_path_exists(self):
        ms = _manifests()
        if not ms:
            pytest.skip("no manifests")
        for m in ms:
            for name, entry in m["sql"].items():
                if isinstance(entry, dict):
                    assert entry["exists"] is True, (
                        f"{m.get('cohort') or m.get('model_id')}: sql.{name} points at "
                        f"{entry['path']} which does not exist")

    def test_manifest_sql_matches_the_registry_live_query(self):
        """The hashed file must be the one the registry declares, not a hardcoded version."""
        import yaml

        ms = _manifests()
        if not ms:
            pytest.skip("no manifests")
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        live = {}
        for c in reg["candidates"]:
            live[c["candidate_id"]] = (c.get("canonical_query"), c.get("exclusion_query"))

        for m in ms:
            cid = m.get("cohort")
            if not cid or cid not in live:
                continue
            canonical, exclusion = live[cid]
            recorded = m["sql"]
            assert recorded["eligible"]["path"] == f"{canonical}.sql", (
                f"{cid}: manifest hashes {recorded['eligible']['path']} but the registry runs "
                f"{canonical}.sql")
            assert recorded["exclusions"]["path"] == f"{exclusion}.sql", (
                f"{cid}: manifest hashes {recorded['exclusions']['path']} but the registry runs "
                f"{exclusion}.sql")

    def test_no_manifest_hashes_a_query_that_is_not_live(self):
        """A historical query must never be presented as the executed definition.

        'Live' is resolved per experiment kind. The candidate registry lists the three CLASSIFICATION
        cohorts; the DRD2 regression is a fourth consumer and legitimately uses the drd2_ki query, which the
        registry does not list. Treating the registry as the only source of liveness was too narrow and
        failed on a correct manifest.
        """
        import yaml

        ms = _manifests()
        if not ms:
            pytest.skip("no manifests")
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        live_stems = set()
        for c in reg["candidates"]:
            for k in ("canonical_query", "exclusion_query"):
                if c.get(k):
                    live_stems.add(c[k])
        # The regression's query is declared by its training script, not the candidate registry.
        train_src = (ROOT / "scripts" / "train_drd2_affinity_regressor.py").read_text(encoding="utf-8")
        import re as _re
        for m in _re.findall(r"benchmarks/[a-z0-9_]+/[a-z0-9_]+\.sql", train_src):
            live_stems.add(m.removesuffix(".sql"))
        # drd2_ki's eligible query is consumed by the regression; include the cohort's live pair explicitly.
        live_stems.add("benchmarks/drd2_ki/eligible_v2")

        for m in ms:
            for name, entry in m["sql"].items():
                if isinstance(entry, dict):
                    stem = entry["path"].removesuffix(".sql")
                    assert stem in live_stems, (
                        f"{m.get('cohort') or m.get('model_id')}: sql.{name} = {stem} is not a live "
                        f"query for any consumer")


class TestValidatorCatchesDefects:
    """The validator must reject the classes of error this phase actually produced."""

    def _base(self) -> dict:
        ms = _manifests()
        if not ms:
            pytest.skip("no manifests")
        return copy.deepcopy(next(m for m in ms if m["kind"] == "frozen_benchmark"))

    def test_rejects_missing_required_key(self):
        m = self._base()
        del m["snapshot_id"]
        assert any("snapshot_id" in e for e in validate_manifest(m))

    def test_rejects_short_commit(self):
        m = self._base()
        m["git"]["commit"] = "9cd5761"
        assert any("40-char SHA" in e for e in validate_manifest(m))

    def test_rejects_malformed_hash(self):
        m = self._base()
        m["dataset"]["dataset_sha256"] = "abc123"
        assert any("64 lowercase hex" in e for e in validate_manifest(m))

    def test_rejects_committed_artifact(self):
        m = self._base()
        m["kind"] = "regression_model"
        m.update({"model_id": "x", "target_id": "t", "endpoint": "ki",
                  "serving_split": "scaffold_disjoint",
                  "artifact": {"path": "a", "sha256": "0" * 64, "committed_to_git": True,
                               "regenerate_with": "x.py"}})
        m["dataset"].update({"split_kind": "scaffold_disjoint", "seed": 1, "rows": {"train": 1}})
        errs = validate_manifest(m)
        assert any("committed_to_git" in e for e in errs)

    def test_rejects_unknown_environment_field(self):
        m = self._base()
        m["environment"]["invented_field"] = "x"
        assert any("undeclared keys" in e for e in validate_manifest(m))

    def test_rejects_benchmark_without_dataset_hash(self):
        m = self._base()
        m["dataset"]["dataset_sha256"] = None
        m["dataset"]["persisted_dataset"] = False
        errs = validate_manifest(m)
        assert any("dataset_sha256" in e for e in errs)

    def test_rejects_sql_entry_without_exists_flag(self):
        m = self._base()
        first = next(iter(m["sql"]))
        del m["sql"][first]["exists"]
        assert any("exists" in e for e in validate_manifest(m))

    def test_rejects_unknown_top_level_key(self):
        m = self._base()
        m["extra_claim"] = True
        assert any("undeclared keys" in e for e in validate_manifest(m))


class TestIndexConsistency:

    def test_index_lists_every_manifest_that_exists(self):
        idx = json.loads(INDEX.read_text(encoding="utf-8"))
        on_disk = {p.name for p in MANIFESTS.glob("*.repro.json")} if MANIFESTS.exists() else set()
        if not on_disk:
            pytest.skip("no manifests generated")
        assert set(idx["manifests"]) == on_disk, (
            "the committed index disagrees with the manifests present")

    def test_index_states_that_bodies_are_not_committed(self):
        idx = json.loads(INDEX.read_text(encoding="utf-8"))
        assert "note" in idx
        assert "git-ignored" in idx["note"] or "ignored" in idx["note"], (
            "the index must say the manifest bodies live outside Git")

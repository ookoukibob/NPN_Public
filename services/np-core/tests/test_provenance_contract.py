"""Phase 3.8.8 — provenance contract: what can and cannot be verified, and what must not regress.

The cache turned out to be the source, not a performance layer. Its content identity IS anchored: the same 634
files exist in the frozen snapshot whose `pages_only_sha256` is tracked at full 64 hex. So the honest claim is
narrower than "provenance partial" in one respect and wider in another:

  * the source CONTENT identity is knowable and tracked;
  * the source DISTRIBUTION is not — a clean clone cannot rebuild without the cache;
  * regeneration is impossible because ChEMBL is a living database with no release parameter in the request.

These tests pin the properties that must not regress.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "cache" / "chembl_activities"
SNAP = ROOT / "data" / "experiments" / "phase-03.3.10" / "chembl_snapshot"
BUILDER = ROOT / "scripts" / "build_candidate_dataset.py"


def _cache_files():
    if not CACHE.exists():
        pytest.skip("activity cache not present in this checkout")
    return sorted(CACHE.glob("*.json"))


class TestCacheContentIdentityIsTracked:
    """The cache's content identity must be anchorable from a tracked artifact."""

    def test_the_frozen_snapshot_records_a_full_sha256(self):
        if not SNAP.exists():
            pytest.skip("frozen snapshot absent")
        manifest = SNAP / "snapshot_manifest.json"
        if not manifest.exists():
            pytest.skip("snapshot manifest absent")
        d = json.loads(manifest.read_text(encoding="utf-8"))
        digest = d.get("pages_only_sha256")
        assert isinstance(digest, str) and len(digest) == 64, (
            "the snapshot must record a full 64-hex digest; a truncated digest cannot anchor anything")
        assert all(c in "0123456789abcdef" for c in digest), "digest is not lowercase hex"

    def test_the_cache_and_the_snapshot_describe_the_same_files(self):
        """If they diverged, the tracked attestation would no longer describe the build's input."""
        files = _cache_files()
        pages = SNAP / "pages"
        if not pages.exists():
            pytest.skip("snapshot pages absent")
        assert {f.name for f in files} == {f.name for f in pages.glob("*.json")}, (
            "the cache and the frozen snapshot no longer list the same files")

    def test_a_sample_file_is_byte_identical_between_cache_and_snapshot(self):
        files = _cache_files()
        pages = SNAP / "pages"
        if not pages.exists():
            pytest.skip("snapshot pages absent")
        name = files[0].name
        a = hashlib.sha256((CACHE / name).read_bytes()).hexdigest()
        b = hashlib.sha256((pages / name).read_bytes()).hexdigest()
        assert a == b, f"{name} differs between the cache and the snapshot"


class TestRegenerationIsImpossible:
    """The `.gitignore` claim that the cache is 're-fetchable from the source APIs' is true of
    availability and false of identity."""

    def test_the_fetch_does_not_pin_a_release(self):
        """A release-pinned fetch would make regeneration identity-preserving.

        The check looks for a release QUERY PARAMETER, not the substring 'release' — the module also
        contains the word 'transporter_releaser', which is a mechanism name and has nothing to do with
        version pinning. Matching the bare substring made this test fail for the wrong reason.
        """
        import re

        src = (ROOT / "services" / "np-core" / "np_core" / "data" / "chembl.py").read_text(
            encoding="utf-8")
        pinned = re.findall(r"[\"']?(?:chembl_)?release[\"']?\s*[:=]", src, re.IGNORECASE)
        assert not pinned, (
            f"the fetch path pins a release ({pinned[:3]}); if so, regeneration may be possible and "
            f"this test's premise is wrong")

    def test_the_payloads_carry_no_release_field(self):
        files = _cache_files()
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        blob = json.dumps(payload).lower()
        assert "chembl_3" not in blob and '"release"' not in blob, (
            "a release field was found; the identity argument needs revisiting")


class TestTheBuilderCannotSilentlyConsumeAnUncheckedCache:
    """A read path with no verification silently accepts a changed cache."""

    def test_the_builder_computes_and_records_a_cache_digest(self):
        src = BUILDER.read_text(encoding="utf-8")
        assert "_sha256_dir" in src, "the builder no longer digests the cache"
        assert "content_sha256" in src

    def test_the_builder_verifies_the_cache_before_use(self):
        """Phase 3.8.9 fixed this. The builder must call the fail-closed verifier on read."""
        src = BUILDER.read_text(encoding="utf-8")
        assert "verify_cache" in src, "the builder does not verify the cache"
        assert "CACHE VERIFICATION FAILED" in src or "Refusing to build" in src
        assert "cache verified" in src.lower()


class TestVersionStringsMoveWhenSemanticsMove:
    """A version that does not change when the output changes cannot distinguish outputs."""

    def test_the_semantic_version_is_separate_from_the_structural_schema(self):
        """Phase 3.8.9 fixed this: the semantic axis moved even though the schema did not."""
        from np_core.bench import candidate_reconstruction as cr
        from np_core.bench import versioning as ver

        assert cr.SEMANTIC_CONTRACT_VERSION == ver.SEMANTIC_CONTRACT_VERSION
        assert cr.SEMANTIC_CONTRACT_VERSION != "cns-candidate-1.0.0"
        assert cr.TRANSFORMATION_VERSION != ver.SCHEMA_VERSION


class TestTheCandidateArtifactIsNotClaimedToExist:
    """Phase 3.8.7 recorded a digest for an artifact that was never materialised in the repo."""

    def test_the_documented_staging_root_is_stated_as_non_durable(self):
        doc = (ROOT / "docs" / "validation" / "incidents"
               / "phase-03.8.8-cache-provenance.md")
        if not doc.exists():
            pytest.skip("documentation absent")
        text = doc.read_text(encoding="utf-8")
        assert "does not exist in the repository" in text or "never materialised" in text, (
            "the documentation must state that the certified artifact is not in the repo")

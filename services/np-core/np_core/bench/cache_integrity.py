"""Cache integrity — fail-closed verification of the 634-file ChEMBL activity cache.

WHY THIS EXISTS

The cache under `data/cache/chembl_activities/` is the direct source input for the candidate dataset. It is
git-ignored and must be supplied out of band. Phase 3.8.8 measured that the builder computed a digest but
**never verified it on read**: any well-formed JSON edit to one cache file would silently change the candidate
and nothing would detect it.

This module verifies on read, and fails closed. It does not trust a digest stored alongside the cache: the
aggregate is recomputed from the files and compared against an expected value. A directory with the right name
but wrong contents is rejected exactly like a missing one.

WHAT IT DOES NOT CLAIM

It does not claim the cache can be regenerated from the provider. ChEMBL is a living database and the fetch
pins no release, so identical regeneration is impossible. Content identity is verified; regeneration is not.

DIGEST SCHEMES — both are NAMED so they cannot be confused

  * `cache_content_sha256` — builder scheme: sha256 over, for each JSON file in sorted name order,
    `name`, NUL, raw bytes.
  * `pages_only_sha256`   — snapshot scheme: the value recorded by the frozen snapshot attestation
    (`data/experiments/.../chembl_snapshot/snapshot_manifest.json`). Computed over the same listing, as
    defined by `scripts/audit/attest_snapshot.py`.

The digest depends on the scheme. Comparing a builder digest against a snapshot digest would always fail,
so both are named and only the matching scheme is used for a given claim.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

__all__ = [
    "CACHE_MANIFEST_VERSION",
    "CacheVerificationError",
    "CacheReport",
    "compute_cache_digest",
    "compute_per_file",
    "verify_cache",
    "load_expected_manifest",
    "build_cache_manifest",
]

#: Bumped when the manifest shape or the digest recipe changes.
CACHE_MANIFEST_VERSION: Final[str] = "chembl-activity-cache-1.0.0"


class CacheVerificationError(RuntimeError):
    """The cache does not match the expected content identity. Fail closed."""


@dataclass(frozen=True)
class CacheReport:
    """The outcome of a verification. `ok` is False iff there is at least one problem."""

    ok: bool
    files: int
    aggregate_sha256: str
    problems: tuple[str, ...]

    def require(self) -> None:
        if not self.ok:
            raise CacheVerificationError("; ".join(self.problems))


def compute_per_file(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Map file name -> {bytes, sha256} for every `*.json` in the directory, sorted by name."""
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(cache_dir.glob("*.json")):
        data = f.read_bytes()
        out[f.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return out


def compute_cache_digest(cache_dir: Path) -> tuple[str, int]:
    """Builder-scheme aggregate digest: sha256 over `name`, NUL, bytes for each file in sorted name order.

    This is the recipe `scripts/build_candidate_dataset.py` has always used; it is preserved exactly so a
    previously recorded digest stays comparable.
    """
    h = hashlib.sha256()
    files = sorted(cache_dir.glob("*.json"))
    for f in files:
        h.update(f.name.encode())
        h.update(b"\0")
        h.update(f.read_bytes())
    return h.hexdigest(), len(files)


def load_expected_manifest(path: Path) -> dict[str, Any]:
    """Read a cache manifest and validate its shape. Raises on a malformed manifest."""
    if not path.exists():
        raise CacheVerificationError(f"cache manifest missing: {path}")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CacheVerificationError(f"cache manifest is not valid JSON: {exc}") from exc
    if not isinstance(m, dict):
        raise CacheVerificationError("cache manifest is not a JSON object")
    if not isinstance(m.get("files"), dict) or not m["files"]:
        raise CacheVerificationError("cache manifest has no file inventory")
    if not isinstance(m.get("cache_content_sha256"), str) or len(m["cache_content_sha256"]) != 64:
        raise CacheVerificationError(
            "cache manifest must record a full 64-hex `cache_content_sha256`")
    return m


def verify_cache(cache_dir: Path, expected: dict[str, Any]) -> CacheReport:
    """Verify the cache directory against a manifest. Fail closed.

    Checks, in order: directory exists; file count; no missing / no unexpected file; per-file size and
    sha256; aggregate digest recomputed from bytes (never trusted from the manifest alone).

    `expected` is the manifest dict itself (already loaded and shape-checked by `load_expected_manifest`).
    """
    problems: list[str] = []

    if not cache_dir.is_dir():
        return CacheReport(False, 0, "", (f"cache directory missing: {cache_dir}",))

    expected_files: dict[str, dict[str, Any]] = expected["files"]
    actual = compute_per_file(cache_dir)

    missing = sorted(set(expected_files) - set(actual))
    unexpected = sorted(set(actual) - set(expected_files))
    if missing:
        problems.append(f"{len(missing)} expected file(s) missing, e.g. {missing[:3]}")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected file(s), e.g. {unexpected[:3]}")

    # Per-file size and digest only for files present on both sides.
    for name in sorted(set(expected_files) & set(actual)):
        exp = expected_files[name]
        got = actual[name]
        if exp.get("bytes") is not None and exp["bytes"] != got["bytes"]:
            problems.append(f"{name}: size {got['bytes']} != expected {exp['bytes']}")
        if exp.get("sha256") and exp["sha256"] != got["sha256"]:
            problems.append(f"{name}: sha256 mismatch")

    # The aggregate is recomputed from the BYTES, then compared. A manifest that merely states a digest does
    # not exempt the files from being hashed.
    aggregate, n = compute_cache_digest(cache_dir)
    if aggregate != expected["cache_content_sha256"]:
        problems.append(
            f"aggregate digest mismatch: expected {expected['cache_content_sha256'][:16]}…, "
            f"got {aggregate[:16]}…")

    if expected.get("n_files") is not None and expected["n_files"] != n:
        problems.append(f"file count {n} != expected {expected['n_files']}")

    return CacheReport(ok=not problems, files=n, aggregate_sha256=aggregate, problems=tuple(problems))


def build_cache_manifest(
    cache_dir: Path,
    *,
    snapshot_id: str,
    source: str = "ChEMBL (EMBL-EBI)",
    source_endpoint: str = "https://www.ebi.ac.uk/chembl/api/data/activity.json",
    release: str | None = None,
) -> dict[str, Any]:
    """Build a manifest from the actual files. Records a fact when known and a limitation when not."""
    per_file = compute_per_file(cache_dir)
    aggregate, n = compute_cache_digest(cache_dir)
    return {
        "manifest_version": CACHE_MANIFEST_VERSION,
        "cache_id": snapshot_id,
        "source": source,
        "source_endpoint": source_endpoint,
        # The provider release cannot be identified: the fetch pins none and the payloads carry none.
        "source_release": release,
        "source_release_note": (
            "UNKNOWN: the fetch carried no release parameter and the payloads carry no release field, so the "
            "provider release that produced this cache cannot be named. Content identity is still verifiable "
            "against this manifest; regeneration of the same population is not."),
        "n_files": n,
        "cache_content_sha256": aggregate,
        "aggregate_method": (
            "sha256(for f in sorted(*.json): name || 0x00 || bytes) — the builder scheme, preserved exactly"),
        "files": per_file,
        "facts_vs_inferences": {
            "facts": ["n_files", "cache_content_sha256", "files[*].bytes", "files[*].sha256"],
            "inferences": ["source_release (unknown; see source_release_note)"],
        },
    }

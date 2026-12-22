"""Frozen artifact verification for the Layer A proof.

Every verification here is fail-closed and read-only. No artifact is regenerated, normalised,
or replaced. No network or database connection is opened.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import FROZEN_SOURCE_VERSION


class FrozenArtifactError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CandidateVerification:
    path: str
    exists: bool
    bytes: int | None
    sha256: str | None
    expected_sha256: str
    sha256_ok: bool
    rows: int | None
    columns: int | None
    expected_rows: int | None
    expected_columns: int | None
    shape_ok: bool
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exists and self.sha256_ok and self.shape_ok and self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "expected_sha256": self.expected_sha256,
            "sha256_ok": self.sha256_ok,
            "rows": self.rows,
            "columns": self.columns,
            "expected_rows": self.expected_rows,
            "expected_columns": self.expected_columns,
            "shape_ok": self.shape_ok,
            "error": self.error,
            "ok": self.ok,
        }


def verify_candidate(artifact_path: Path, manifest_path: Path) -> CandidateVerification:
    """Verify candidate parquet SHA256 and shape against its manifest. Read-only."""
    expected_sha = None
    expected_rows = None
    expected_cols = None
    err = None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = manifest.get("content_sha256")
        expected_rows = int((manifest.get("population") or {}).get("rows_total"))
        expected_cols = int(manifest.get("column_count"))
    except Exception as exc:  # noqa: BLE001
        return CandidateVerification(
            str(artifact_path), artifact_path.exists(), None, None, "UNKNOWN", False,
            None, None, None, None, False, f"manifest unreadable: {type(exc).__name__}",
        )
    if not artifact_path.exists():
        return CandidateVerification(
            str(artifact_path), False, None, None, str(expected_sha), False,
            None, None, expected_rows, expected_cols, False, "candidate artifact missing",
        )
    size = artifact_path.stat().st_size
    digest = sha256_file(artifact_path)
    rows = cols = None
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(artifact_path)
        rows = pf.metadata.num_rows
        cols = pf.metadata.num_columns
    except Exception as exc:  # noqa: BLE001
        err = f"parquet metadata unreadable: {type(exc).__name__}"
    return CandidateVerification(
        path=str(artifact_path),
        exists=True,
        bytes=size,
        sha256=digest,
        expected_sha256=str(expected_sha),
        sha256_ok=(digest == expected_sha),
        rows=rows,
        columns=cols,
        expected_rows=expected_rows,
        expected_columns=expected_cols,
        shape_ok=(rows == expected_rows and cols == expected_cols and err is None),
        error=err,
    )


@dataclass(frozen=True)
class CacheVerification:
    path: str
    manifest_path: str
    manifest_sha256: str | None
    ok: bool
    files: int
    aggregate_sha256: str
    expected_aggregate_sha256: str | None
    source_snapshot_id: str | None
    problems: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "ok": self.ok,
            "files": self.files,
            "aggregate_sha256": self.aggregate_sha256,
            "expected_aggregate_sha256": self.expected_aggregate_sha256,
            "source_snapshot_id": self.source_snapshot_id,
            "problems": list(self.problems),
        }


def verify_cache(cache_dir: Path, manifest_path: Path, *, expected_snapshot_id: str | None = None) -> CacheVerification:
    """Verify the frozen cache bytes against the tracked cache manifest. Read-only.

    Uses the baseline ``cache_integrity`` implementation (hash every file, recompute aggregate);
    does not trust the manifest's stated aggregate without recomputation.
    """
    if not manifest_path.exists():
        return CacheVerification(str(cache_dir), str(manifest_path), None, False, 0, "", None, expected_snapshot_id, ("manifest missing",))
    from np_core.bench import cache_integrity as ci

    manifest_sha = sha256_file(manifest_path)
    try:
        expected = ci.load_expected_manifest(manifest_path)
        report = ci.verify_cache(cache_dir, expected)
    except Exception as exc:  # noqa: BLE001
        return CacheVerification(
            str(cache_dir), str(manifest_path), manifest_sha, False, 0, "", None,
            expected_snapshot_id, (f"verification error: {type(exc).__name__}",),
        )
    return CacheVerification(
        path=str(cache_dir),
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        ok=bool(report.ok),
        files=int(report.files),
        aggregate_sha256=str(report.aggregate_sha256),
        expected_aggregate_sha256=str(expected.get("cache_content_sha256")),
        source_snapshot_id=expected_snapshot_id,
        problems=tuple(report.problems),
    )

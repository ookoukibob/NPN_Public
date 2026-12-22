"""Canonical artifact location for acceptance tests. Fails loudly, never skips.

Two test modules hardcoded `phase-03.3.12/atomic_labels` behind `skipif(not OUT.exists())`. That
produced a green suite over PRE-FIX artifacts: when the same assertions were pointed at the
authoritative `phase-03.3.13/final_labels`, one failed immediately because the endpoint whitelist had
never been updated for `ki_apparent`/`kd_apparent`.

So the acceptance tests must:
  * read the authoritative directory, pointed to by an env var when needed;
  * FAIL when it is absent, rather than skip;
  * fail when any mandatory artifact is missing;
  * never fall back to a previous phase's outputs.

`ACCEPTANCE_ARTIFACT_DIR` selects the directory. Without it, the authoritative location is used.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The authoritative curated-artifact directory for the current acceptance cycle.
AUTHORITATIVE = REPO_ROOT / "data" / "experiments" / "phase-03.3.13" / "final_labels"

#: Artifacts that must exist for an acceptance run to be meaningful.
MANDATORY_ARTIFACTS = (
    "source_dispositions.parquet",
    "quantitative_observations.parquet",
    "qualitative_assertions.parquet",
    "comment_annotations.parquet",
    "interval_evidence.parquet",
    "approximate_evidence.parquet",
    "labels_quantitative.parquet",
    "label_evidence_links.parquet",
    "measurement_accounting.json",
)


class AcceptanceArtifactsMissing(RuntimeError):
    """Raised when the authoritative artifacts are absent or incomplete.

    Deliberately an error, not a skip: a required acceptance test that silently skips because the
    data is missing reports success for work it never did.
    """


def artifact_dir() -> Path:
    override = os.environ.get("ACCEPTANCE_ARTIFACT_DIR")
    return Path(override) if override else AUTHORITATIVE


def require_artifacts() -> Path:
    """Return the artifact directory, or raise with a precise reason."""
    d = artifact_dir()
    if not d.is_dir():
        raise AcceptanceArtifactsMissing(
            f"authoritative artifact directory not found: {d}\n"
            f"Build it with:\n"
            f"  python scripts/build_atomic_labels.py "
            f"--snapshot data/experiments/phase-03.3.10/chembl_snapshot --out "
            f"data/experiments/phase-03.3.13/final_labels\n"
            f"or set ACCEPTANCE_ARTIFACT_DIR to a verified alternative."
        )
    missing = [n for n in MANDATORY_ARTIFACTS if not (d / n).exists()]
    if missing:
        raise AcceptanceArtifactsMissing(
            f"artifact directory {d} is missing mandatory files: {missing}"
        )
    return d

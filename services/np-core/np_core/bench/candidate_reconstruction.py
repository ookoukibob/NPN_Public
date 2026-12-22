"""Candidate dataset reconstruction — preserve semantics, fabricate nothing.

WHY THIS EXISTS

Phase 3.8.4 measured that the shipped `cns_chembl_v1` frame lacks 27 of the 42 fields the current emitter
produces, because it was built two days before the emitter gained them. Phase 3.8.5's fail-closed training
gate then refused it — correctly, since a frame without `activity_comment` cannot be qualified.

This module builds a CANDIDATE from the frozen source, with a new identity, preserving:

  * every field the emitter produces;
  * rows whose measurement was quarantined, which the current converter silently DROPS together with their
    annotation. Activity `16414593` carries `activity_comment='Not Determined'` and `standard_value=None`;
    the source has it, the pipeline loses it.

WHAT IT DOES NOT DO

It does not assign labels. It does not decide what an inactivity annotation means. It records a
**disposition** per row and leaves the semantic question open — which is the whole point, because
`docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md` §7 lists ten questions a pharmacologist has not
answered.

It writes to a staging path with a new dataset id. It never touches an existing artifact.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

__all__ = [
    "CANDIDATE_SCHEMA_VERSION",
    "DISPOSITIONS",
    "build_candidate_frame",
    "write_candidate",
    "verify_candidate",
]

#: The MEANING of the values. 1.1.0 is the Phase 3.8.7 fix: absent relation -> `unspecified` (never `=`),
#: field-aware placeholder handling, one qualifier vocabulary for accepted and quarantined rows.
#: Imported from the versioning module so there is one source of truth for all five axes.
from ..evidence.semantics import (  # noqa: E402
    action_type_text,
    assay_modality_for,
    functional_effect_for,
)
from .versioning import (  # noqa: E402
    SCHEMA_VERSION as _SCHEMA_VERSION,
    SEMANTIC_CONTRACT_VERSION as _SEMANTIC_CONTRACT_VERSION,
    TRANSFORMATION_VERSION as _TRANSFORMATION_VERSION,
)

CANDIDATE_SCHEMA_VERSION: Final[str] = _SCHEMA_VERSION
SEMANTIC_CONTRACT_VERSION: Final[str] = _SEMANTIC_CONTRACT_VERSION
TRANSFORMATION_VERSION: Final[str] = _TRANSFORMATION_VERSION

#: Row dispositions. These are candidate-data states, NOT model qualification states, and none of them is a
#: label. `CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW` explicitly does not mean "trainable".
DISPOSITIONS: Final[tuple[str, ...]] = (
    "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW",
    "QUARANTINED_UNRESOLVED_SEMANTICS",
    "EXCLUDED_BY_APPROVED_RULE",
    "MISSING_REQUIRED_SOURCE_INFORMATION",
    "NOT_EVALUATED",
)

#: The annotation values that a prior phase treats as asserting direction. This is a TRANSCRIPTION of the
#: existing classifier's vocabulary, not a new interpretation: the module records whether a row's annotation
#: falls in this set, and says nothing about what that means for training.
_INACTIVE_COMMENTS: Final[frozenset[str]] = frozenset({"inactive", "not active"})
_ACTIVE_COMMENTS: Final[frozenset[str]] = frozenset({"active", "agonist", "potent"})

_REPO = Path(__file__).resolve().parents[4]



#: Literal strings that are serialisation artifacts, not source text. Applied ONLY to text fields, and only
#: when the field is known to carry free text whose artifacts are these literals. A field-aware policy, not a
#: global replace: `'nan'` could in principle be a gene symbol or a compound name, so the caller must name the
#: fields it applies to.
_SERIALISATION_ARTIFACTS: Final[frozenset[str]] = frozenset({"nan", "none", "null", "n/a", "na", "nil"})

#: Text fields where a placeholder literal is unambiguously a serialisation artifact and never real content.
#: Verified by scanning: `'nan'` appears in these two columns only, on 323,667 and 460,841 rows, and nowhere in
#: the 153 other text columns of the schema.
_ARTIFACT_PRONE_FIELDS: Final[frozenset[str]] = frozenset(
    {"activity_comment", "data_validity_comment"}
)


def normalise_text(value: Any, *, field: str) -> str | None:
    """A text value, or None. Field-aware, deterministic, idempotent.

    Distinguishes:
      * an actual null (None / NaN / pd.NA)          -> None
      * an empty or whitespace-only string           -> None (it carries no content)
      * a serialisation artifact in a prone field     -> None
      * a placeholder literal in any OTHER field      -> kept, because it may be real text
      * ordinary text                                 -> stripped and kept

    Applying it twice yields the same result. It never discards a value it did not classify as empty.
    """
    if value is None:
        return None
    try:
        if isinstance(value, float) and value != value:  # NaN without importing pandas
            return None
    except (TypeError, ValueError):
        pass
    if value is pd.NA or value is pd.NaT:
        return None
    s = str(value).strip()
    if not s:
        return None
    if field in _ARTIFACT_PRONE_FIELDS and s.lower() in _SERIALISATION_ARTIFACTS:
        return None
    return s


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _executing_identity() -> dict[str, Any]:
    """Identify the code that is actually running.

    A caller-supplied commit string is not evidence — Phase 3.8.5's red team showed a call site could pass
    any value. This reads the real HEAD and records whether the tree was dirty, so a manifest can state that
    its own provenance is *unverified* when the code was not committed.
    """
    def git(*args: str) -> str:
        try:
            r = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", check=False, timeout=15)
            return (r.stdout or "").strip()
        except Exception:  # noqa: BLE001
            return ""

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    status_lines = [line for line in status.splitlines() if line.strip()]
    dirty_paths: list[str] = []
    eol_only_paths: list[str] = []
    for line in status_lines:
        # `git()` strips the whole status output, so a leading space in " M path" is gone:
        # the first character is the status letter, the next is the separator space.
        path = line[2:].strip() if len(line) > 2 else ""
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"')
        if line.startswith("??") or line.startswith("!!"):
            dirty_paths.append(line.strip())
            continue
        # A tracked path whose working bytes equal the HEAD blob is not a content change;
        # a line-ending-only difference (for example a historical SQL blob that violates
        # .gitattributes eol=lf) is recorded separately and does not make the code dirty.
        work_hash = git("hash-object", "--no-filters", "--", path)
        head_hash = git("rev-parse", f"HEAD:{path}") if head else ""
        eol_clean = bool(work_hash) and work_hash == head_hash
        if eol_clean:
            eol_only_paths.append(line.strip())
        else:
            dirty_paths.append(line.strip())
    dirty = bool(dirty_paths)
    return {
        "commit": head or None,
        "tree_dirty": dirty,
        "verifiable": bool(head) and not dirty,
        "note": (
            "code identity established from the executing checkout"
            + (
                f"; {len(eol_only_paths)} tracked path(s) differ from HEAD only by line endings "
                "(byte-identical to the committed blob) and are recorded separately"
                if eol_only_paths
                else ""
            )
            if head and not dirty
            else "the working tree had uncommitted changes at build time, so this manifest cannot claim "
                 "that a commit reproduces it"
        ),
        "dirty_paths": dirty_paths[:50],
        "eol_only_paths": eol_only_paths[:50],
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def build_candidate_frame(
    records: list[Any],
    *,
    dropped: list[tuple[dict[str, Any], str]] | None = None,
    emitter: Any = None,
    dropped_target_families: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble a candidate frame from evidence records plus the rows the emitter dropped.

    `dropped` carries the payloads `activity_to_evidence` refused, paired with the drop reason. Those rows
    are the ones whose semantic content the current pipeline loses. They are emitted as rows with a
    `measurement_present=False` marker and a disposition of `QUARANTINED_UNRESOLVED_SEMANTICS` — preserved,
    not discarded, and not given a label.
    """
    if emitter is None:
        raise ValueError("an emitter is required: the frame must come from the real converter")

    rows: list[dict[str, Any]] = []

    if records:
        kept = emitter(records)  # evidence_to_frame
        for r in kept.to_dict("records"):
            r["measurement_present"] = True
            r["disposition"] = _disposition_for_measurement_row(r)
            rows.append(r)

    for payload, reason in (dropped or []):
        row = _row_from_dropped(payload, reason)
        if dropped_target_families:
            tgt = str(payload.get("target_chembl_id") or payload.get("target_id") or "").upper()
            if tgt in dropped_target_families:
                row["target_family"] = dropped_target_families[tgt]
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("refusing to write an empty candidate frame")

    # Mixed provenance means mixed dtypes: a value the converter accepted is numeric, a value read straight
    # from a quarantined payload is a string. Writing both under one column makes parquet refuse the file.
    # Coerce the columns whose source type is genuinely mixed, and RECORD that the coercion happened rather
    # than letting it be invisible.
    coerced: dict[str, str] = {}
    for col in ("pchembl_value", "potential_duplicate"):
        if col in frame.columns and frame[col].dtype == object:
            before = frame[col].dtype
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if frame[col].isna().all():
                # Nothing numeric survived; drop the column rather than emit an all-null one that looks
                # like a measurement that was measured and lost.
                frame = frame.drop(columns=[col])
                coerced[col] = f"{before} -> dropped (no numeric value survived)"
            else:
                coerced[col] = f"{before} -> numeric"

    # A stable column order so two builds of the same input produce the same bytes.
    frame = frame.reindex(sorted(frame.columns), axis=1)

    summary = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "rows_total": int(len(frame)),
        "rows_with_measurement": int(frame["measurement_present"].sum()),
        "rows_without_measurement": int((~frame["measurement_present"]).sum()),
        "disposition_counts": {
            k: int(v) for k, v in frame["disposition"].value_counts().items()
        },
        "columns": len(frame.columns),
        "dtype_coercions": coerced,
        "semantic_coverage": {
            col: int(frame[col].notna().sum()) if col in frame.columns else 0
            for col in ("source_action_type", "target_family", "assay_modality",
                        "functional_effect")
        },
    }
    return frame, summary



#: Source relation string -> our qualifier. The SAME mapping the emitter uses, so a quarantined row and an
#: accepted row never disagree about what a relation means.
_QUALIFIER_MAP: Final[dict[str, str]] = {
    "=": "=", "<": "<", ">": ">", "<=": "<=", ">=": ">=", "~": "~",
}


def _normalise_qualifier(raw: Any) -> str:
    """Map a raw source relation to our qualifier vocabulary.

    An absent, empty or unrecognised relation becomes `"unspecified"`. It must never become `"="`: that would
    assert an equality the source did not declare, which is the P0 this phase fixes.
    """
    if raw is None:
        return "unspecified"
    s = str(raw).strip()
    if not s:
        return "unspecified"
    return _QUALIFIER_MAP.get(s, "unspecified")


def _disposition_for_measurement_row(row: dict[str, Any]) -> str:
    """A row with a measurement still needs a semantic decision before it may be labelled.

    The rule here is deliberately conservative and says nothing pharmacological: a row whose annotation is
    unrecognised is quarantined rather than assumed eligible.
    """
    comment = row.get("activity_comment")
    if isinstance(comment, str):
        c = comment.strip().lower()
        if c in _INACTIVE_COMMENTS or c in _ACTIVE_COMMENTS:
            # Direction is asserted by the depositor. Whether that assertion may become a label is the
            # unresolved question; the row is preserved and flagged, not labelled.
            return "QUARANTINED_UNRESOLVED_SEMANTICS"
        if c:
            # Present but not in the recognised vocabulary.
            return "QUARANTINED_UNRESOLVED_SEMANTICS"
    return "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"


def _row_from_dropped(payload: dict[str, Any], reason: str) -> dict[str, Any]:
    """Emit a row for a payload the converter refused, preserving everything it carried.

    Nothing is invented: every value comes from the payload. A missing measurement is recorded as absent, not
    as zero and not as a default.
    """
    return {
        "source_record_id": str(payload.get("activity_id") or ""),
        "activity_id": str(payload.get("activity_id") or ""),
        "compound_key": str(payload.get("molecule_chembl_id")
                            or payload.get("parent_molecule_chembl_id") or ""),
        "target_id": None,  # not known at this layer; the caller attaches it
        "endpoint": (payload.get("standard_type") or None),
        "value": None,
        "unit": (payload.get("standard_units") or None),
        # DEFECT FIX: a quarantined row must express its qualifier in the SAME vocabulary an accepted row
        # uses, so the column has one meaning. `standard_relation` is the raw source operator; mapping it
        # through the same table the emitter uses keeps `=` distinct from `unspecified` distinct from absent.
        # An absent relation becomes `unspecified`, never `=` — that is the P0 this phase exists to fix.
        "qualifier": _normalise_qualifier(payload.get("standard_relation")),
        "relation_raw": (payload.get("standard_relation") or None),
        "value_raw": (payload.get("standard_value") or None),
        "activity_comment": normalise_text(payload.get("activity_comment"),
                                           field="activity_comment"),
        "data_validity_comment": normalise_text(payload.get("data_validity_comment"),
                                                field="data_validity_comment"),
        "potential_duplicate": payload.get("potential_duplicate"),
        "assay_type": (payload.get("assay_type") or None),
        "assay_description": normalise_text(payload.get("assay_description"),
                                             field="assay_description"),
        "assay_chembl_id": normalise_text(payload.get("assay_chembl_id"), field="assay_chembl_id"),
        "document_chembl_id": normalise_text(payload.get("document_chembl_id"),
                                             field="document_chembl_id"),
        "assay_variant_mutation": normalise_text(payload.get("assay_variant_mutation"),
                                                 field="assay_variant_mutation"),
        "assay_variant_accession": normalise_text(payload.get("assay_variant_accession"),
                                                  field="assay_variant_accession"),
        "target_organism": normalise_text(payload.get("target_organism"),
                                          field="target_organism"),
        "bao_label": normalise_text(payload.get("bao_label"), field="bao_label"),
        "pchembl_value": payload.get("pchembl_value"),
        "source_action_type": action_type_text(payload.get("action_type")),
        "target_family": "unknown",
        "assay_modality": assay_modality_for(payload.get("assay_type")),
        "functional_effect": functional_effect_for(
            action_type_text(payload.get("action_type")),
            assay_modality_for(payload.get("assay_type")),
        ),
        "measurement_present": False,
        "drop_reason": reason,
        "disposition": "QUARANTINED_UNRESOLVED_SEMANTICS",
    }


def write_candidate(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    staging_root: Path,
    source_snapshot: dict[str, Any],
    extraction: dict[str, Any],
    summary: dict[str, Any],
    builder_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the candidate and its manifest. Refuses to overwrite anything.

    `builder_identity` lets the caller capture the executing checkout BEFORE any output is
    written. Otherwise the builder's own untracked output directory would appear in
    `git status` and make every in-tree build report a dirty tree. The caller must capture it
    before creating the staging directory; when omitted, identity is read at write time.
    """
    staging_root.mkdir(parents=True, exist_ok=True)
    parquet = staging_root / f"{dataset_id}.activities.parquet"
    manifest_path = staging_root / f"{dataset_id}.manifest.json"

    if parquet.exists() or manifest_path.exists():
        raise SystemExit(
            f"refusing to overwrite candidate artifacts at {staging_root}: a new dataset id is required"
        )

    tmp = parquet.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(parquet)

    manifest = {
        "dataset_id": dataset_id,
        # Phase 3.8.9: five separate identity axes. `dataset_version` is kept as an alias of the
        # structural schema for backward readers, but the semantic and transformation axes are now
        # explicit so a meaning change cannot hide behind an unchanged structural version.
        "dataset_version": CANDIDATE_SCHEMA_VERSION,
        "dataset_status": "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_sha256": _sha256(parquet),
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "semantic_contract_version": _SEMANTIC_CONTRACT_VERSION,
        "transformation_version": _TRANSFORMATION_VERSION,
        "source_snapshot": source_snapshot,
        "extraction": extraction,
        "builder": builder_identity if builder_identity is not None else _executing_identity(),
        "population": summary,
        "column_count": int(len(frame.columns)),
        "columns": sorted(map(str, frame.columns)),
        "notes": [
            "This is a CANDIDATE. It is not qualified for model training.",
            "No label column is produced: the pharmacological meaning of an inactivity annotation is "
            "unresolved (see docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md section 7).",
            "Rows whose measurement was quarantined are preserved with measurement_present=False rather "
            "than discarded, because their annotation is source evidence.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"parquet": str(parquet), "manifest": str(manifest_path), "manifest_body": manifest}


def verify_candidate(dataset_id: str, staging_root: Path) -> list[str]:
    """Verify a candidate against its manifest. Returns a list of violations; empty means valid."""
    parquet = staging_root / f"{dataset_id}.activities.parquet"
    manifest_path = staging_root / f"{dataset_id}.manifest.json"
    problems: list[str] = []

    if not parquet.exists():
        return [f"dataset file missing: {parquet}"]
    if not manifest_path.exists():
        return [f"manifest missing: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    actual = _sha256(parquet)
    if actual != manifest.get("content_sha256"):
        problems.append(
            f"content digest mismatch: manifest {str(manifest.get('content_sha256'))[:16]}…, "
            f"actual {actual[:16]}…"
        )

    frame = pd.read_parquet(parquet)

    declared_cols = manifest.get("columns") or []
    actual_cols = sorted(map(str, frame.columns))
    if list(declared_cols) != actual_cols:
        problems.append("column set does not match the manifest")

    pop = manifest.get("population") or {}
    if pop.get("rows_total") != len(frame):
        problems.append(
            f"population rows_total {pop.get('rows_total')} disagrees with actual {len(frame)}"
        )

    # A candidate must not carry a label column: producing one would mean a semantic decision was made.
    if "label" in frame.columns:
        problems.append(
            "the candidate carries a `label` column; a label requires an approved decision rule, which "
            "this phase does not have"
        )

    builder = manifest.get("builder") or {}
    if not builder.get("verifiable"):
        problems.append(
            "builder identity is unverified (uncommitted tree or no commit): the manifest cannot claim "
            "that a commit reproduces this build"
        )

    return problems

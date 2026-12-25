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
    SUPPORTED_SCHEMA_VERSIONS,
    compatibility,
    validate_frame_contract,
    validate_manifest_versions,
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



#: Re-exported from the shared, field-aware normalisation module so existing callers
#: (and the tests that pin `cr.normalise_text`) keep one implementation.
from ..evidence.textnorm import (  # noqa: E402,F401
    ARTIFACT_PRONE_FIELDS as _ARTIFACT_PRONE_FIELDS,
    SERIALISATION_ARTIFACTS as _SERIALISATION_ARTIFACTS,
    normalise_text,
)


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
    dropped_identities: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble a candidate frame from evidence records plus quarantined payloads.

    ``dropped`` carries the payloads ``activity_to_evidence`` refused, paired with
    the drop reason. Those rows are emitted with the same schema as accepted rows,
    ``measurement_present=False``, a disposition of ``QUARANTINED_UNRESOLVED_SEMANTICS``
    and full raw provenance preserved.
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
        tgt = str(payload.get("target_chembl_id") or "").upper()
        if dropped_identities and tgt in dropped_identities:
            ident = dropped_identities[tgt]
            row["target_id"] = getattr(ident, "target_id", None)
            row["target_chembl_id"] = getattr(ident, "target_chembl_id", None) or row["target_chembl_id"]
            row["target_identity_status"] = getattr(ident, "status", None).value if getattr(ident, "status", None) is not None else row["target_identity_status"]
            row["target_identity_rule"] = getattr(ident, "rule", None) or row["target_identity_rule"]
            row["target_family"] = getattr(ident, "family", None) or row["target_family"]
        elif dropped_target_families:
            if tgt in dropped_target_families:
                row["target_family"] = dropped_target_families[tgt]
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("refusing to write an empty candidate frame")

    # Mixed provenance means mixed dtypes: a value the converter accepted is numeric, a value read
    # straight from a quarantined payload is a string. Writing both under one column makes parquet
    # refuse the file. Coerce the columns whose source type is genuinely mixed and record it.
    coerced: dict[str, str] = {}
    for col in ("pchembl_value", "potential_duplicate"):
        if col in frame.columns and frame[col].dtype == object:
            before = frame[col].dtype
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if frame[col].isna().all():
                frame = frame.drop(columns=[col])
                coerced[col] = f"{before} -> dropped (no numeric value survived)"
            else:
                coerced[col] = f"{before} -> numeric"
    # The whole-frame raw JSON column preserves quarantined pchembl_value values even
    # when the typed column is dropped; record numeric string fields as text only.
    for col in ("standard_text_value", "text_value", "pchembl_value"):
        if col in frame.columns and frame[col].dtype == object:
            # Keep a consistent object type; the column contains text on text-only
            # rows and numeric on numeric rows, so store as normalized text.
            pass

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
                        "functional_effect", "target_chembl_id", "target_identity_status")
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
    """Emit a row for a payload the converter refused, preserving every source field.

    The schema is identical to an accepted row: raw fields are kept verbatim, the
    normalised fields use the same vocabulary, and ``raw_activity_json`` preserves
    the complete source object.  Nothing is invented: a missing measurement is
    recorded as absent, not as zero and not as a default.
    """
    from ..data.chembl import (
        CHEMBL_LICENSE,
        _mechanism_from_activity,
        _raw_json_text,
        _raw_scalar_text,
        _technique_decision,
        parse_measurement,
    )
    from ..evidence.model import Mechanism, make_evidence_id

    decision = _technique_decision(payload)
    action_raw = payload.get("action_type")
    action_text = action_type_text(action_raw)
    modality = assay_modality_for(payload.get("assay_type"))
    measurement = parse_measurement(payload)
    endpoint_value = measurement.endpoint.value if measurement.endpoint is not None else None
    mechanism = (
        _mechanism_from_activity(payload, measurement.endpoint, None).value
        if measurement.endpoint is not None else Mechanism.UNKNOWN.value
    )
    provenance = measurement.provenance()
    compound_key_value = str(
        payload.get("molecule_chembl_id") or payload.get("parent_molecule_chembl_id") or ""
    )
    raw_activity = _raw_json_text(payload)
    return {
        "evidence_id": make_evidence_id(
            "chembl", str(payload.get("activity_id") or ""),
            str(payload.get("target_chembl_id") or ""), compound_key_value,
        ),
        "source_record_id": str(payload.get("activity_id") or ""),
        "activity_id": str(payload.get("activity_id") or ""),
        "compound_key": compound_key_value,
        "target_id": None,  # resolved by the builder through the canonical registry
        "target_chembl_id": _raw_scalar_text(payload.get("target_chembl_id")),
        "target_identity_status": "UNRESOLVED",
        "target_identity_rule": "not_yet_resolved_at_row_layer",
        "endpoint": endpoint_value,
        "endpoint_raw": _raw_scalar_text(payload.get("standard_type")),
        "type_raw": _raw_scalar_text(payload.get("type")),
        "value": None,
        "unit": None,
        "qualifier": _normalise_qualifier(payload.get("standard_relation")),
        "relation_raw": provenance.get("relation_raw"),
        "relation_outcome": provenance.get("relation_outcome"),
        "relation_field": provenance.get("relation_field"),
        "relation_source_raw": _raw_scalar_text(payload.get("relation")),
        "standard_relation_raw": _raw_scalar_text(payload.get("standard_relation")),
        "value_raw": provenance.get("value_raw"),
        "units_raw": provenance.get("units_raw"),
        "source_value_raw": _raw_scalar_text(payload.get("value")),
        "source_units_raw": _raw_scalar_text(payload.get("units")),
        "log_form": provenance.get("log_form") or None,
        "exponent_raw": provenance.get("exponent_raw") or None,
        "value_published_nm": provenance.get("value_published_nm") or None,
        "value_reconstructed_nm": provenance.get("value_reconstructed_nm") or None,
        "reconstruction_ratio": provenance.get("reconstruction_ratio") or None,
        "parse_status": provenance.get("parse_status") or None,
        "transform_chain": " | ".join(
            (f"quarantine:{reason}", *measurement.provenance_tokens())
        ),
        "mechanism": mechanism,
        "replication_group": _raw_scalar_text(payload.get("document_chembl_id")),
        "source": "chembl",
        "license_notice": CHEMBL_LICENSE,
        "activity_comment": normalise_text(payload.get("activity_comment"),
                                           field="activity_comment"),
        "activity_comment_raw": _raw_scalar_text(payload.get("activity_comment")),
        "data_validity_comment": normalise_text(payload.get("data_validity_comment"),
                                                field="data_validity_comment"),
        "data_validity_comment_raw": _raw_scalar_text(payload.get("data_validity_comment")),
        "potential_duplicate": payload.get("potential_duplicate"),
        "assay_type": _raw_scalar_text(payload.get("assay_type")),
        "assay_description": normalise_text(payload.get("assay_description"),
                                             field="assay_description"),
        "assay_description_raw": _raw_scalar_text(payload.get("assay_description")),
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
        "bao_endpoint": _raw_scalar_text(payload.get("bao_endpoint")),
        "bao_format": _raw_scalar_text(payload.get("bao_format")),
        "pchembl_value": payload.get("pchembl_value"),
        "pchembl_value_raw": _raw_scalar_text(payload.get("pchembl_value")),
        "source_action_type": action_text,
        "action_type_raw": _raw_scalar_text(action_raw),
        "target_family": "unknown",
        "assay_modality": modality,
        "functional_effect": functional_effect_for(action_text, modality),
        "technique": decision.technique.value,
        "technique_basis": decision.basis,
        "standard_text_value": _raw_scalar_text(payload.get("standard_text_value")),
        "text_value": _raw_scalar_text(payload.get("text_value")),
        "standard_text_value_normalized": normalise_text(payload.get("standard_text_value"),
                                                          field="standard_text_value"),
        "text_value_normalized": normalise_text(payload.get("text_value"), field="text_value"),
        "source_record_id_secondary": _raw_scalar_text(payload.get("record_id")),
        "src_id": _raw_scalar_text(payload.get("src_id")),
        "molecule_chembl_id": _raw_scalar_text(payload.get("molecule_chembl_id")),
        "parent_molecule_chembl_id": _raw_scalar_text(payload.get("parent_molecule_chembl_id")),
        "activity_properties_json": _raw_json_text(payload.get("activity_properties")),
        "canonical_smiles": _raw_scalar_text(payload.get("canonical_smiles")),
        "data_validity_description": _raw_scalar_text(payload.get("data_validity_description")),
        "document_journal": _raw_scalar_text(payload.get("document_journal")),
        "document_year": _raw_scalar_text(payload.get("document_year")),
        "ligand_efficiency_json": _raw_json_text(payload.get("ligand_efficiency")),
        "modality_raw": _raw_scalar_text(payload.get("modality")),
        "molecule_pref_name": _raw_scalar_text(payload.get("molecule_pref_name")),
        "qudt_units": _raw_scalar_text(payload.get("qudt_units")),
        "standard_flag": _raw_scalar_text(payload.get("standard_flag")),
        "standard_upper_value": _raw_scalar_text(payload.get("standard_upper_value")),
        "target_pref_name": _raw_scalar_text(payload.get("target_pref_name")),
        "target_tax_id": _raw_scalar_text(payload.get("target_tax_id")),
        "toid": _raw_scalar_text(payload.get("toid")),
        "uo_units": _raw_scalar_text(payload.get("uo_units")),
        "upper_value": _raw_scalar_text(payload.get("upper_value")),
        "raw_activity_json": raw_activity,
        "measurement_present": False,
        "drop_reason": reason,
        "disposition": "QUARANTINED_UNRESOLVED_SEMANTICS",
    }


def _expected_artifact_rel(dataset_id: str) -> str:
    return f"data/candidates/{dataset_id}/{dataset_id}.activities.parquet"


def _artifact_filename(dataset_id: str) -> str:
    return f"{dataset_id}.activities.parquet"


def _write_candidate_sidecars(
    *,
    dataset_id: str,
    staging_root: Path,
    parquet: Path,
    columns: list[str],
    summary: dict[str, Any],
    source_snapshot: dict[str, Any],
    extraction: dict[str, Any],
    builder_identity: dict[str, Any] | None,
    artifact_rel_path: str | None,
    source_snapshot_id: str | None,
    version_evidence: dict[str, Any] | None,
    endpoint_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    manifest_path = staging_root / f"{dataset_id}.manifest.json"
    pointer_path = staging_root / "pointer.json"
    declaration_path = staging_root / "version_declaration.json"
    if any(p.exists() for p in (manifest_path, pointer_path, declaration_path)):
        raise SystemExit(
            f"refusing to overwrite candidate metadata at {staging_root}: a new dataset id is required"
        )

    manifest = {
        "dataset_id": dataset_id,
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
        "column_count": int(len(columns)),
        "columns": sorted(map(str, columns)),
        "notes": [
            "This is a CANDIDATE. It is not qualified for model training.",
            "No training-outcome column is produced: the pharmacological meaning of an inactivity "
            "annotation is unresolved (see docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md section 7).",
            "Rows whose measurement was quarantined are preserved with measurement_present=False and "
            "the same raw provenance columns as accepted rows; quarantine is a classification, not a "
            "discard.",
            "Canonical target namespace: target_id is an NPN internal identifier (TGT_*); the source "
            "ChEMBL target identifier is carried separately in target_chembl_id; target_identity_status "
            "is RESOLVED/UNRESOLVED/AMBIGUOUS/REJECTED.",
            "assay technique is UNKNOWN unless the assay description contains an explicit method phrase; "
            "assay_type is a modality annotation, not a technique.",
        ],
    }
    if endpoint_contract is not None:
        manifest["endpoint_contract"] = endpoint_contract
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    pointer = {
        "artifact_bytes": parquet.stat().st_size,
        "artifact_path": artifact_rel_path or _expected_artifact_rel(dataset_id),
        "artifact_sha256": manifest["content_sha256"],
        "builder_commit": (manifest.get("builder") or {}).get("commit"),
        "columns": int(len(columns)),
        "dataset_id": dataset_id,
        "dataset_status": manifest["dataset_status"],
        "manifest_sha256": manifest_sha,
        "retrieval": "The artifact is a versioned file at `artifact_path` (or within the local staging root if untracked); verify with scripts/verify_candidate_artifact.py --dataset-id <dataset_id> --root <root>. No network retrieval is required. Do not substitute an artifact from another dataset id.",
        "rows": int(summary.get("rows_total") or 0),
        "schema": manifest["schema_version"],
        "semantic_contract_version": manifest["semantic_contract_version"],
        "source_snapshot_id": source_snapshot_id or str((source_snapshot or {}).get("cache_id") or "chembl-snapshot-20261201T075425Z"),
        "transformation_version": manifest["transformation_version"],
        "verification": "sha256 of the file must equal artifact_sha256, its byte size must equal artifact_bytes, and the row/column counts recorded in the manifest must match the parquet. A missing or mismatched file is a failure, not a fallback.",
    }
    pointer_path.write_text(json.dumps(pointer, indent=2, sort_keys=True), encoding="utf-8", newline="\n")

    declaration = {
        "dataset_id": dataset_id,
        "evidence": version_evidence or {
            "schema_version": "schema 2.0.0: canonical target namespace, raw/normalized provenance fields, technique basis and raw activity JSON",
            "semantic_contract_version": "conservative evidence-first technique semantics; strict target namespace; quarantine preserves all raw source fields",
            "transformation_version": "implementation that produced these values (Phase 3.9.7)",
        },
        "manifest_sha256": manifest_sha,
        "note": (
            "Versioned candidate built by scripts/build_candidate_dataset.py at the recorded "
            "builder commit; historical candidate artifacts remain byte-unchanged."
        ),
        "schema_version": manifest["schema_version"],
        "semantic_contract_version": manifest["semantic_contract_version"],
        "source_snapshot_id": pointer["source_snapshot_id"],
        "transformation_version": manifest["transformation_version"],
    }
    declaration_path.write_text(json.dumps(declaration, indent=2, sort_keys=True), encoding="utf-8", newline="\n")

    return {
        "parquet": str(parquet),
        "manifest": str(manifest_path),
        "pointer": str(pointer_path),
        "version_declaration": str(declaration_path),
        "manifest_body": manifest,
        "pointer_body": pointer,
        "version_declaration_body": declaration,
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
    artifact_rel_path: str | None = None,
    source_snapshot_id: str | None = None,
    version_evidence: dict[str, Any] | None = None,
    endpoint_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the candidate parquet, manifest, pointer and version declaration.

    Refuses to overwrite anything.  The full artifact chain is written together so
    every verification path can check Parquet -> pointer -> manifest -> version
    declaration without reconstructing missing links.
    """
    staging_root.mkdir(parents=True, exist_ok=True)
    parquet = staging_root / _artifact_filename(dataset_id)
    manifest_path = staging_root / f"{dataset_id}.manifest.json"
    pointer_path = staging_root / "pointer.json"
    declaration_path = staging_root / "version_declaration.json"

    if any(p.exists() for p in (parquet, manifest_path, pointer_path, declaration_path)):
        raise SystemExit(
            f"refusing to overwrite candidate artifacts at {staging_root}: a new dataset id is required"
        )

    tmp = parquet.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(parquet)
    return _write_candidate_sidecars(
        dataset_id=dataset_id,
        staging_root=staging_root,
        parquet=parquet,
        columns=sorted(map(str, frame.columns)),
        summary=summary,
        source_snapshot=source_snapshot,
        extraction=extraction,
        builder_identity=builder_identity,
        artifact_rel_path=artifact_rel_path,
        source_snapshot_id=source_snapshot_id,
        version_evidence=version_evidence,
        endpoint_contract=endpoint_contract,
    )


def _arrow_schema(columns: list[str]):
    import pyarrow as pa

    fields = []
    for col in columns:
        if col in ("value", "pchembl_value"):
            fields.append(pa.field(col, pa.float64()))
        elif col == "potential_duplicate":
            fields.append(pa.field(col, pa.int64()))
        elif col == "measurement_present":
            fields.append(pa.field(col, pa.bool_()))
        else:
            fields.append(pa.field(col, pa.large_string()))
    return pa.schema(fields)


def _coerce_chunk_for_arrow(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.reindex(columns=columns)
    for col in columns:
        if col in ("measurement_present",):
            out[col] = out[col].astype(bool)
        elif col in ("value", "pchembl_value"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif col == "potential_duplicate":
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            vals = []
            for v in out[col].tolist():
                if v is None or (isinstance(v, float) and v != v) or v is pd.NA:
                    vals.append(None)
                else:
                    vals.append(str(v))
            out[col] = pd.Series(vals, index=out.index, dtype=object)
    return out


def write_candidate_from_chunks(
    chunks: Any,
    *,
    dataset_id: str,
    staging_root: Path,
    source_snapshot: dict[str, Any],
    extraction: dict[str, Any],
    builder_identity: dict[str, Any] | None = None,
    artifact_rel_path: str | None = None,
    source_snapshot_id: str | None = None,
    version_evidence: dict[str, Any] | None = None,
    endpoint_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream candidate chunks to one parquet and write the full metadata chain.

    Each chunk is ``(frame, summary)``.  Streaming avoids holding hundreds of
    thousands of full raw-JSON rows and their pandas copies in memory at once while
    still producing one canonical artifact.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    staging_root.mkdir(parents=True, exist_ok=True)
    parquet = staging_root / _artifact_filename(dataset_id)
    manifest_path = staging_root / f"{dataset_id}.manifest.json"
    pointer_path = staging_root / "pointer.json"
    declaration_path = staging_root / "version_declaration.json"
    if any(p.exists() for p in (parquet, manifest_path, pointer_path, declaration_path)):
        raise SystemExit(
            f"refusing to overwrite candidate artifacts at {staging_root}: a new dataset id is required"
        )

    tmp = parquet.with_suffix(".parquet.tmp")
    writer = None
    columns: list[str] | None = None
    schema = None
    totals = {
        "rows_total": 0,
        "rows_with_measurement": 0,
        "rows_without_measurement": 0,
        "disposition_counts": {},
        "semantic_coverage": {},
    }
    try:
        for frame, chunk_summary in chunks:
            if frame.empty:
                continue
            chunk_cols = sorted(map(str, frame.columns))
            if columns is None:
                columns = chunk_cols
                schema = _arrow_schema(columns)
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            elif chunk_cols != columns:
                missing = sorted(set(columns) - set(chunk_cols))
                extra = sorted(set(chunk_cols) - set(columns))
                raise ValueError(
                    f"chunk column mismatch: missing={missing[:5]} extra={extra[:5]}"
                )
            coerced = _coerce_chunk_for_arrow(frame, columns)
            arrays = []
            for col in columns:
                try:
                    arrays.append(pa.array(coerced[col].tolist(), type=schema.field(col).type, from_pandas=True))
                except Exception as exc:  # noqa: BLE001
                    vals = coerced[col].tolist()
                    bad = next((v for v in vals if v is not None and not isinstance(v, (str, bool, int, float))), "?")
                    raise TypeError(f"arrow conversion failed for column {col!r} type {schema.field(col).type}: {exc}; sample={type(bad).__name__}:{bad!r}") from exc
            table = pa.Table.from_arrays(arrays, schema=schema)
            writer.write_table(table)
            totals["rows_total"] += int(chunk_summary.get("rows_total", len(frame)))
            totals["rows_with_measurement"] += int(chunk_summary.get("rows_with_measurement", 0))
            totals["rows_without_measurement"] += int(chunk_summary.get("rows_without_measurement", 0))
            for k, v in (chunk_summary.get("disposition_counts") or {}).items():
                totals["disposition_counts"][k] = totals["disposition_counts"].get(k, 0) + int(v)
            for k, v in (chunk_summary.get("semantic_coverage") or {}).items():
                totals["semantic_coverage"][k] = totals["semantic_coverage"].get(k, 0) + int(v)
    finally:
        if writer is not None:
            writer.close()

    if columns is None:
        raise SystemExit("refusing to write an empty candidate frame")
    tmp.replace(parquet)
    summary = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "rows_total": totals["rows_total"],
        "rows_with_measurement": totals["rows_with_measurement"],
        "rows_without_measurement": totals["rows_without_measurement"],
        "disposition_counts": dict(sorted(totals["disposition_counts"].items())),
        "columns": len(columns),
        "dtype_coercions": {},
        "semantic_coverage": totals["semantic_coverage"],
    }
    return _write_candidate_sidecars(
        dataset_id=dataset_id,
        staging_root=staging_root,
        parquet=parquet,
        columns=columns,
        summary=summary,
        source_snapshot=source_snapshot,
        extraction=extraction,
        builder_identity=builder_identity,
        artifact_rel_path=artifact_rel_path,
        source_snapshot_id=source_snapshot_id,
        version_evidence=version_evidence,
        endpoint_contract=endpoint_contract,
    )


def _resolve_candidate_dir(dataset_id: str, root: Path) -> Path:
    """Allow either a parent directory (containing <dataset_id>/) or the dataset dir itself."""
    if (root / f"{dataset_id}.activities.parquet").exists() or (root / "pointer.json").exists():
        return root
    return root / dataset_id


def verification_report(dataset_id: str, root: Path) -> dict[str, Any]:
    """Full artifact-chain verification report.

    Checks Parquet -> pointer -> manifest -> version declaration -> schema/semantic
    compatibility.  Returns a machine-readable dict; ``verify_candidate`` returns
    ``report["problems"]``.
    """
    root = Path(root)
    candidate_dir = _resolve_candidate_dir(dataset_id, root)
    parquet = candidate_dir / _artifact_filename(dataset_id)
    manifest_path = candidate_dir / f"{dataset_id}.manifest.json"
    pointer_path = candidate_dir / "pointer.json"
    declaration_path = candidate_dir / "version_declaration.json"
    problems: list[str] = []
    checks: dict[str, Any] = {}

    report: dict[str, Any] = {
        "dataset_id": dataset_id,
        "requested_root": str(root),
        "candidate_dir": str(candidate_dir),
        "ok": False,
        "problems": problems,
        "checks": checks,
        "paths": {
            "artifact": str(parquet),
            "manifest": str(manifest_path),
            "pointer": str(pointer_path),
            "version_declaration": str(declaration_path),
        },
        "artifact": None,
        "manifest": None,
        "pointer": None,
        "version_declaration": None,
        "versions": {},
        "compatibility": None,
    }

    if not candidate_dir.exists():
        problems.append(f"candidate directory missing: {candidate_dir}")
        return report

    pointer = None
    manifest = None
    declaration = None
    if pointer_path.exists():
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"pointer cannot be parsed: {type(exc).__name__}: {exc}")
    else:
        problems.append(f"pointer missing: {pointer_path}")
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"manifest cannot be parsed: {type(exc).__name__}: {exc}")
    else:
        problems.append(f"manifest missing: {manifest_path}")
    if declaration_path.exists():
        try:
            declaration = json.loads(declaration_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"version_declaration cannot be parsed: {type(exc).__name__}: {exc}")
    else:
        problems.append(f"version_declaration missing: {declaration_path}")

    report["pointer"] = pointer
    report["manifest"] = manifest
    report["version_declaration"] = declaration

    if not parquet.exists():
        problems.append(f"ARTIFACT MISSING: {parquet}")
    else:
        artifact_info = {
            "path": str(parquet),
            "exists": True,
            "bytes": parquet.stat().st_size,
            "sha256": _sha256(parquet),
        }
        report["artifact"] = artifact_info

    checks["pointer_present"] = pointer is not None
    checks["manifest_present"] = manifest is not None
    checks["version_declaration_present"] = declaration is not None
    checks["artifact_present"] = parquet.exists()

    # ---- pointer metadata checks -------------------------------------------------
    if pointer is not None:
        if pointer.get("dataset_id") != dataset_id:
            problems.append(f"pointer dataset_id {pointer.get('dataset_id')!r} != {dataset_id!r}")
        if pointer.get("schema") not in {None} | set(SUPPORTED_SCHEMA_VERSIONS):
            problems.append(f"pointer schema is not supported: {pointer.get('schema')!r}")
        if pointer.get("dataset_status") != "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING":
            problems.append("pointer dataset_status is not CANDIDATE_NOT_QUALIFIED_FOR_TRAINING")
        apath = str(pointer.get("artifact_path") or "")
        expected_suffix = f"{dataset_id}/{_artifact_filename(dataset_id)}"
        norm_parts = apath.replace("\\", "/").split("/")
        if (
            not apath
            or apath.startswith(("/", "\\"))
            or ".." in norm_parts
            or not apath.endswith(expected_suffix)
            or len(norm_parts) < 2
        ):
            problems.append(
                "pointer artifact_path does not name the expected dataset artifact (path traversal or wrong dataset): "
                f"{apath!r}"
            )
        if not isinstance(pointer.get("artifact_bytes"), int) or pointer.get("artifact_bytes") <= 0:
            problems.append("pointer artifact_bytes missing or invalid")
        sha = str(pointer.get("artifact_sha256") or "")
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            problems.append("pointer artifact_sha256 is not a 64-hex digest")

    if parquet.exists() and report["artifact"] is not None:
        art = report["artifact"]
        if pointer is not None:
            if art["bytes"] != pointer.get("artifact_bytes"):
                problems.append(
                    f"artifact byte size {art['bytes']} != pointer {pointer.get('artifact_bytes')}"
                )
            if art["sha256"] != pointer.get("artifact_sha256"):
                problems.append(
                    f"sha256 mismatch: pointer {str(pointer.get('artifact_sha256'))[:16]}…, "
                    f"actual {art['sha256'][:16]}…"
                )
        if manifest is not None and art["sha256"] != manifest.get("content_sha256"):
            problems.append(
                f"manifest content digest mismatch: manifest {str(manifest.get('content_sha256'))[:16]}…, "
                f"actual {art['sha256'][:16]}…"
            )

    # ---- manifest & frame contract ----------------------------------------------
    frame = None
    if manifest is not None and parquet.exists():
        try:
            frame = pd.read_parquet(parquet)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"artifact cannot be read as parquet: {type(exc).__name__}: {exc}")
    if frame is not None:
        report["artifact"]["rows"] = int(len(frame))
        report["artifact"]["columns"] = int(len(frame.columns))
        declared_cols = manifest.get("columns") or []
        actual_cols = sorted(map(str, frame.columns))
        if sorted(map(str, declared_cols)) != actual_cols:
            problems.append("column set does not match the manifest")
        if manifest.get("column_count") not in (None, len(frame.columns)):
            problems.append(
                f"manifest column_count {manifest.get('column_count')} != actual {len(frame.columns)}"
            )
        if pointer is not None:
            if pointer.get("rows") != len(frame):
                problems.append(f"rows {len(frame)} != pointer {pointer.get('rows')}")
            if pointer.get("columns") != len(frame.columns):
                problems.append(f"columns {len(frame.columns)} != pointer {pointer.get('columns')}")

    if manifest is not None:
        if manifest.get("dataset_id") != dataset_id:
            problems.append(f"manifest dataset_id {manifest.get('dataset_id')!r} != {dataset_id!r}")
        if manifest.get("dataset_status") != "CANDIDATE_NOT_QUALIFIED_FOR_TRAINING":
            problems.append("manifest dataset_status is not CANDIDATE_NOT_QUALIFIED_FOR_TRAINING")
        builder = manifest.get("builder") or {}
        if not builder.get("verifiable"):
            problems.append(
                "builder identity is unverified (uncommitted tree or no commit): the manifest cannot claim "
                "that a commit reproduces this build"
            )
        if not isinstance(builder.get("commit"), str) or len(builder.get("commit") or "") != 40:
            problems.append("builder commit is missing or not a 40-hex commit")
        pop = manifest.get("population") or {}
        if frame is not None and pop.get("rows_total") != len(frame):
            problems.append(
                f"population rows_total {pop.get('rows_total')} disagrees with actual {len(frame)}"
            )
        if frame is not None and "label" in frame.columns:
            problems.append(
                "the candidate carries a `label` column; a label requires an approved decision rule, which "
                "this phase does not have"
            )

    # ---- version declaration chain ----------------------------------------------
    if declaration is not None and manifest_path.exists():
        actual_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if declaration.get("manifest_sha256") != actual_manifest_sha:
            raw_bytes = manifest_path.read_bytes()
            lf_manifest_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
            crlf_manifest_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
            legacy_crlf = (
                (manifest or {}).get("schema_version") == "cns-candidate-2.0.0"
                and (manifest or {}).get("semantic_contract_version") == "cns-semantics-2.0.0"
            )
            if legacy_crlf and declaration.get("manifest_sha256") in (lf_manifest_sha, crlf_manifest_sha):
                report.setdefault("legacy_adapters", []).append(
                    "manifest_sha256_lf_normalized_for_legacy_2.0.0_windows_build"
                )
            else:
                problems.append(
                    "version_declaration manifest_sha256 does not match the manifest bytes: "
                    f"declaration {str(declaration.get('manifest_sha256'))[:16]}…, "
                    f"actual {actual_manifest_sha[:16]}…"
                )
        if declaration.get("dataset_id") != dataset_id:
            problems.append(f"version_declaration dataset_id != {dataset_id!r}")

    if pointer is not None:
        pointer_manifest_sha = pointer.get("manifest_sha256")
        pointer_schema = pointer.get("schema") or (manifest or {}).get("schema_version")
        legacy_pointer = pointer_schema in {"cns-candidate-1.0.0", "cns-candidate-1.1.0"}
        if not isinstance(pointer_manifest_sha, str) or len(pointer_manifest_sha) != 64:
            if legacy_pointer and declaration is not None and isinstance(declaration.get("manifest_sha256"), str):
                # Explicit legacy adapter: historical 1.0.0/1.1.0 pointers predate
                # manifest_sha256. The version declaration sidecar is the recorded
                # manifest digest; it is still checked against the actual bytes below.
                report.setdefault("legacy_adapters", []).append(
                    "pointer_manifest_sha256_from_version_declaration_for_legacy_schema"
                )
            else:
                problems.append("pointer manifest_sha256 is missing or invalid")
        elif manifest_path.exists():
            raw_manifest_bytes = manifest_path.read_bytes()
            actual_manifest_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
            lf_manifest_sha = hashlib.sha256(raw_manifest_bytes.replace(b"\r\n", b"\n")).hexdigest()
            legacy_crlf = (
                pointer_schema == "cns-candidate-2.0.0"
                and (manifest or {}).get("semantic_contract_version") == "cns-semantics-2.0.0"
            )
            crlf_manifest_sha = hashlib.sha256(
                raw_manifest_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            ).hexdigest()
            if pointer_manifest_sha != actual_manifest_sha:
                if legacy_crlf and pointer_manifest_sha in (lf_manifest_sha, crlf_manifest_sha):
                    report.setdefault("legacy_adapters", []).append(
                        "manifest_sha256_lf_normalized_for_legacy_2.0.0_windows_build"
                    )
                else:
                    problems.append("pointer manifest_sha256 does not match the manifest bytes")

    # ---- version axes compatibility ----------------------------------------------
    versions: dict[str, Any] = {}
    if manifest is not None:
        for key in ("schema_version", "semantic_contract_version", "transformation_version",
                    "source_snapshot"):
            versions[key] = manifest.get(key)
    if pointer is not None:
        for key in ("schema", "semantic_contract_version", "transformation_version",
                    "source_snapshot_id"):
            versions[f"pointer_{key}"] = pointer.get(key)
    if declaration is not None:
        for key in ("schema_version", "semantic_contract_version", "transformation_version",
                    "source_snapshot_id"):
            versions[f"declaration_{key}"] = declaration.get(key)
    report["versions"] = versions

    if manifest is not None:
        effective = dict(manifest)
        # Historical 1.0.0 manifests predate the split axes; the sidecar declaration
        # is the authority for those axes and the pointer must agree with it.
        if manifest.get("schema_version") == "cns-candidate-1.0.0" and declaration is not None:
            for field in ("schema_version", "semantic_contract_version", "transformation_version"):
                if not effective.get(field):
                    effective[field] = declaration.get(field)
        compat = compatibility(effective)
        report["compatibility"] = compat
        problems.extend(compat.get("problems", []))
        if frame is not None:
            problems.extend(validate_frame_contract(frame, effective))
        problems.extend(validate_manifest_versions(effective))

        for field, pfield in (
            ("schema_version", "schema"),
            ("semantic_contract_version", "semantic_contract_version"),
            ("transformation_version", "transformation_version"),
        ):
            if pointer is not None and pointer.get(pfield) != effective.get(field):
                problems.append(
                    f"pointer {pfield} {pointer.get(pfield)!r} != manifest {field} {effective.get(field)!r}"
                )
            if declaration is not None and declaration.get(field) != effective.get(field):
                problems.append(
                    f"version_declaration {field} {declaration.get(field)!r} != manifest {field} {effective.get(field)!r}"
                )
        if pointer is not None and manifest.get("source_snapshot", {}).get("cache_id") is not None:
            if pointer.get("source_snapshot_id") != manifest["source_snapshot"].get("cache_id"):
                problems.append("pointer source_snapshot_id disagrees with manifest source_snapshot.cache_id")
        if declaration is not None and pointer is not None:
            if declaration.get("source_snapshot_id") != pointer.get("source_snapshot_id"):
                problems.append("version_declaration source_snapshot_id disagrees with pointer")
        if pointer is not None:
            if pointer.get("builder_commit") != (manifest.get("builder") or {}).get("commit"):
                problems.append("pointer builder_commit disagrees with manifest builder.commit")

    # ---- canonical target namespace checks (schema 2.0.0+) ------------------------
    if frame is not None and manifest is not None and manifest.get("schema_version") == CANDIDATE_SCHEMA_VERSION:
        required_target_cols = ("target_id", "target_chembl_id", "target_identity_status", "target_identity_rule")
        for _c in required_target_cols:
            if _c not in frame.columns:
                problems.append(f"canonical schema lacks required target column: {_c}")
        if "target_id" in frame.columns:
            nonnull_ids = frame["target_id"].dropna().astype(str)
            bad_internal = sorted(set(nonnull_ids[~nonnull_ids.str.match(r"^TGT_[A-Za-z0-9_]+$")].unique()))
            if bad_internal:
                problems.append(f"target_id contains values outside internal TGT_* namespace: {bad_internal[:5]}")
        if "target_chembl_id" in frame.columns:
            ch = frame["target_chembl_id"].dropna().astype(str)
            bad_ch = sorted(set(ch[~ch.str.match(r"^CHEMBL[A-Za-z0-9_]+$", case=False)].unique()))
            if bad_ch:
                problems.append(f"target_chembl_id contains malformed values: {bad_ch[:5]}")
        if {"target_id", "target_identity_status"} <= set(frame.columns):
            ids = frame["target_id"]
            status = frame["target_identity_status"].astype(str)
            if ids.isna().any() or status.isna().any():
                missing_status = int(status.isna().sum())
                missing_id_rows = frame[status == "RESOLVED"]["target_id"].isna().sum() if "RESOLVED" in set(status) else 0
                if missing_status:
                    problems.append("target_identity_status contains NULL values")
                if missing_id_rows:
                    problems.append("RESOLVED target_identity_status rows lack target_id")
            resolved = frame[status == "RESOLVED"]
            if resolved["target_id"].isna().any():
                problems.append("RESOLVED rows are missing target_id")
            if "target_chembl_id" in resolved.columns and resolved["target_chembl_id"].isna().any():
                problems.append("RESOLVED rows are missing target_chembl_id")
            unresolved_with_id = frame[ids.notna() & (status != "RESOLVED")]
            if len(unresolved_with_id):
                problems.append(f"unresolved/ambiguous/rejected statuses carry a target_id: {len(unresolved_with_id)} rows")
            allowed = {"RESOLVED", "UNRESOLVED", "AMBIGUOUS", "REJECTED"}
            bad_status = sorted(set(status.dropna()) - allowed)
            if bad_status:
                problems.append(f"target_identity_status values outside closed domain: {bad_status[:5]}")

    # ---- endpoint contract (schema 2.0.0+ or explicitly present) -----------------
    endpoint_contract = (manifest or {}).get("endpoint_contract")
    if manifest is not None and (manifest.get("schema_version") == CANDIDATE_SCHEMA_VERSION or endpoint_contract is not None):
        from ..data.technique import (
            ACQUISITION_DEFAULT_ENDPOINTS,
            TECHNIQUE_CLASSIFIER_VERSION,
            parser_supported_endpoints,
        )
        if endpoint_contract is None:
            problems.append("manifest lacks endpoint_contract in schema 2.0.0")
        else:
            report["endpoint_contract"] = endpoint_contract
            for key in ("source_acquisition_filter", "candidate_stage_endpoint_filter",
                        "parser_supported_endpoints", "source_coverage_limitations"):
                if key not in endpoint_contract:
                    problems.append(f"endpoint_contract lacks required key: {key}")
            acq = endpoint_contract.get("source_acquisition_filter") or {}
            acq_types = acq.get("standard_types") if isinstance(acq, dict) else None
            if list(acq_types or []) != list(ACQUISITION_DEFAULT_ENDPOINTS):
                problems.append(
                    "endpoint_contract source_acquisition_filter.standard_types does not match "
                    f"the acquisition default {list(ACQUISITION_DEFAULT_ENDPOINTS)}"
                )
            cand = endpoint_contract.get("candidate_stage_endpoint_filter")
            if not isinstance(cand, dict) or cand.get("mode") != "none":
                problems.append("endpoint_contract candidate_stage_endpoint_filter.mode must be 'none'")
            parser_list = endpoint_contract.get("parser_supported_endpoints")
            if not isinstance(parser_list, (list, dict)):
                problems.append("endpoint_contract parser_supported_endpoints is missing or not a list")
            else:
                expected_parser = parser_supported_endpoints()
                actual_parser = parser_list.get("endpoints") if isinstance(parser_list, dict) else parser_list
                if sorted(map(str, actual_parser or [])) != sorted(expected_parser):
                    problems.append(
                        "endpoint_contract parser_supported_endpoints does not match the parser capability map"
                    )
            limitations = endpoint_contract.get("source_coverage_limitations")
            if not isinstance(limitations, dict):
                problems.append("endpoint_contract source_coverage_limitations must be an object")
            elif frame is not None and "endpoint_raw" in frame.columns:
                observed = sorted(set(frame["endpoint_raw"].dropna().astype(str)))
                declared_observed = sorted(
                    map(str, limitations.get("observed_cached_standard_types") or [])
                )
                if observed != declared_observed:
                    problems.append(
                        "endpoint_contract source_coverage_limitations.observed_cached_standard_types "
                        f"{declared_observed!r} != actual endpoint_raw values {observed!r}"
                    )
                if acq_types and not set(observed) <= set(map(str, acq_types)):
                    problems.append(
                        "artifact contains endpoint_raw values outside the declared source acquisition filter: "
                        f"{sorted(set(observed) - set(map(str, acq_types)))[:5]}"
                    )
                not_acquired_raw = limitations.get("not_acquired_in_this_snapshot")
                if not isinstance(not_acquired_raw, list):
                    problems.append(
                        "endpoint_contract source_coverage_limitations.not_acquired_in_this_snapshot must be a list"
                    )
                else:
                    not_acquired = sorted(set(map(str, not_acquired_raw)))
                    expected_not = sorted(set(expected_parser) - set(map(str, acq_types or [])))
                    if not_acquired != expected_not:
                        problems.append(
                            "endpoint_contract source_coverage_limitations.not_acquired_in_this_snapshot "
                            "does not match parser capability minus acquisition filter"
                        )
            classifier_version = endpoint_contract.get("technique_classifier_version")
            legacy_contract = manifest.get("semantic_contract_version") in {"cns-semantics-2.0.0"} and (manifest.get("schema_version") or "") == "cns-candidate-2.0.0"
            if not legacy_contract and classifier_version not in (None, TECHNIQUE_CLASSIFIER_VERSION):
                problems.append("endpoint_contract technique_classifier_version is stale")
            elif legacy_contract and classifier_version in (None, "npn-technique-evidence-1.0.0", "npn-technique-evidence-2.0.0"):
                report.setdefault("legacy_adapters", []).append("technique_classifier_version_legacy_contract_2.0.0")

    # ---- source snapshot cache manifest consistency (when available) -------------
    if manifest is not None:
        snap = manifest.get("source_snapshot") or {}
        cache_manifest_rel = snap.get("cache_manifest")
        if cache_manifest_rel:
            # Resolve relative to repository root: candidate dir is
            # <repo>/data/candidates/<dataset_id>, so parents[3] is repo.
            repo_root = candidate_dir.parents[2] if len(candidate_dir.parents) >= 3 else candidate_dir
            cache_manifest_path = Path(cache_manifest_rel)
            if not cache_manifest_path.is_absolute():
                cache_manifest_path = repo_root / cache_manifest_path
            if cache_manifest_path.exists():
                try:
                    expected_cache = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"cache manifest unreadable: {type(exc).__name__}: {exc}")
                else:
                    declared_hash = snap.get("content_sha256")
                    actual_hash = expected_cache.get("cache_content_sha256")
                    if declared_hash != actual_hash:
                        problems.append(
                            "manifest source_snapshot.content_sha256 disagrees with tracked cache manifest"
                        )
                    if declared_hash and snap.get("cache_id") and snap.get("cache_id") != expected_cache.get("cache_id"):
                        problems.append("manifest source_snapshot.cache_id disagrees with tracked cache manifest")

    report["ok"] = not problems
    return report


def verify_candidate(dataset_id: str, staging_root: Path) -> list[str]:
    """Verify a candidate chain. Returns a list of violations; empty means valid."""
    return verification_report(dataset_id, staging_root)["problems"]

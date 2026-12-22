"""Phase 3.9.3 — Evidence Contract v1 audit over the frozen 20261219 candidate population.

Read-only. Builds one Evidence Contract v1 record per frozen activity payload, attaches the
matching candidate projection row, and reports contract coverage and semantic gaps. Writes only
its JSON output path (which must be a new file).

This is a contract-coverage audit, not a training qualification and not a pharmacological
validation of the source measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence_contract import (  # noqa: E402
    CONTRACT_VERSION,
    build_contract_record,
    canonical_json,
)
from np_core.evidence_contract.adapter import candidate_projection_from_row  # noqa: E402

DEFAULT_CACHE = ROOT / "data" / "cache" / "chembl_activities"
DEFAULT_CANDIDATE = ROOT / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.activities.parquet"
DEFAULT_CANDIDATE_MANIFEST = ROOT / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.manifest.json"
DEFAULT_CACHE_MANIFEST = ROOT / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
DEFAULT_TARGETS = ROOT / "data" / "targets" / "cns_targets.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_target_families(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("targets") if isinstance(data, dict) else data
    out: dict[str, str] = {}
    for row in rows or []:
        chembl_id = row.get("chembl_target_id") or row.get("target_chembl_id")
        family = row.get("family") or row.get("target_family")
        if chembl_id and family:
            out[str(chembl_id)] = str(family)
    return out


def _id(row: dict[str, Any]) -> str:
    return str(row.get("activity_id"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE_MANIFEST)
    parser.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing audit output: {args.output}")
    if not args.cache.is_dir():
        raise SystemExit(f"frozen cache missing: {args.cache}")
    if not args.candidate.exists():
        raise SystemExit(f"candidate missing: {args.candidate}")

    import pandas as pd

    t0 = time.time()
    candidate_sha = _sha256(args.candidate)
    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    if candidate_sha != manifest.get("content_sha256"):
        raise SystemExit("candidate SHA256 does not match its manifest")
    families = _load_target_families(args.targets)
    frame = pd.read_parquet(args.candidate)
    candidate_rows = {str(row["activity_id"]): row for row in frame.to_dict("records")}
    del frame

    files = sorted(args.cache.glob("*.json"))
    if args.limit_files:
        files = files[: args.limit_files]

    status_counts: Counter[str] = Counter()
    normalization_counts: Counter[str] = Counter()
    quarantine_reasons: Counter[str] = Counter()
    endpoint_counts: Counter[str] = Counter()
    semantic_class_counts: Counter[str] = Counter()
    scale_counts: Counter[str] = Counter()
    qualifier_counts: Counter[str] = Counter()
    scope_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    metadata_counts: Counter[str] = Counter()
    abstention_counts: Counter[str] = Counter()
    conflict_counts: Counter[str] = Counter()
    review_flag_counts: Counter[str] = Counter()
    identity_status_counts: Counter[str] = Counter()
    provenance_flags: Counter[str] = Counter()
    duplicate_record_ids: set[str] = set()
    seen_record_ids: set[str] = set()
    duplicate_measurement_ids: set[str] = set()
    seen_measurement_ids: set[str] = set()
    records_total = 0
    records_with_candidate = 0
    records_without_candidate = 0
    records_missing_activity_id = 0
    pa2_count = 0
    pa2_nonexact = 0
    pa2_raw_total = 0
    raw_text_only = 0
    raw_text_only_conflicts = 0
    raw_comment = 0
    raw_comment_conflicts = 0
    multi_fragment = 0
    multi_fragment_conflicts = 0
    upper_endpoint = 0
    upper_endpoint_conflicts = 0
    candidate_missing_ids: set[str] = set()
    raw_ids: set[str] = set()
    error_examples: list[dict[str, Any]] = []

    for file_path in files:
        with file_path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        for activity in payload.get("activities") or []:
            aid = _id(activity)
            if aid in ("", "None"):
                records_missing_activity_id += 1
                continue
            raw_ids.add(aid)
            raw_row = candidate_rows.get(aid)
            if raw_row is None:
                records_without_candidate += 1
                candidate_missing_ids.add(aid)
                row = None
            else:
                records_with_candidate += 1
                row = raw_row
            try:
                rec = build_contract_record(
                    activity,
                    candidate_row=row,
                    target_id=activity.get("target_chembl_id"),
                    target_family=families.get(str(activity.get("target_chembl_id"))),
                    source_file=file_path.name,
                    snapshot_id="chembl-snapshot-20261201T075425Z",
                    cache_content_sha256="2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762",
                    cache_manifest_sha256="9da133e2c7010282d47aea9e5aa959808c23eceee8f574d1bcb0d8dbd726b969",
                    candidate_dataset_id=manifest.get("dataset_id"),
                    candidate_sha256=candidate_sha,
                    candidate_manifest_sha256=_sha256(args.candidate_manifest),
                    candidate_semantic_version=manifest.get("semantic_contract_version"),
                    candidate_transformation_version=manifest.get("transformation_version"),
                )
            except Exception as exc:  # noqa: BLE001
                if len(error_examples) < 20:
                    error_examples.append({"activity_id": aid, "error": f"{type(exc).__name__}: {exc}"})
                continue
            records_total += 1
            if rec.record_id in seen_record_ids:
                duplicate_record_ids.add(rec.record_id)
            seen_record_ids.add(rec.record_id)
            mid = rec.identity_references.measurement.measurement_id
            if mid in seen_measurement_ids:
                duplicate_measurement_ids.add(mid)
            seen_measurement_ids.add(mid)

            status_counts[rec.validation_status] += 1
            norm = rec.normalized_measurement
            normalization_counts[norm.normalization_status.value] += 1
            if norm.quarantine_reason:
                quarantine_reasons[norm.quarantine_reason] += 1
            endpoint_counts[norm.endpoint.value if norm.endpoint else "none"] += 1
            semantic_class_counts[norm.semantic_class.value if norm.semantic_class else "none"] += 1
            scale_counts[norm.scale.value if norm.scale else "none"] += 1
            qualifier_counts[norm.qualifier.value if norm.qualifier else "none"] += 1
            scope_counts[rec.scientific_annotation.mechanism_scope.value] += 1
            modality_counts[rec.scientific_annotation.assay_modality.value] += 1
            metadata_counts[rec.assay_context.metadata_status] += 1
            for a in rec.abstentions:
                abstention_counts[a.code.value] += 1
            for c in rec.conflicts:
                conflict_counts[c.dimension] += 1
            for flag in rec.review_flags:
                review_flag_counts[flag] += 1
            identity_status_counts[rec.identity_references.chemical.status.value] += 1
            for flag in rec.identity_references.chemical.provisional_policy_flags:
                provenance_flags[flag] += 1

            raw = rec.raw_observation.payload
            if str(raw.get("type") or "").strip().lower() == "pa2":
                pa2_raw_total += 1
            if norm.endpoint is not None and norm.endpoint.value == "pa2":
                pa2_count += 1
                if norm.qualifier is not None and norm.qualifier.value != "=":
                    pa2_nonexact += 1
            if (raw.get("standard_text_value") not in (None, "") or raw.get("text_value") not in (None, "")) and raw.get("standard_value") in (None, ""):
                raw_text_only += 1
                if any(c.dimension == "TEXT_FIELD_PROJECTION_LOSS" for c in rec.conflicts):
                    raw_text_only_conflicts += 1
            if raw.get("activity_comment") not in (None, ""):
                raw_comment += 1
                if any(c.dimension == "ACTIVITY_COMMENT_PROJECTION_LOSS" for c in rec.conflicts):
                    raw_comment_conflicts += 1
            smiles = raw.get("canonical_smiles")
            if isinstance(smiles, str) and "." in smiles:
                multi_fragment += 1
                if "B18_MIXTURE_POLICY_G08_PROVISIONAL" in rec.review_flags:
                    multi_fragment_conflicts += 1
            if row is not None and str(row.get("endpoint") or "") in ("Ki", "Kd", "IC50", "EC50"):
                upper_endpoint += 1
                if any(c.dimension == "ENDPOINT_VOCABULARY" for c in rec.conflicts):
                    upper_endpoint_conflicts += 1

    candidate_ids = set(candidate_rows)
    result = {
        "audit_version": "npn-evidence-contract-audit-1.0.0",
        "contract_version": CONTRACT_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t0, 2),
        "scope": {
            "cache_dir": str(args.cache),
            "cache_files_scanned": len(files),
            "cache_manifest_sha256": _sha256(args.cache_manifest) if args.cache_manifest.exists() else None,
            "candidate_path": str(args.candidate),
            "candidate_sha256": candidate_sha,
            "candidate_manifest_sha256": _sha256(args.candidate_manifest),
            "candidate_dataset_id": manifest.get("dataset_id"),
            "candidate_status": manifest.get("dataset_status"),
            "candidate_semantic_version": manifest.get("semantic_contract_version"),
            "candidate_transformation_version": manifest.get("transformation_version"),
            "population_statement": (
                "All frozen cache activities in the scanned files, joined one-to-one to the "
                "frozen 20261219 candidate by activity_id; contract records built read-only."
            ),
        },
        "coverage": {
            "source_records_seen": len(raw_ids) + records_missing_activity_id,
            "records_total": records_total,
            "records_with_candidate_row": records_with_candidate,
            "records_without_candidate_row": records_without_candidate,
            "candidate_rows": len(candidate_ids),
            "raw_ids_absent_from_candidate": len(raw_ids - candidate_ids),
            "candidate_ids_absent_from_raw": len(candidate_ids - raw_ids),
            "records_missing_activity_id": records_missing_activity_id,
            "duplicate_record_ids": len(duplicate_record_ids),
            "duplicate_measurement_ids": len(duplicate_measurement_ids),
            "build_error_count": len(error_examples),
            "build_error_examples": error_examples,
        },
        "validation_status_counts": dict(sorted(status_counts.items())),
        "normalization_status_counts": dict(sorted(normalization_counts.items())),
        "quarantine_reason_counts": dict(sorted(quarantine_reasons.items())),
        "endpoint_counts": dict(sorted(endpoint_counts.items())),
        "semantic_class_counts": dict(sorted(semantic_class_counts.items())),
        "scale_counts": dict(sorted(scale_counts.items())),
        "qualifier_counts": dict(sorted(qualifier_counts.items())),
        "mechanism_scope_counts": dict(sorted(scope_counts.items())),
        "assay_modality_counts": dict(sorted(modality_counts.items())),
        "assay_metadata_status_counts": dict(sorted(metadata_counts.items())),
        "abstention_counts": dict(sorted(abstention_counts.items())),
        "conflict_counts": dict(sorted(conflict_counts.items())),
        "review_flag_counts": dict(sorted(review_flag_counts.items())),
        "identity_status_counts": dict(sorted(identity_status_counts.items())),
        "provisional_identity_policy_counts": dict(sorted(provenance_flags.items())),
        "special_checks": {
            "pa2_raw_type_records": pa2_raw_total,
            "pa2_contract_records": pa2_count,
            "pa2_non_exact_relation_records": pa2_nonexact,
            "raw_text_only_records": raw_text_only,
            "raw_text_only_with_preserved_conflict": raw_text_only_conflicts,
            "raw_activity_comment_records": raw_comment,
            "raw_activity_comment_with_preserved_conflict": raw_comment_conflicts,
            "raw_multi_fragment_records": multi_fragment,
            "raw_multi_fragment_with_g08_flag": multi_fragment_conflicts,
            "raw_uppercase_endpoint_records": upper_endpoint,
            "raw_uppercase_endpoint_with_endpoint_conflict": upper_endpoint_conflicts,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("coverage", "validation_status_counts", "normalization_status_counts", "endpoint_counts", "abstention_counts", "conflict_counts", "special_checks")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

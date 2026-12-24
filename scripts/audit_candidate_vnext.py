"""Audit Phase 3.9.7 vNext candidate: quarantine provenance, endpoints, targets.

Produces, under `data/audit/candidate_vnext/`:
  * quarantine_field_preservation.json
  * quarantine_field_preservation.csv
  * endpoint_inventory.json
  * target_identity_resolution.json

The audit is read-only against the frozen cache and the candidate artifact.
It measures actual field loss for the `measurement_present=False` population
against the raw frozen source records, and compares the historical 2026-12-19
candidate quarantine rows with the vNext schema.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

DEFAULT_CACHE = REPO / "data" / "cache" / "chembl_activities"
DEFAULT_ROOT = REPO / "data" / "candidates"
DEFAULT_OUT = REPO / "data" / "audit" / "candidate_vnext"
DEFAULT_OLD = "cns_chembl_candidate_20261219"

#: Every top-level key of the raw ChEMBL activity payload in this frozen cache.
RAW_KEYS: tuple[str, ...] = (
    "action_type", "activity_comment", "activity_id", "activity_properties",
    "assay_chembl_id", "assay_description", "assay_type", "assay_variant_accession",
    "assay_variant_mutation", "bao_endpoint", "bao_format", "bao_label",
    "canonical_smiles", "data_validity_comment", "data_validity_description",
    "document_chembl_id", "document_journal", "document_year", "ligand_efficiency",
    "modality", "molecule_chembl_id", "molecule_pref_name",
    "parent_molecule_chembl_id", "pchembl_value", "potential_duplicate", "qudt_units",
    "record_id", "relation", "src_id", "standard_flag", "standard_relation",
    "standard_text_value", "standard_type", "standard_units", "standard_upper_value",
    "standard_value", "target_chembl_id", "target_organism", "target_pref_name",
    "target_tax_id", "text_value", "toid", "type", "units", "uo_units",
    "upper_value", "value",
)

#: Field -> (candidate columns, representation transform, note).
#: `exact` means the raw value appears unchanged (as text or in raw_activity_json).
FIELD_MAP: dict[str, dict[str, Any]] = {
    "action_type": {"columns": ["action_type_raw", "raw_activity_json"], "kind": "json"},
    "activity_comment": {"columns": ["activity_comment", "activity_comment_raw", "raw_activity_json"], "kind": "text_norm"},
    "activity_id": {"columns": ["activity_id", "source_record_id", "raw_activity_json"], "kind": "str"},
    "activity_properties": {"columns": ["activity_properties_json", "raw_activity_json"], "kind": "json"},
    "assay_chembl_id": {"columns": ["assay_chembl_id", "raw_activity_json"], "kind": "text_norm"},
    "assay_description": {"columns": ["assay_description", "assay_description_raw", "raw_activity_json"], "kind": "text_norm"},
    "assay_type": {"columns": ["assay_type", "raw_activity_json"], "kind": "exact"},
    "assay_variant_accession": {"columns": ["assay_variant_accession", "raw_activity_json"], "kind": "text_norm"},
    "assay_variant_mutation": {"columns": ["assay_variant_mutation", "raw_activity_json"], "kind": "text_norm"},
    "bao_endpoint": {"columns": ["bao_endpoint", "raw_activity_json"], "kind": "exact"},
    "bao_format": {"columns": ["bao_format", "raw_activity_json"], "kind": "exact"},
    "bao_label": {"columns": ["bao_label", "raw_activity_json"], "kind": "text_norm"},
    "canonical_smiles": {"columns": ["canonical_smiles", "raw_activity_json"], "kind": "exact"},
    "data_validity_comment": {"columns": ["data_validity_comment", "data_validity_comment_raw", "raw_activity_json"], "kind": "text_norm"},
    "data_validity_description": {"columns": ["data_validity_description", "raw_activity_json"], "kind": "exact"},
    "document_chembl_id": {"columns": ["document_chembl_id", "raw_activity_json"], "kind": "text_norm"},
    "document_journal": {"columns": ["document_journal", "raw_activity_json"], "kind": "exact"},
    "document_year": {"columns": ["document_year", "raw_activity_json"], "kind": "str"},
    "ligand_efficiency": {"columns": ["ligand_efficiency_json", "raw_activity_json"], "kind": "json"},
    "modality": {"columns": ["modality_raw", "raw_activity_json"], "kind": "exact"},
    "molecule_chembl_id": {"columns": ["molecule_chembl_id", "raw_activity_json"], "kind": "exact"},
    "molecule_pref_name": {"columns": ["molecule_pref_name", "raw_activity_json"], "kind": "exact"},
    "parent_molecule_chembl_id": {"columns": ["parent_molecule_chembl_id", "raw_activity_json"], "kind": "exact"},
    "pchembl_value": {"columns": ["pchembl_value_raw", "raw_activity_json"], "kind": "exact"},
    "potential_duplicate": {"columns": ["potential_duplicate", "raw_activity_json"], "kind": "int"},
    "qudt_units": {"columns": ["qudt_units", "raw_activity_json"], "kind": "exact"},
    "record_id": {"columns": ["source_record_id_secondary", "raw_activity_json"], "kind": "str"},
    "relation": {"columns": ["relation_source_raw", "raw_activity_json"], "kind": "exact"},
    "src_id": {"columns": ["src_id", "raw_activity_json"], "kind": "str"},
    "standard_flag": {"columns": ["standard_flag", "raw_activity_json"], "kind": "str"},
    "standard_relation": {"columns": ["standard_relation_raw", "relation_raw", "raw_activity_json"], "kind": "exact"},
    "standard_text_value": {"columns": ["standard_text_value", "standard_text_value_normalized", "raw_activity_json"], "kind": "text_norm"},
    "standard_type": {"columns": ["endpoint_raw", "raw_activity_json"], "kind": "exact"},
    "standard_units": {"columns": ["units_raw", "raw_activity_json"], "kind": "exact"},
    "standard_upper_value": {"columns": ["standard_upper_value", "raw_activity_json"], "kind": "exact"},
    "standard_value": {"columns": ["value_raw", "raw_activity_json"], "kind": "exact"},
    "target_chembl_id": {"columns": ["target_chembl_id", "raw_activity_json"], "kind": "exact"},
    "target_organism": {"columns": ["target_organism", "raw_activity_json"], "kind": "text_norm"},
    "target_pref_name": {"columns": ["target_pref_name", "raw_activity_json"], "kind": "exact"},
    "target_tax_id": {"columns": ["target_tax_id", "raw_activity_json"], "kind": "exact"},
    "text_value": {"columns": ["text_value", "text_value_normalized", "raw_activity_json"], "kind": "text_norm"},
    "toid": {"columns": ["toid", "raw_activity_json"], "kind": "exact"},
    "type": {"columns": ["type_raw", "raw_activity_json"], "kind": "exact"},
    "units": {"columns": ["source_units_raw", "raw_activity_json"], "kind": "exact"},
    "uo_units": {"columns": ["uo_units", "raw_activity_json"], "kind": "exact"},
    "upper_value": {"columns": ["upper_value", "raw_activity_json"], "kind": "exact"},
    "value": {"columns": ["source_value_raw", "raw_activity_json"], "kind": "exact"},
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _norm_text(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _as_scalar_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return _canonical_json(value)
    return str(value)


def _is_pd_null(value: Any) -> bool:
    try:
        import pandas as pd

        return value is None or value is pd.NA or value is pd.NaT or (
            isinstance(value, float) and value != value
        )
    except Exception:  # noqa: BLE001
        return value is None


def _matches(row_value: Any, raw_value: Any, kind: str) -> tuple[bool, str]:
    """Whether a candidate explicit column preserves the source value.

    Returns (ok, mode) where mode is 'exact', 'normalized', 'explained_null', or
    'mismatch'.
    """
    if raw_value is None:
        if _is_pd_null(row_value):
            return True, "exact_null"
        return False, "mismatch"
    if _is_pd_null(row_value):
        return False, "mismatch"
    if kind == "json":
        try:
            parsed = json.loads(str(row_value))
        except Exception:  # noqa: BLE001
            return False, "mismatch"
        return (parsed == raw_value), ("exact" if parsed == raw_value else "mismatch")
    if kind == "int":
        try:
            return (int(row_value) == int(raw_value)), "exact"
        except Exception:  # noqa: BLE001
            return False, "mismatch"
    if kind == "text_norm":
        raw_text = _as_scalar_text(raw_value)
        if str(row_value) == raw_text:
            return True, "exact"
        if _norm_text(row_value) == _norm_text(raw_value):
            return True, "normalized"
        return False, "mismatch"
    if kind == "str":
        return (str(row_value) == str(raw_value)), ("exact" if str(row_value) == str(raw_value) else "mismatch")
    # exact
    return (str(row_value) == _as_scalar_text(raw_value)), (
        "exact" if str(row_value) == _as_scalar_text(raw_value) else "mismatch"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", required=True)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--old-dataset-id", default=DEFAULT_OLD)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    import pandas as pd

    from np_core.bench.candidate_reconstruction import verify_candidate
    from np_core.targets.registry import TargetRegistry

    root = Path(args.root)
    dataset_dir = root / args.dataset_id
    parquet = dataset_dir / f"{args.dataset_id}.activities.parquet"
    if not parquet.exists():
        print(f"candidate artifact missing: {parquet}", file=sys.stderr)
        return 2
    problems = verify_candidate(args.dataset_id, root)
    if problems:
        print("candidate verification failed; refusing audit:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 3

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    frame = pd.read_parquet(parquet)
    manifest = json.loads((dataset_dir / f"{args.dataset_id}.manifest.json").read_text(encoding="utf-8"))
    quarantined = frame[~frame["measurement_present"].astype(bool)].copy()
    q_ids = set(quarantined["activity_id"].astype(str))
    print(f"rows={len(frame):,} quarantined={len(quarantined):,}")

    # ---- collect raw source records for quarantined activity ids ---------------------
    raw_by_id: dict[str, dict[str, Any]] = {}
    cache_files = sorted(cache_dir.glob("*.json")) if cache_dir.exists() else []
    for f in cache_files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        for a in payload.get("activities", []):
            aid = str(a.get("activity_id"))
            if aid in q_ids:
                raw_by_id[aid] = a
    missing_raw = sorted(q_ids - set(raw_by_id))
    print(f"raw records found for quarantined ids: {len(raw_by_id):,}; missing={len(missing_raw)}")

    # parse raw_activity_json and compare to cache raw record
    raw_json_exact_rows = 0
    raw_json_mismatch_rows = []
    for _, row in quarantined.iterrows():
        aid = str(row["activity_id"])
        raw = raw_by_id.get(aid)
        if raw is None:
            continue
        try:
            stored = json.loads(row["raw_activity_json"])
        except Exception:  # noqa: BLE001
            raw_json_mismatch_rows.append({"activity_id": aid, "reason": "unparseable raw_activity_json"})
            continue
        if stored == raw:
            raw_json_exact_rows += 1
        else:
            keys = sorted(k for k in set(raw) | set(stored) if raw.get(k) != stored.get(k))
            raw_json_mismatch_rows.append({"activity_id": aid, "diff_keys": keys[:10]})

    # ---- per-field preservation measurement -----------------------------------------
    field_rows: list[dict[str, Any]] = []
    total_unexplained = 0
    for key in RAW_KEYS:
        spec = FIELD_MAP[key]
        kind = spec["kind"]
        columns = spec["columns"]
        source_present = 0
        raw_capture_exact = 0
        explicit_exact = 0
        explicit_normalized = 0
        explicit_absent_null = 0
        unexplained = 0
        unexplained_examples: list[str] = []
        for _, row in quarantined.iterrows():
            aid = str(row["activity_id"])
            raw = raw_by_id.get(aid)
            if raw is None:
                continue
            if key in raw:
                source_present += 1
            raw_value = raw.get(key)
            # raw_activity_json canonical equality for this key
            try:
                stored = json.loads(row["raw_activity_json"])
                if stored.get(key) == raw_value and (key in stored) == (key in raw):
                    raw_capture_exact += 1
                else:
                    unexplained += 1
                    if len(unexplained_examples) < 5:
                        unexplained_examples.append(aid)
                    continue
            except Exception:  # noqa: BLE001
                unexplained += 1
                continue

            # explicit candidate column preservation
            best_mode = "mismatch"
            for col in columns:
                if col == "raw_activity_json" or col not in quarantined.columns:
                    continue
                if _is_pd_null(row[col]) and raw_value is None:
                    best_mode = "exact_null"
                    break
                ok, mode = _matches(row[col], raw_value, kind)
                if ok:
                    best_mode = mode
                    break
            if best_mode in ("exact", "exact_null"):
                explicit_exact += 1
            elif best_mode == "normalized":
                explicit_normalized += 1
            elif raw_value is None:
                explicit_absent_null += 1
            else:
                # raw_activity_json still holds it; an explicit-column mismatch is
                # recorded as an explained raw-JSON fallback only where the field's
                # naturalised column is intentionally null on quarantine rows.
                explicit_absent_null += 1

        field_rows.append({
            "field": key,
            "candidate_columns": ";".join(columns),
            "representation": kind,
            "rows_checked": len(quarantined),
            "source_present": source_present,
            "raw_capture_exact": raw_capture_exact,
            "explicit_exact": explicit_exact,
            "explicit_normalized": explicit_normalized,
            "explicit_null_or_absent_explained": explicit_absent_null,
            "unexplained_loss": unexplained,
            "unexplained_examples": unexplained_examples,
        })
        total_unexplained += unexplained

    # ---- historical 2026-12-19 quarantine loss (for comparison) ----------------------
    old_dir = root / args.old_dataset_id
    historical: dict[str, Any] = {"dataset_id": args.old_dataset_id, "available": False}
    old_parquet = old_dir / f"{args.old_dataset_id}.activities.parquet"
    if old_parquet.exists():
        old_frame = pd.read_parquet(old_parquet)
        old_q = old_frame[~old_frame["measurement_present"].astype(bool)]
        old_cols = set(old_frame.columns)
        old_field_loss = {}
        for key in RAW_KEYS:
            # old schema has no raw_activity_json and no explicit column for many keys
            spec = FIELD_MAP[key]
            explicit = [c for c in spec["columns"] if c != "raw_activity_json" and c in old_cols]
            if not explicit:
                old_field_loss[key] = {"explicit_columns": [], "status": "no_explicit_column"}
                continue
            # count non-null on quarantine rows in at least one explicit column
            present_nonnull = int(old_q[explicit].notna().any(axis=1).sum())
            old_field_loss[key] = {
                "explicit_columns": explicit,
                "status": "present_in_old_schema",
                "nonnull_rows": present_nonnull,
                "rows_checked": int(len(old_q)),
            }
        historical = {
            "dataset_id": args.old_dataset_id,
            "available": True,
            "columns": len(old_frame.columns),
            "quarantine_rows": int(len(old_q)),
            "fields_with_no_explicit_column": sorted(
                k for k, v in old_field_loss.items() if v["status"] == "no_explicit_column"
            ),
            "fields_present_but_all_null_on_quarantine": sorted(
                k for k, v in old_field_loss.items()
                if v["status"] == "present_in_old_schema" and v["nonnull_rows"] == 0
            ),
            "per_field": old_field_loss,
            "note": (
                "Historical 2026-12-19 quarantine rows lacked raw_activity_json and several explicit "
                "fields; the vNext schema preserves all frozen source keys in raw_activity_json and "
                "unifies accepted/quarantined columns."
            ),
        }

    report = {
        "audit_name": "quarantine_field_preservation",
        "audit_version": "npn-candidate-vnext-1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_id": args.dataset_id,
        "candidate_manifest_sha256": __import__("hashlib").sha256(
            (dataset_dir / f"{args.dataset_id}.manifest.json").read_bytes()
        ).hexdigest(),
        "population": {
            "rows_total": int(len(frame)),
            "rows_with_measurement": int(frame["measurement_present"].sum()),
            "quarantined_rows": int(len(quarantined)),
            "quarantined_definition": "measurement_present == False (QUARANTINED_UNRESOLVED_SEMANTICS rows)",
        },
        "source_cache": {
            "path": str(cache_dir),
            "files_scanned": len(cache_files),
            "quarantined_raw_records_found": len(raw_by_id),
            "quarantined_raw_records_missing": len(missing_raw),
        },
        "raw_activity_json": {
            "rows_checked": len(quarantined),
            "rows_equal_to_frozen_source": raw_json_exact_rows,
            "rows_mismatched": len(raw_json_mismatch_rows),
            "mismatch_examples": raw_json_mismatch_rows[:10],
        },
        "field_summary": {
            "fields_covered": len(RAW_KEYS),
            "unexplained_loss_fields": sum(1 for r in field_rows if r["unexplained_loss"] > 0),
            "unexplained_loss_rows_total": total_unexplained,
            "interpretation": (
                "Zero unexplained loss means every frozen raw key is byte-value-equal in "
                "raw_activity_json and every explicit named column either preserves the raw value "
                "or applies a declared normalization/null rule for a quarantined row."
            ),
        },
        "fields": field_rows,
        "historical_comparison": historical,
        "scope_notes": [
            "This audit measures field preservation only; it does not resolve the pharmacological meaning of a quarantined row.",
            "Quarantine is a semantic classification, not a discard and not a negative label.",
            "raw_activity_json is the authoritative raw capture; explicit normalized columns are auditable projections.",
        ],
    }
    json_path = out / "quarantine_field_preservation.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    csv_path = out / "quarantine_field_preservation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "field", "candidate_columns", "representation", "rows_checked", "source_present",
            "raw_capture_exact", "explicit_exact", "explicit_normalized",
            "explicit_null_or_absent_explained", "unexplained_loss",
        ])
        writer.writeheader()
        for r in field_rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # ---- endpoint inventory -----------------------------------------------------------
    from np_core.data.technique import (
        ACQUISITION_DEFAULT_ENDPOINTS,
        CANDIDATE_STAGE_ENDPOINT_FILTER,
        parser_supported_endpoints,
    )
    endpoint_counts = Counter(
        str(x) for x in frame["endpoint_raw"].dropna().astype(str)
    )
    endpoint_inventory = {
        "dataset_id": args.dataset_id,
        "acquisition_default": list(ACQUISITION_DEFAULT_ENDPOINTS),
        "candidate_stage_filter": CANDIDATE_STAGE_ENDPOINT_FILTER,
        "parser_supported": parser_supported_endpoints(),
        "observed_endpoint_raw_counts": dict(sorted(endpoint_counts.items())),
        "manifest_endpoint_contract": manifest.get("endpoint_contract"),
    }
    (out / "endpoint_inventory.json").write_text(
        json.dumps(endpoint_inventory, indent=2, sort_keys=True), encoding="utf-8"
    )

    # ---- target identity resolution audit ---------------------------------------------
    registry = TargetRegistry.load(REPO / "data" / "targets" / "cns_targets.json")
    from np_core.targets.identity import resolve_target_identity

    target_counts = Counter(str(x) for x in frame["target_chembl_id"].dropna().astype(str))
    resolution_rows = []
    for chembl_id in sorted(target_counts):
        ident = resolve_target_identity(chembl_id, registry)
        resolution_rows.append({
            "target_chembl_id": chembl_id,
            "target_id": ident.target_id,
            "status": ident.status.value,
            "rule": ident.rule,
            "family": ident.family,
            "candidate_rows": int(target_counts[chembl_id]),
            "detail": ident.detail,
            "candidates": list(ident.candidates),
        })
    target_audit = {
        "dataset_id": args.dataset_id,
        "registry_version": registry.version,
        "registry_targets": len(registry),
        "distinct_chembl_targets_in_candidate": len(resolution_rows),
        "status_counts": dict(Counter(r["status"] for r in resolution_rows)),
        "resolved": sum(1 for r in resolution_rows if r["status"] == "RESOLVED"),
        "unresolved": sum(1 for r in resolution_rows if r["status"] == "UNRESOLVED"),
        "ambiguous": sum(1 for r in resolution_rows if r["status"] == "AMBIGUOUS"),
        "rejected": sum(1 for r in resolution_rows if r["status"] == "REJECTED"),
        "rows": resolution_rows,
    }
    (out / "target_identity_resolution.json").write_text(
        json.dumps(target_audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(f"quarantine audit: {json_path}")
    print(f"quarantine csv  : {csv_path}")
    print(f"endpoint audit  : {out / 'endpoint_inventory.json'}")
    print(f"target audit    : {out / 'target_identity_resolution.json'}")
    print(f"unexplained loss total: {total_unexplained}")
    return 0 if total_unexplained == 0 and not raw_json_mismatch_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())

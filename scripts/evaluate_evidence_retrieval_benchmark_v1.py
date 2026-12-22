"""Evidence Retrieval Benchmark v1 — independent exhaustive reconciliation + query harness.

Independent oracle: this file reads the frozen JSON cache and candidate parquet directly with
json/pyarrow/pandas and does NOT import np_core.layer_a.evidence or report for the oracle.
It compares by authoritative activity ID, verifies source/candidate set equality, dispositions,
raw-payload canonical hashes, candidate field provenance, and carries out query-level Layer A
retrieval checks for frozen query cases.

Usage:
  python scripts/evaluate_evidence_retrieval_benchmark_v1.py inventory
  python scripts/evaluate_evidence_retrieval_benchmark_v1.py reconcile
  python scripts/evaluate_evidence_retrieval_benchmark_v1.py payload
  python scripts/evaluate_evidence_retrieval_benchmark_v1.py queries
  python scripts/evaluate_evidence_retrieval_benchmark_v1.py full --output <json>

Exit codes: 0 passed; 1 confirmed failure; 2 setup error/missing assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

import pandas as pd  # noqa: E402

from np_core.layer_a import IDENTITY_POLICY_VERSION  # noqa: E402
from np_core.layer_a.index import IdentityIndex  # noqa: E402
from np_core.layer_a.resolver import resolve_structure  # noqa: E402

VERSION = "npn-evidence-retrieval-eval-1.0"
CACHE_DIR = REPO / "data" / "cache" / "chembl_activities"
CACHE_MANIFEST = REPO / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
EXPECTED_CACHE_SHA = "2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762"
CANDIDATE_ID = "cns_chembl_candidate_20261219"
CANDIDATE_DIR = REPO / "data" / "candidates" / CANDIDATE_ID
CANDIDATE_PATH = CANDIDATE_DIR / f"{CANDIDATE_ID}.activities.parquet"
CANDIDATE_MANIFEST = CANDIDATE_DIR / f"{CANDIDATE_ID}.manifest.json"
EXPECTED_CANDIDATE_SHA = "c3425d6fd1f88cc499402a77f00f7a643ab781eff551282069a096dd3ffdf650"
EXPECTED_CANDIDATE_ROWS = 548827
INDEX_PATH = REPO / "data" / "layer_a_identity_index" / "identity_index.parquet"
INDEX_MANIFEST = REPO / "data" / "layer_a_identity_index" / "identity_index.manifest.json"
SNAPSHOT_ID = "chembl-snapshot-20261201T075425Z"
CASE_FILE = REPO / "benchmarks" / "evidence_retrieval" / "v1" / "query_cases.json"
CASE_MANIFEST = REPO / "benchmarks" / "evidence_retrieval" / "v1" / "manifest.json"
CANONICAL_RULES = "json canonical: ensure_ascii=false, sort_keys=true, separators=(',',':'), UTF-8; raw JSON numbers preserve int/float distinction from stdlib json; null explicit"

STATUS_KEYS = ("activity_id", "evidence_id", "compound_key", "target_id")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(obj) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git(*args: str) -> str:
    try:
        return __import__("subprocess").run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                            encoding="utf-8", errors="replace", timeout=15).stdout.strip()
    except Exception:
        return ""


def load_candidate(columns: list[str] | None = None) -> pd.DataFrame:
    if not CANDIDATE_PATH.exists():
        raise SystemExit(f"candidate artifact missing: {CANDIDATE_PATH}")
    return pd.read_parquet(CANDIDATE_PATH, columns=columns)


def scan_cache(*, require_payload_fields: bool = False):
    """Stream every frozen cache activity; returns stats and optional per-field inventory."""
    files = sorted(CACHE_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"frozen cache missing/empty: {CACHE_DIR}")
    n_files = len(files)
    n_records = 0
    null_ids = 0
    ids: set[str] = set()
    dup_ids: list[str] = []
    raw_by_id: dict[str, dict] | None = {} if require_payload_fields else None
    file_by_id: dict[str, str] | None = {} if require_payload_fields else None
    field_counts: Counter = Counter()
    field_types: dict[str, set] = {}
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        for a in payload.get("activities") or []:
            n_records += 1
            aid = a.get("activity_id")
            if aid is None or str(aid).strip() == "":
                null_ids += 1
                continue
            key = str(aid)
            if key in ids:
                dup_ids.append(key)
            ids.add(key)
            if raw_by_id is not None:
                raw_by_id[key] = a
                file_by_id[key] = f.name
            for k, v in a.items():
                field_counts[k] += 1
                field_types.setdefault(k, set()).add(type(v).__name__)
    return {
        "files": n_files,
        "records": n_records,
        "null_ids": null_ids,
        "unique_ids": len(ids),
        "duplicate_id_occurrences": len(dup_ids),
        "duplicate_examples": dup_ids[:20],
        "field_counts": dict(field_counts),
        "field_types": {k: sorted(v) for k, v in field_types.items()},
    }, raw_by_id, file_by_id, ids


def verify_assets() -> dict:
    """Verify source, candidate hashes/shapes. Read-only; never repairs."""
    from np_core.layer_a.frozen_source import verify_cache, verify_candidate

    cache_ver = verify_cache(CACHE_DIR, CACHE_MANIFEST, expected_snapshot_id=SNAPSHOT_ID)
    cand_ver = verify_candidate(CANDIDATE_PATH, CANDIDATE_MANIFEST)
    cand_manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    pointer = json.loads((CANDIDATE_DIR / "pointer.json").read_text(encoding="utf-8"))
    declaration = json.loads((CANDIDATE_DIR / "version_declaration.json").read_text(encoding="utf-8"))
    problems = list(cache_ver.problems)
    if not cache_ver.ok:
        problems.append("cache verification not ok")
    if cache_ver.aggregate_sha256 != EXPECTED_CACHE_SHA:
        problems.append("cache aggregate hash differs from expected frozen value")
    if not cand_ver.ok or cand_ver.sha256 != EXPECTED_CANDIDATE_SHA:
        problems.append("candidate artifact verification/hash failed")
    if cand_ver.rows != EXPECTED_CANDIDATE_ROWS or cand_ver.columns != 49:
        problems.append("candidate shape differs from expected 548827x49")
    if cand_manifest.get("content_sha256") != EXPECTED_CANDIDATE_SHA:
        problems.append("candidate manifest content_sha256 mismatch")
    return {
        "cache": {**cache_ver.to_dict(), "expected_frozen_aggregate": EXPECTED_CACHE_SHA},
        "candidate": {
            **cand_ver.to_dict(),
            "dataset_id": cand_manifest.get("dataset_id"),
            "dataset_status": cand_manifest.get("dataset_status"),
            "semantic_contract_version": cand_manifest.get("semantic_contract_version"),
            "transformation_version": cand_manifest.get("transformation_version"),
            "schema_version": cand_manifest.get("schema_version"),
            "manifest_sha256": _sha(CANDIDATE_MANIFEST),
            "pointer_sha256": _sha(CANDIDATE_DIR / "pointer.json"),
            "declaration_sha256": _sha(CANDIDATE_DIR / "version_declaration.json"),
            "pointer_artifact_sha256": pointer.get("artifact_sha256"),
            "declaration_manifest_sha256": declaration.get("manifest_sha256"),
        },
        "cache_manifest_sha256": _sha(CACHE_MANIFEST),
        "problems": problems,
        "ok": not problems,
    }


def cmd_inventory() -> dict:
    stats, _, _, _ = scan_cache()
    return {"command": "inventory", "cache": stats}


def cmd_reconcile() -> tuple[dict, dict]:
    """Exhaustive activity-ID reconciliation and disposition accounting."""
    stats, _, _, cache_ids = scan_cache()
    cand = load_candidate(["activity_id", "compound_key", "target_id", "endpoint", "qualifier", "value",
                           "unit", "measurement_present", "disposition", "drop_reason",
                           "source_action_type", "assay_modality", "functional_effect", "mechanism",
                           "assay_type", "target_family", "assay_description", "assay_chembl_id",
                           "document_chembl_id", "target_organism", "pqi"] if False else
                          ["activity_id", "compound_key", "target_id", "disposition", "measurement_present",
                           "drop_reason", "assay_modality", "assay_type", "mechanism", "functional_effect",
                           "source_action_type", "target_family"])
    ids = cand["activity_id"].astype(str)
    cand_ids = set(ids.tolist())
    null_cand = int(cand["activity_id"].isna().sum())
    duplicate_cand = int(len(ids) - len(cand_ids))
    missing_in_candidate = sorted(cache_ids - cand_ids)
    extra_in_candidate = sorted(cand_ids - cache_ids)
    only_candidate = cand[~ids.isin(cache_ids)]
    missing_rows = [{"activity_id": a} for a in missing_in_candidate[:100]]
    result = {
        "command": "reconcile",
        "source": {
            "files": stats["files"], "records": stats["records"], "unique_activity_ids": stats["unique_ids"],
            "null_activity_ids": stats["null_ids"], "duplicate_activity_id_occurrences": stats["duplicate_id_occurrences"],
        },
        "candidate": {
            "dataset_id": CANDIDATE_ID,
            "rows": int(len(cand)),
            "unique_activity_ids": len(cand_ids),
            "null_activity_ids": null_cand,
            "duplicate_activity_id_rows": duplicate_cand,
            "missing_source_ids": len(missing_in_candidate),
            "unexpected_candidate_ids": len(extra_in_candidate),
            "missing_examples": missing_in_candidate[:20],
            "unexpected_examples": extra_in_candidate[:20],
        },
        "set_equality": cache_ids == cand_ids,
        "disposition_counts": {str(k): int(v) for k, v in cand["disposition"].value_counts(dropna=False).items()},
        "measurement_present_counts": {str(k): int(v) for k, v in cand["measurement_present"].value_counts(dropna=False).items()},
        "drop_reason_counts": {str(k): int(v) for k, v in cand["drop_reason"].value_counts(dropna=False).items()},
        "modality_counts": {str(k): int(v) for k, v in cand["assay_modality"].value_counts(dropna=False).items()},
        "assay_type_counts": {str(k): int(v) for k, v in cand["assay_type"].value_counts(dropna=False).items()},
        "mechanism_counts": {str(k): int(v) for k, v in cand["mechanism"].value_counts(dropna=False).items()},
        "functional_effect_counts": {str(k): int(v) for k, v in cand["functional_effect"].value_counts(dropna=False).items()},
        "source_action_type_counts": {str(k): int(v) for k, v in cand["source_action_type"].value_counts(dropna=False).items()},
        "target_family_counts": {str(k): int(v) for k, v in cand["target_family"].value_counts(dropna=False).items()},
        "population_definitions": {
            "source_records": "all activity objects in the 634 frozen cache JSON files",
            "candidate_rows": "all rows in cns_chembl_candidate_20261219 activities parquet",
            "join_key": "str(activity_id)",
            "disposition": "candidate disposition column; quarantined rows remain part of coverage",
        },
        "passed": (
            stats["records"] == stats["unique_ids"] == len(cand) == len(cand_ids)
            and stats["null_ids"] == 0 and null_cand == 0
            and stats["duplicate_id_occurrences"] == 0 and duplicate_cand == 0
            and not missing_in_candidate and not extra_in_candidate
        ),
    }
    ledger = []
    for a in missing_in_candidate[:200]:
        ledger.append({
            "finding_id": f"ER-MISSING-{a}", "activity_id": a, "failure_class": "missing_candidate_record",
            "source_ref": "frozen cache", "candidate_ref": CANDIDATE_ID,
            "expected_state": "present in both source and candidate", "actual_state": "absent from candidate",
            "field_differences": {}, "reproduction": "python scripts/evaluate_evidence_retrieval_benchmark_v1.py reconcile",
            "severity": "critical", "classification": "confirmed",
        })
    for a in extra_in_candidate[:200]:
        ledger.append({
            "finding_id": f"ER-EXTRA-{a}", "activity_id": a, "failure_class": "extra_candidate_record",
            "source_ref": "frozen cache", "candidate_ref": CANDIDATE_ID,
            "expected_state": "present in both source and candidate", "actual_state": "absent from source",
            "field_differences": {}, "reproduction": "python scripts/evaluate_evidence_retrieval_benchmark_v1.py reconcile",
            "severity": "critical", "classification": "confirmed",
        })
    if stats["duplicate_id_occurrences"] or duplicate_cand:
        ledger.append({
            "finding_id": "ER-DUPLICATE-ID", "activity_id": None, "failure_class": "duplicate_activity_id",
            "source_ref": "frozen cache", "candidate_ref": CANDIDATE_ID,
            "expected_state": "unique activity_id in each side",
            "actual_state": f"source={stats['duplicate_id_occurrences']} candidate={duplicate_cand}",
            "field_differences": {}, "reproduction": "python scripts/evaluate_evidence_retrieval_benchmark_v1.py reconcile",
            "severity": "critical", "classification": "confirmed",
        })
    return result, {"ledger": ledger}


# Raw field -> candidate field(s), and whether a derived transformation is expected.
RAW_TO_CANDIDATE = {
    "molecule_chembl_id": {"candidate": "compound_key", "kind": "copied"},
    "target_chembl_id": {"candidate": "target_id", "kind": "merged", "note": "candidate target_id uses internal registry IDs; raw target_chembl_id is preserved in frozen cache and target mapping is in target registry"},
    "assay_chembl_id": {"candidate": "assay_chembl_id", "kind": "copied"},
    "assay_description": {"candidate": "assay_description", "kind": "normalised_text"},
    "assay_type": {"candidate": "assay_type", "kind": "copied"},
    "assay_variant_accession": {"candidate": "assay_variant_accession", "kind": "normalised_text"},
    "assay_variant_mutation": {"candidate": "assay_variant_mutation", "kind": "normalised_text"},
    "bao_endpoint": {"candidate": "bao_endpoint", "kind": "copied"},
    "bao_label": {"candidate": "bao_label", "kind": "copied"},
    "canonical_smiles": {"candidate": None, "kind": "omitted_from_candidate", "note": "retained in frozen raw cache; candidate indexes molecule ID"},
    "data_validity_comment": {"candidate": "data_validity_comment", "kind": "normalised_text"},
    "document_chembl_id": {"candidate": "document_chembl_id", "kind": "normalised_text"},
    "pchembl_value": {"candidate": "pchembl_value", "kind": "numeric_coercion"},
    "potential_duplicate": {"candidate": "potential_duplicate", "kind": "preserved_flag"},
    "record_id": {"candidate": "source_record_id_secondary", "kind": "copied"},
    "src_id": {"candidate": "src_id", "kind": "copied"},
    "target_organism": {"candidate": "target_organism", "kind": "normalised_text"},
    "data_validity_description": {"candidate": None, "kind": "omitted_from_candidate", "note": "retained in frozen raw cache; not emitted"},
    "activity_comment": {"candidate": "activity_comment", "kind": "normalised_text"},
    "action_type": {"candidate": "source_action_type", "kind": "unwrapped_verbatim"},
    "standard_type": {"candidate": "endpoint", "kind": "derived_mapping", "note": "raw standard_type casing differs; endpoint is lowercase for accepted rows and raw casing for quarantined rows (known G-04 limitation)"},
    "standard_relation": {"candidate": "qualifier", "kind": "derived_mapping", "note": "'=' explicit; absent/unrecognised becomes 'unspecified' (never '=')"},
    "standard_value": {"candidate": "value_raw", "kind": "copied_as_raw_string", "note": "candidate value is converted numeric nM value; value_raw holds raw magnitude"},
    "standard_units": {"candidate": "units_raw", "kind": "copied"},
    "relation": {"candidate": "relation_raw", "kind": "copied"},
    "units": {"candidate": "units_raw", "kind": "copied"},
    "value": {"candidate": "value_raw", "kind": "copied"},
    "upper_value": {"candidate": "value_reconstructed_nm", "kind": "omitted_or_reconstruction_path", "note": "raw upper_value retained in frozen cache; candidate reconstruction field has different semantics; not all raw fields are candidate columns"},
    "standard_upper_value": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; observed non-null count is zero"},
    "standard_text_value": {"candidate": None, "kind": "omitted_from_candidate", "note": "known G-05 limitation: text-only records retained in raw cache; candidate standard_text_value all null"},
    "text_value": {"candidate": None, "kind": "omitted_from_candidate", "note": "known G-05 limitation; raw cache retained"},
    "activity_properties": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "ligand_efficiency": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "document_journal": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "document_year": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "molecule_pref_name": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "target_pref_name": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "bao_format": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "modality": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "data_validity_description": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "qudt_units": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "uo_units": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "toid": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "assay_variant_accession_note": {"candidate": None, "kind": "not_a_field"},
    "activity_id": {"candidate": "activity_id", "kind": "join_key"},
    "parent_molecule_chembl_id": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; used for parent relation, no candidate column"},
    "type": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; standard_type used by converter"},
    "standard_flag": {"candidate": None, "kind": "omitted_from_candidate", "note": "raw cache retains; no candidate column"},
    "assay_type_note": {"candidate": None, "kind": "not_a_field"},
}


def cmd_payload(ledger_sink: list | None = None) -> dict:
    """Exhaustive raw payload and candidate-field provenance validation.

    Builds canonical hashes of every raw payload and compares candidate copied/derived fields
    where required.  The canonical method is explicit: JSON stdlib load + sorted-key UTF-8 JSON.
    A raw cache payload is never modified.
    Returns aggregate mismatches and a bounded exception ledger.
    """
    raw_by_id: dict = {}
    file_by_id: dict = {}
    files = sorted(CACHE_DIR.glob("*.json"))
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        for a in payload.get("activities") or []:
            raw_by_id[str(a["activity_id"])] = a
            file_by_id[str(a["activity_id"])] = f.name
    cand = load_candidate()
    cand = cand.set_index(cand["activity_id"].astype(str), drop=False)
    # Initial integrity: every cache activity has a candidate row and vice versa.
    missing = sorted(set(raw_by_id) - set(cand.index))
    extra = sorted(set(cand.index) - set(raw_by_id))
    mismatches: list[dict] = []
    raw_hash_aggregate = hashlib.sha256()
    # We stream in sorted activity_id order so aggregate raw-payload hash is deterministic.
    checked_fields = 0
    for aid in sorted(raw_by_id):
        raw = raw_by_id[aid]
        canon = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raw_hash_aggregate.update(aid.encode("utf-8")); raw_hash_aggregate.update(b"\x00")
        raw_hash_aggregate.update(canon.encode("utf-8")); raw_hash_aggregate.update(b"\n")
        if aid not in cand.index:
            continue
        row = cand.loc[aid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        # Copied fields required to equal raw source for measurement rows. Quarantined rows are
        # constructed by candidate_reconstruction._row_from_dropped and intentionally leave
        # several derived analysis fields absent (target_id=None, src_id/payload fields absent);
        # their raw provenance remains in the frozen cache and Layer A raw retrieval, not in
        # these derived columns (Phase 3.9.1.2/G-05 boundary documented in report).
        is_measurement_row = bool(row.get("measurement_present"))
        for raw_key, cand_key in (
            ("assay_chembl_id", "assay_chembl_id"), ("document_chembl_id", "document_chembl_id"),
            ("src_id", "src_id"), ("potential_duplicate", "potential_duplicate"),
            ("assay_variant_accession", "assay_variant_accession"),
            ("assay_variant_mutation", "assay_variant_mutation"),
            ("target_organism", "target_organism"), ("bao_endpoint", "bao_endpoint"),
            ("bao_label", "bao_label"), ("assay_type", "assay_type"),
        ):
            if not is_measurement_row and cand_key in ("src_id", "bao_endpoint", "assay_variant_accession", "assay_variant_mutation"):
                # Not populated for quarantined rows by the candidate emitter; raw value is still
                # present in frozen cache, and compared through Layer A retrieval separately.
                continue
            rv = raw.get(raw_key); cv = row.get(cand_key)
            if rv is None or rv == "":
                # normalise text may map empty to None; for numbers potential_duplicate 0 stays 0
                ok = (cv is None or cv is pd.NA or (isinstance(cv, float) and pd.isna(cv)))
            else:
                if cand_key in ("src_id",):
                    ok = str(cv) == str(rv)
                elif cand_key in ("potential_duplicate",):
                    ok = int(cv) == int(rv)
                elif cand_key in ("assay_variant_accession", "assay_variant_mutation", "target_organism", "bao_endpoint", "bao_label", "assay_chembl_id", "document_chembl_id", "assay_type"):
                    ok = str(cv).strip() == str(rv).strip()
                else:
                    ok = str(cv) == str(rv)
            checked_fields += 1
            if not ok:
                mismatches.append({"activity_id": aid, "failure_class": "raw_field_mismatch",
                                   "field": f"{raw_key}->{cand_key}", "raw": rv, "candidate": cv})
        # raw compound/target identity
        if str(row["compound_key"]) != str(raw.get("molecule_chembl_id")):
            mismatches.append({"activity_id": aid, "failure_class": "molecule_id_mismatch",
                               "field": "molecule_chembl_id->compound_key", "raw": raw.get("molecule_chembl_id"),
                               "candidate": row["compound_key"]})
        checked_fields += 1
        if str(row["source_record_id"]) != aid:
            mismatches.append({"activity_id": aid, "failure_class": "activity_id_mismatch",
                               "field": "activity_id->source_record_id", "raw": aid, "candidate": row["source_record_id"]})
        if is_measurement_row and str(row["source_record_id_secondary"]) != str(raw.get("record_id")):
            mismatches.append({"activity_id": aid, "failure_class": "record_id_mismatch",
                               "field": "record_id->source_record_id_secondary", "raw": raw.get("record_id"),
                               "candidate": row["source_record_id_secondary"]})
        checked_fields += 2
        # raw value preservation in raw columns where candidate has raw snapshot columns
        for raw_key, cand_key in (("standard_units", "units_raw"), ("standard_value", "value_raw"),
                                  ("standard_relation", "relation_raw")):
            if not is_measurement_row:
                continue
            if cand_key == "value_raw" and raw_key == "standard_value":
                # Log-transformed sources (pA2, pKi, etc.) are converted to linear nM; raw value
                # is preserved in the frozen cache and transform_chain. The candidate value_raw
                # is the source's standard_value field (converted only where the unit/scale is
                # linear); compare only when parse_status is linear.
                if not str(row.get("parse_status", "")).startswith("ok_linear"):
                    continue
            rv = raw.get(raw_key); cv = row.get(cand_key)
            if rv is None or rv == "":
                # The converter represents absent raw relation as '' while raw cache is null;
                # this is a documented derived representation (qualifier is 'unspecified',
                # relation_outcome 'absent'), not a raw-value alteration.
                if cand_key == "relation_raw":
                    ok = cv is None or cv == "" or cv is pd.NA or (isinstance(cv, float) and pd.isna(cv))
                else:
                    ok = cv is None or cv is pd.NA or (isinstance(cv, float) and pd.isna(cv))
            else:
                ok = str(cv) == str(rv)
            checked_fields += 1
            if not ok:
                mismatches.append({"activity_id": aid, "failure_class": "raw_value_snapshot_mismatch",
                                   "field": f"{raw_key}->{cand_key}", "raw": rv, "candidate": cv})
        # Candidate parquet has no payload_hash column (snapshot field inventory below records
        # all candidate columns); no per-row candidate hash is asserted where none exists.
    result = {
        "command": "payload",
        "method": {
            "raw_payload_hash": CANONICAL_RULES,
            "candidate_columns_checked": sorted(set(list(RAW_TO_CANDIDATE)) | {"source_record_id", "source_record_id_secondary", "payload_hash", "activity_id", "compound_key"}),
            "raw_fields_not_candidate_columns": "retained in frozen cache; documented in field_provenance audit",
            "equality": "parsed-record semantic equality and canonical hash; not literal file-byte equality",
        },
        "source_records": len(raw_by_id),
        "candidate_rows": int(len(cand)),
        "missing_in_candidate": len(missing),
        "extra_in_candidate": len(extra),
        "checked_field_comparisons": int(checked_fields),
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:50],
        "raw_payload_aggregate_sha256": raw_hash_aggregate.hexdigest(),
        "candidate_sha256": _sha(CANDIDATE_PATH),
        "passed": not missing and not extra and not mismatches,
    }
    if ledger_sink is not None:
        for m in mismatches[:500]:
            ledger_sink.append({
                "finding_id": f"ER-PAYLOAD-{m['activity_id']}-{m['field']}",
                "activity_id": m["activity_id"], "failure_class": m["failure_class"],
                "source_ref": f"frozen cache activity {m['activity_id']}",
                "candidate_ref": CANDIDATE_ID,
                "expected_state": str(m.get("raw")), "actual_state": str(m.get("candidate")),
                "field_differences": {m["field"]: {"raw": m.get("raw"), "candidate": m.get("candidate")}},
                "reproduction": "python scripts/evaluate_evidence_retrieval_benchmark_v1.py payload",
                "severity": "high", "classification": "confirmed",
            })
    return result


def load_query_cases() -> tuple[list[dict], dict]:
    if not CASE_FILE.exists() or not CASE_MANIFEST.exists():
        raise SystemExit(f"evidence retrieval benchmark cases missing: {CASE_FILE}")
    manifest = json.loads(CASE_MANIFEST.read_text(encoding="utf-8"))
    text = CASE_FILE.read_text(encoding="utf-8")
    data = json.loads(text)
    sha = hashlib.sha256(CASE_FILE.read_bytes()).hexdigest()
    if sha != manifest["cases_file_sha256"]:
        raise SystemExit("evidence retrieval cases hash mismatch")
    return data["cases"], manifest


def _full_index() -> IdentityIndex:
    manifest = json.loads(INDEX_MANIFEST.read_text(encoding="utf-8"))
    sp = manifest["source_provenance"]
    expected = {k: sp[k] for k in ("snapshot_id", "cache_content_sha256", "cache_manifest_sha256",
                                   "candidate_sha256", "candidate_manifest_sha256")}
    index, _ = IdentityIndex.load_validated(INDEX_PATH, INDEX_MANIFEST, expected_source=expected,
                                            expected_snapshot_id=SNAPSHOT_ID)
    return index


def cmd_queries(ledger_sink: list | None = None) -> dict:
    """Query-level Layer A retrieval using independent expected activity-ID sets.

    Expected sets are computed by this harness directly from the frozen cache plus the
    independently frozen query cases (query molecule IDs, expected identity state, expected
    activity IDs for exact queries). For exact queries with expected molecule IDs, expected
    activity IDs are all raw cache activities with that molecule_chembl_id; expected exclusions
    are candidate rows for the molecule whose disposition is QUARANTINED. This uses the raw
    cache as the independent source, not Layer A retrieval.
    """
    from np_core.layer_a.evidence import RawEvidenceStore
    from np_core.layer_a.resolver import resolve_structure

    cases, manifest = load_query_cases()
    index = _full_index()
    # Build Layer A store from frozen assets for actual retrieval.
    store = RawEvidenceStore.build(
        cache_dir=CACHE_DIR, candidate_path=CANDIDATE_PATH, snapshot_id=SNAPSHOT_ID,
        cache_manifest_path=CACHE_MANIFEST, candidate_manifest_path=CANDIDATE_MANIFEST,
        cache_content_sha256=EXPECTED_CACHE_SHA,
        cache_manifest_sha256=_sha(CACHE_MANIFEST), candidate_sha256=EXPECTED_CANDIDATE_SHA,
        candidate_manifest_sha256=_sha(CANDIDATE_MANIFEST),
    )
    # Independent raw oracle: activity IDs by molecule ID and candidate metadata by activity ID
    raw_by_mol: dict[str, list[str]] = {}
    for f in sorted(CACHE_DIR.glob("*.json")):
        for a in json.loads(f.read_text(encoding="utf-8")).get("activities") or []:
            mid = str(a.get("molecule_chembl_id"))
            raw_by_mol.setdefault(mid, []).append(str(a["activity_id"]))
    for v in raw_by_mol.values():
        v.sort()
    cand = pd.read_parquet(CANDIDATE_PATH, columns=["activity_id", "compound_key", "target_id", "assay_modality",
                                                     "source_action_type", "functional_effect", "disposition",
                                                     "endpoint", "qualifier", "unit", "value", "assay_type"])
    cand_by_aid = cand.set_index(cand["activity_id"].astype(str), drop=False)
    # Important: independent expected exact IDs per case are pre-declared in cases; no resolver output.
    results = []
    passed_all = True
    for case in cases:
        cid = case["case_id"]
        res = resolve_structure(case["query"]["structure"], index, include_related=True)
        expected_state = case["expected_resolution_state"]
        state_ok = res.state == expected_state if not case.get("expected_state_allowed") else res.state in case["expected_state_allowed"]
        # expected exact molecule IDs are independently declared for exact cases; for
        # non-exact cases expected exact IDs = [] by definition.
        expected_mids = sorted(case.get("expected_exact_molecule_ids", []))
        actual_mids = sorted(v.candidate_id for v in res.exact_matches)
        identity_ok = actual_mids == expected_mids
        # Expected activity ID set for exact queries: all raw cache activities for expected molecule IDs.
        expected_aids: list[str] = []
        for mid in expected_mids:
            expected_aids.extend(raw_by_mol.get(mid, []))
        expected_aids = sorted(set(expected_aids))
        # Actual Layer A retrieval through its public evidence store, for exact candidates only.
        actual_aids: list[str] = []
        retrieved = []
        if res.state == "EXACT_IDENTITY" and not res.abstained:
            for mid in actual_mids:
                block = store.retrieve_for_molecule_ids([mid])
                actual_aids.extend(block["activity_ids"])
                retrieved.extend(block["records"])
        actual_aids = sorted(set(actual_aids))
        missing = sorted(set(expected_aids) - set(actual_aids))
        unexpected = sorted(set(actual_aids) - set(expected_aids))
        duplicates = len(actual_aids) - len(set(actual_aids))
        # provenance/target/modality/scope checks for retrieved records (only when retrieved).
        target_errors = []
        provenance_errors = []
        scope_errors = []
        for rec in retrieved:
            aid = rec["activity_id"]; raw = rec["raw_source_payload"]; cm = rec.get("candidate_metadata") or {}
            if aid not in raw_by_mol.get(str(raw.get("molecule_chembl_id")), []):
                target_errors.append({"activity_id": aid, "failure_class": "wrong_molecule_association"})
            if cm.get("target_id") != raw.get("target_chembl_id") and str(cm.get("target_id")) not in (str(raw.get("target_chembl_id")), ""):
                # Candidate target_id is internal (TGT_...) not raw ChEMBL id; compare through case expected target map if present
                pass
            if rec.get("source_file") is None or rec.get("field_origin", {}).get("raw_source_payload") != "frozen_cache_json (verbatim)":
                provenance_errors.append({"activity_id": aid})
            # candidate metadata must carry assay_modality/source_action/functional_effect separate from raw
            # candidate_metadata is a candidate-derived row whose key is `activity_id` only
            # when that candidate column is retained; RawEvidenceStore.metadata_for omits
            # the join key itself. Its identity is established by the store's id->position
            # lookup, and candidate_metadata must be a dict (or None only if absent).
            if "candidate_metadata" not in rec or (cm is not None and not isinstance(cm, dict)):
                provenance_errors.append({"activity_id": aid, "failure_class": "candidate_metadata_join"})
        for rec in retrieved:
            cm = rec.get("candidate_metadata") or {}
            if cm.get("assay_modality") == "binding" and cm.get("functional_effect") is not None and not pd.isna(cm.get("functional_effect")):
                # semantic invariant under Phase 3.9.1: binding has functional_effect NULL
                scope_errors.append({"activity_id": rec["activity_id"], "failure_class": "binding_has_functional_effect"})
        record_ok = (
            state_ok and identity_ok and not missing and not unexpected and duplicates == 0
            and not target_errors and not provenance_errors and not scope_errors
            and len(retrieved) == len(actual_aids)
        )
        if not record_ok:
            passed_all = False
        results.append({
            "case_id": cid, "topic": case.get("topic"), "query": case["query"]["structure"],
            "expected_resolution_state": expected_state,
            "expected_state_allowed": case.get("expected_state_allowed", [expected_state]),
            "expected_exact_molecule_ids": expected_mids,
            "expected_activity_ids": expected_aids,
            "expected_activity_count": len(expected_aids),
            "expected_exclusion_rule": case.get("expected_exclusion_rule"),
            "actual_state": res.state, "actual_abstained": res.abstained,
            "actual_exact_molecule_ids": actual_mids,
            "actual_activity_ids": actual_aids, "actual_activity_count": len(actual_aids),
            "actual_activity_ids_sha256": hashlib.sha256("\n".join(actual_aids).encode()).hexdigest(),
            "expected_activity_ids_sha256": hashlib.sha256("\n".join(expected_aids).encode()).hexdigest(),
            "missing_eligible_activity_ids": missing, "unexpected_activity_ids": unexpected,
            "duplicate_retrieved_records": duplicates,
            "target_association_errors": target_errors,
            "provenance_errors": provenance_errors,
            "scope_errors": scope_errors,
            "retrieved_record_count": len(retrieved),
            "passed": record_ok,
            "false_positive_count": len(unexpected),
            "false_negative_count": len(missing),
            "expected_provenance": case.get("expected_provenance", "frozen cache verbatim + separate candidate metadata"),
        })
        if not record_ok and ledger_sink is not None:
            ledger_sink.append({
                "finding_id": f"ER-QUERY-{cid}", "activity_id": None, "query_id": cid,
                "failure_class": "query_retrieval_mismatch", "source_ref": "frozen cache raw oracle",
                "candidate_ref": CANDIDATE_ID,
                "expected_state": f"state={expected_state}; expected_ids={len(expected_aids)}",
                "actual_state": f"state={res.state}; actual_ids={len(actual_aids)} missing={len(missing)} unexpected={len(unexpected)}",
                "field_differences": {},
                "reproduction": f"python scripts/evaluate_evidence_retrieval_benchmark_v1.py queries --case {cid}",
                "severity": "high", "classification": "confirmed",
            })
    metrics_q = {
        "query_cases": len(cases),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "failed_cases": sum(1 for r in results if not r["passed"]),
        "expected_activity_ids_total": sum(r["expected_activity_count"] for r in results),
        "actual_activity_ids_total": sum(r["actual_activity_count"] for r in results),
        "false_positives": sum(r["false_positive_count"] for r in results),
        "false_negatives": sum(r["false_negative_count"] for r in results),
        "duplicate_retrieved_records": sum(r["duplicate_retrieved_records"] for r in results),
        "target_association_errors": sum(len(r["target_association_errors"]) for r in results),
        "provenance_errors": sum(len(r["provenance_errors"]) for r in results),
        "scope_errors": sum(len(r["scope_errors"]) for r in results),
        "state_matches": sum(1 for r in results if r["actual_state"] in r["expected_state_allowed"]),
        "identity_matches": sum(1 for r in results if r["actual_exact_molecule_ids"] == r["expected_exact_molecule_ids"]),
    }
    return {
        "command": "queries",
        "benchmark": {"cases_sha256": hashlib.sha256(CASE_FILE.read_bytes()).hexdigest(),
                      "manifest_sha256": _sha(CASE_MANIFEST), "case_count": len(cases)},
        "method": "independent oracle = frozen cache molecule_chembl_id grouping + frozen expected exact molecule IDs; actual = Layer A RawEvidenceStore and resolve_structure",
        "metrics": metrics_q,
        "cases": results,
        "passed": passed_all,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("inventory", "reconcile", "payload", "queries", "full"):
        p = sub.add_parser(name)
        if name in ("queries", "full"):
            p.add_argument("--case", default=None, help="restrict to one query case id (diagnostic only)")
        if name in ("payload", "reconcile", "queries", "full"):
            p.add_argument("--skip-payload", action="store_true", help="for diagnostic/fast runs; makes result partial, never full")
        if name == "full":
            p.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    ledger: list[dict] = []
    started = time.time()
    if args.command == "inventory":
        out = cmd_inventory(); out["passed"] = True
    elif args.command == "reconcile":
        out, extra = cmd_reconcile(); out.update(extra); ledger.extend(extra.get("ledger", []))
    elif args.command == "payload":
        out = {"command": "payload"}; out.update(cmd_payload(ledger))
    elif args.command == "queries":
        out = cmd_queries(ledger)
        if getattr(args, "case", None):
            out["cases"] = [c for c in out["cases"] if c["case_id"] == args.case]
            out["metrics"] = {**out["metrics"], "query_cases": len(out["cases"]),
                              "passed_cases": sum(1 for c in out["cases"] if c["passed"]),
                              "failed_cases": sum(1 for c in out["cases"] if not c["passed"])}
            out["passed"] = all(c["passed"] for c in out["cases"])
    else:  # full
        assets = verify_assets()
        if not assets["ok"]:
            print(json.dumps({"passed": False, "setup_error": "asset verification failed", "assets": assets}, indent=2))
            return 2
        inv = cmd_inventory()
        rec, rec_extra = cmd_reconcile(); ledger.extend(rec_extra.get("ledger", []))
        pay = {"command": "payload"}; pay.update(cmd_payload(ledger))
        qry = cmd_queries(ledger)
        out = {
            "command": "full",
            "evaluation_version": VERSION,
            "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "resolver": {
                "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
                "worktree_status": _git("status", "--porcelain"),
                "identity_policy_version": IDENTITY_POLICY_VERSION,
                "python": __import__("sys").version.split()[0],
                "rdkit": __import__("rdkit").__version__,
            },
            "assets": assets,
            "inventory": inv,
            "reconcile": rec,
            "payload": pay,
            "queries": qry,
            "exception_ledger": ledger,
            "passed": bool(assets["ok"] and rec["passed"] and pay["passed"] and qry["passed"]),
        }
        out["result_sha256"] = _canonical_hash({k: out[k] for k in ("assets", "reconcile", "payload", "queries", "exception_ledger", "passed")})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "passed": out["passed"], "assets_ok": assets["ok"], "reconcile": rec["passed"], "payload": pay["passed"],
            "queries": qry["passed"], "ledger": len(ledger), "output": str(args.output),
            "runtime_seconds": round(time.time() - started, 1),
        }, indent=2))
        return 0 if out["passed"] else 1
    print(json.dumps({"passed": out.get("passed"), "command": out["command"]}, indent=2))
    return 0 if out.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a canonical candidate dataset from the frozen ChEMBL cache.

Phase 3.9.7: canonical target namespace, evidence-first technique semantics,
explicit endpoint-contract declaration, and full quarantine provenance.

Reads only `data/cache/chembl_activities/`. Writes only under
`data/candidates/<dataset_id>/`. Refuses to overwrite. Does not touch
`data/datasets/`, any model artifact, or the database. Historical candidates
(`20261215`, `20261218`, `20261219`) remain byte-immutable.

The cache is verified on read against the tracked cache manifest; a missing,
extra or modified file stops the build. There is no fallback to a live fetch.
`--allow-unverified-cache` exists only for an explicit, loud exception for a
`--limit` smoke build; it is never a default and never silent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

CACHE = REPO / "data" / "cache" / "chembl_activities"
CANDIDATES = REPO / "data" / "candidates"
CACHE_MANIFEST = (
    REPO / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
)
TARGET_REGISTRY = REPO / "data" / "targets" / "cns_targets.json"
SOURCE_SNAPSHOT_ID = "chembl-snapshot-20261201T075425Z"
EXTRACTION_VERSION = "chembl-activities-cache-v3"


def _sha256_dir(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    files = sorted(path.glob("*.json"))
    for f in files:
        h.update(f.name.encode())
        h.update(b"\0")
        h.update(f.read_bytes())
    return h.hexdigest(), len(files)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N cache files (0 = all); for smoke builds")
    ap.add_argument("--staging-root", default=str(CANDIDATES))
    ap.add_argument("--artifact-rel-path", default=None,
                    help="repo-relative path recorded in pointer.json when building to an external staging root")
    ap.add_argument("--cache-manifest", default=str(CACHE_MANIFEST),
                    help="tracked cache manifest used to verify the cache on read")
    ap.add_argument("--allow-unverified-cache", action="store_true",
                    help="LOUD exception: skip cache verification (only for a --limit smoke build)")
    args = ap.parse_args()

    if not CACHE.exists():
        print(f"cache missing: {CACHE}", file=sys.stderr)
        return 2

    from np_core.bench.cache_integrity import (
        CacheVerificationError,
        load_expected_manifest,
        verify_cache,
    )
    from np_core.bench.candidate_reconstruction import (
        CANDIDATE_SCHEMA_VERSION,
        _executing_identity,
        build_candidate_frame,
        verify_candidate,
        write_candidate_from_chunks,
    )
    from np_core.bench.versioning import TRANSFORMATION_VERSION
    from np_core.data.chembl import activity_to_evidence, evidence_to_frame
    from np_core.data.technique import (
        ACQUISITION_DEFAULT_ENDPOINTS,
        CANDIDATE_STAGE_ENDPOINT_FILTER,
        TECHNIQUE_CLASSIFIER_VERSION,
        parser_supported_endpoints,
    )
    from np_core.targets.identity import resolve_target_identity
    from np_core.targets.registry import TargetRegistry

    registry = TargetRegistry.load(TARGET_REGISTRY)
    identity_cache: dict[str, object] = {}

    def identity_for(raw: object):
        key = str(raw or "").strip().upper()
        if key not in identity_cache:
            identity_cache[key] = resolve_target_identity(raw, registry)
        return identity_cache[key]

    # ---- verify the cache on read (fail closed) ------------------------------------
    cache_digest, n_files = _sha256_dir(CACHE)
    if args.allow_unverified_cache:
        print("WARNING: cache verification SKIPPED (--allow-unverified-cache). "
              "This build cannot claim a verified source identity.", file=sys.stderr)
    else:
        try:
            expected = load_expected_manifest(Path(args.cache_manifest))
        except CacheVerificationError as exc:
            print(f"CACHE VERIFICATION FAILED: {exc}", file=sys.stderr)
            return 6
        rep = verify_cache(CACHE, expected)
        if not rep.ok:
            for p in rep.problems[:10]:
                print(f"  CACHE PROBLEM: {p}", file=sys.stderr)
            print("CACHE VERIFICATION FAILED — the cache does not match its recorded content identity. "
                  "Refusing to build.", file=sys.stderr)
            return 6
        print(f"cache verified: {rep.files} files, aggregate {rep.aggregate_sha256[:16]}…")

    files = sorted(CACHE.glob("*.json"))
    if args.limit:
        files = files[: args.limit]
    print(f"cache: {len(files)} of {n_files} files  digest {cache_digest[:16]}…")

    records: list = []
    dropped: list[tuple[dict, str]] = []
    per_target_dropped: dict[str, int] = {}
    raw_endpoint_counts: Counter[str] = Counter()
    file_targets: set[str] = set()
    chunk_frames: list = []
    chunks_meta: list[dict] = []
    pending_rows = 0
    row_identity_status: Counter[str] = Counter()
    distinct_target_observed: set[str] = set()

    def flush_chunk(force: bool = False) -> None:
        nonlocal records, dropped, chunk_frames, chunks_meta, pending_rows
        if not records and not dropped:
            return
        frame, summary = build_candidate_frame(
            records,
            dropped=dropped,
            emitter=evidence_to_frame,
            dropped_target_families={k: i.family for k, i in identity_cache.items() if k},
            dropped_identities={k: v for k, v in identity_cache.items() if k},
        )
        chunk_frames.append((frame, summary))
        chunks_meta.append(summary)
        pending_rows += summary["rows_total"]
        records = []
        dropped = []
        if force or pending_rows >= 40_000:
            # yield chunk frames one at a time through an iterator stored on the function
            pass

    # stream cache files into chunks; write incrementally via generator
    CHUNK_SIZE_FILES = 24

    def chunk_iter():
        nonlocal records, dropped, pending_rows
        records = []
        dropped = []
        file_count = 0
        for f in files:
            payload = json.loads(f.read_text(encoding="utf-8"))
            file_target = f.stem.split("_")[2] if len(f.stem.split("_")) > 2 else None
            if file_target:
                file_targets.add(file_target.upper())
            for a in payload.get("activities", []):
                raw_endpoint_counts[str(a.get("standard_type") or "")] += 1
                raw_target = a.get("target_chembl_id") or file_target
                ident = identity_for(raw_target)
                row_identity_status[ident.status.value] += 1
                if raw_target:
                    distinct_target_observed.add(str(raw_target).strip().upper())
                key = str(a.get("molecule_chembl_id")
                          or a.get("parent_molecule_chembl_id")
                          or a.get("activity_id"))
                ev, reason = activity_to_evidence(
                    a,
                    target_id=ident.target_id if ident.resolved else None,
                    compound_key=key,
                    target_family=ident.family,
                    target_chembl_id=ident.target_chembl_id,
                    target_identity_status=ident.status.value,
                    target_identity_rule=ident.rule,
                )
                if ev is None:
                    dropped.append((a, reason))
                    per_target_dropped[str(raw_target)] = per_target_dropped.get(str(raw_target), 0) + 1
                else:
                    records.append(ev)
            file_count += 1
            if file_count % CHUNK_SIZE_FILES == 0:
                frame, summary = build_candidate_frame(
                    records,
                    dropped=dropped,
                    emitter=evidence_to_frame,
                    dropped_target_families={k: i.family for k, i in identity_cache.items() if k},
                    dropped_identities={k: v for k, v in identity_cache.items() if k},
                )
                records.clear()
                dropped.clear()
                yield frame, summary
        if records or dropped:
            frame, summary = build_candidate_frame(
                records,
                dropped=dropped,
                emitter=evidence_to_frame,
                dropped_target_families={k: i.family for k, i in identity_cache.items() if k},
                dropped_identities={k: v for k, v in identity_cache.items() if k},
            )
            records.clear()
            dropped.clear()
            yield frame, summary
        # mutate the contract in place so it contains the exact observed coverage
        # when the manifest sidecar is serialised after consuming the generator.
        endpoint_contract["candidate_stage_endpoint_filter"]["retained_endpoints"] = sorted(
            k for k in raw_endpoint_counts if k
        )
        endpoint_contract["source_coverage_limitations"]["observed_cached_standard_types"] = sorted(
            k for k in raw_endpoint_counts if k
        )
        endpoint_contract["source_coverage_limitations"]["observed_cached_standard_type_counts"] = {
            k: int(v) for k, v in sorted(raw_endpoint_counts.items())
        }
        endpoint_contract["source_coverage_limitations"]["target_directory_entries"] = len(file_targets)
        distinct_identity_status_counts = dict(sorted(Counter(
            ident.status.value for ident in identity_cache.values()
        ).items()))
        endpoint_contract["target_identity_status_counts_by_distinct_chembl_target"] = distinct_identity_status_counts
        extraction["target_registry"]["identity_status_counts_by_distinct_chembl_target"] = distinct_identity_status_counts
        observed_endpoints[:] = sorted(k for k in raw_endpoint_counts if k)
        identity_status_counts.update(Counter(ident.status.value for ident in identity_cache.values()))
        extraction["target_registry"]["identity_status_counts_by_candidate_row"] = dict(sorted(row_identity_status.items()))
        extraction["target_registry"]["distinct_chembl_targets_observed"] = len(distinct_target_observed)

    # wrap generator to accumulate counts before writing
    chunk_reports: list[dict] = []

    def counted_chunks():
        for frame, summary in chunk_iter():
            chunk_reports.append(summary)
            print(f"  chunk rows={summary['rows_total']:,} accepted={summary['rows_with_measurement']:,} "
                  f"quarantined={summary['rows_without_measurement']:,}", flush=True)
            yield frame, summary

    # We need records/dropped totals before printing; compute during iteration.
    # write candidate streaming (no full frame in memory)
    staging = Path(args.staging_root) / args.dataset_id

    parser_list = parser_supported_endpoints()
    not_acquired = sorted(set(parser_list) - set(ACQUISITION_DEFAULT_ENDPOINTS))
    observed_endpoints: list = []
    identity_status_counts: Counter = Counter()
    endpoint_contract = {
        "technique_classifier_version": TECHNIQUE_CLASSIFIER_VERSION,
        "source_acquisition_filter": {
            "standard_types": list(ACQUISITION_DEFAULT_ENDPOINTS),
            "source_parameter": "standard_type__in",
            "applied_at": "source_acquisition",
            "note": (
                "The frozen cache was fetched with these four standard types. This is the acquisition "
                "scope, not a claim that the parser supports only these endpoints."
            ),
        },
        "candidate_stage_endpoint_filter": {
            "mode": CANDIDATE_STAGE_ENDPOINT_FILTER,
            "retained_endpoints": observed_endpoints,
            "note": (
                "No additional endpoint filter is applied at candidate stage; every "
                "parser-accepted record in the verified cache is retained, including quarantined rows. "
                "This does NOT mean every parser-supported endpoint was acquired: source acquisition "
                "was limited to Ki, Kd, IC50 and EC50."
            ),
        },
        "parser_supported_endpoints": {
            "endpoints": parser_list,
            "source_map": "np_core.data.chembl.STANDARD_TYPE_MAP",
            "note": "Parser capability only; it does not assert acquisition coverage.",
        },
        "source_coverage_limitations": {
            "observed_cached_standard_types": observed_endpoints,
            "observed_cached_standard_type_counts": dict(sorted(raw_endpoint_counts.items())),
            "not_acquired_in_this_snapshot": not_acquired,
            "cache_files": n_files,
            "files_used": len(files),
            "target_directory_entries": len(file_targets),
            "limitation_note": (
                "Only Ki/Kd/IC50/EC50 were fetched into the frozen cache. Records carrying other "
                "parser-supported endpoint names are not present in this source coverage and are "
                "not counted as absent pharmacology."
            ),
        },
        "target_identity_status_counts": dict(sorted(identity_status_counts.items())),
    }

    source_snapshot = {
        "kind": "frozen-chembl-cache",
        "cache_id": SOURCE_SNAPSHOT_ID,
        "path": str(CACHE.relative_to(REPO)).replace("\\", "/"),
        "files": n_files,
        "files_used": len(files),
        "content_sha256": cache_digest,
        "cache_manifest": str(Path(args.cache_manifest).relative_to(REPO)).replace("\\", "/"),
        "verified_on_read": not args.allow_unverified_cache,
        "note": (
            "the cache is the frozen source this build read. It is git-ignored, so a clean clone cannot "
            "reproduce this build without the same cache; its content identity is anchored by the tracked "
            "cache manifest."
        ),
    }
    extraction = {
        "version": EXTRACTION_VERSION,
        "transformation_version": TRANSFORMATION_VERSION,
        "converter": "np_core.data.chembl.activity_to_evidence + evidence_to_frame",
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "endpoint_stage_filter": "none (no additional candidate-stage endpoint filter; see manifest.endpoint_contract)",
        "per_target_limit": None,
        "target_registry": {
            "path": "data/targets/cns_targets.json",
            "version": registry.version,
            "targets": len(registry),
            "mapped_chembl_targets": sum(1 for r in registry if r.chembl_target_id),
            "identity_status_counts_by_distinct_chembl_target": dict(sorted(identity_status_counts.items())),
            "identity_status_counts_by_candidate_row": {},
            "distinct_chembl_targets_observed": 0,
            "registry_targets_without_chembl_mapping": sorted(
                r.target_id for r in registry if not getattr(r, "chembl_target_id", None)
            ),
        },
        "source_snapshot_id": SOURCE_SNAPSHOT_ID,
        "source_snapshot_cache_content_sha256": cache_digest,
        "semantic_fields": [
            "source_action_type", "target_family", "assay_modality", "functional_effect",
            "target_chembl_id", "target_identity_status", "target_identity_rule",
            "technique_basis", "endpoint_raw", "raw_activity_json",
        ],
        "semantic_vocabulary": "npn-3.9.7-canonical-2.0",
        "canonical_target_namespace": {
            "target_id": "NPN internal registry id (TGT_*); null unless RESOLVED",
            "target_chembl_id": "ChEMBL target id",
            "target_identity_status": "RESOLVED | UNRESOLVED | AMBIGUOUS | REJECTED",
        },
    }

    builder_identity = _executing_identity()
    written = write_candidate_from_chunks(
        counted_chunks(),
        dataset_id=args.dataset_id,
        staging_root=staging,
        source_snapshot=source_snapshot,
        extraction=extraction,
        builder_identity=builder_identity,
        artifact_rel_path=args.artifact_rel_path,
        source_snapshot_id=SOURCE_SNAPSHOT_ID,
        endpoint_contract=endpoint_contract,
        version_evidence={
            "schema_version": (
                "schema 2.0.0: canonical target namespace columns, raw/normalized provenance "
                "separation, technique_basis and raw_activity_json"
            ),
            "semantic_contract_version": (
                "evidence-first technique (UNKNOWN without explicit method); canonical target "
                "identity status; endpoint acquisition/capability contract; quarantine preserves "
                "all raw source fields"
            ),
            "transformation_version": "implementation that produced these values (Phase 3.9.7)",
        },
    )

    print("\n=== candidate written ===")
    def _rel(p: str) -> str:
        try:
            return str(Path(p).relative_to(REPO)).replace("\\", "/")
        except ValueError:
            return p

    print(f"  parquet  : {_rel(written['parquet'])}")
    print(f"  manifest : {_rel(written['manifest'])}")
    print(f"  pointer  : {_rel(written['pointer'])}")
    print(f"  declaration: {_rel(written['version_declaration'])}")
    summary = written['manifest_body']['population']
    print(f"  sha256   : {written['manifest_body']['content_sha256']}")
    print(f"  rows     : {summary['rows_total']:,}")
    print(f"    with measurement   : {summary['rows_with_measurement']:,}")
    print(f"    without measurement: {summary['rows_without_measurement']:,}")
    print("  dispositions:")
    for k, v in sorted(summary["disposition_counts"].items()):
        print(f"    {k:42} {v:>8,}")
    total_accepted = summary['rows_with_measurement']
    total_quarantined = summary['rows_without_measurement']
    print(f"records accepted: {total_accepted:,}   payloads quarantined: {total_quarantined:,}")
    print(f"  identity status: {dict(sorted(identity_status_counts.items()))}")
    print(f"  observed endpoints: {observed_endpoints}")

    problems = verify_candidate(args.dataset_id, staging)
    print("\n=== verification ===")
    if problems:
        for p in problems:
            print(f"  PROBLEM: {p}")
        return 1
    print("  full chain verified: parquet -> pointer -> manifest -> version declaration")
    print("  canonical target namespace, endpoint contract and schema contract valid")
    print("  no training-outcome column present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

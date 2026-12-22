"""Build a candidate dataset from the frozen ChEMBL cache.

Preserves quarantined rows (whose annotation the current converter drops), emits no labels, and writes to an
isolated staging path with a new dataset id.

    python scripts/build_candidate_dataset.py --dataset-id cns_chembl_candidate_20261214

Reads only `data/cache/chembl_activities/`. Writes only under `data/candidates/<dataset_id>/`. Refuses to
overwrite. Does not touch `data/datasets/`, any model artifact, or the database.

Phase 3.8.9: the cache is VERIFIED ON READ, fail-closed. The manifest recorded in
`data/source_snapshots/<snapshot>.cache_manifest.json` supplies per-file digests and the aggregate; a missing,
extra or modified file stops the build. There is no fallback to a live fetch. `--allow-unverified-cache`
exists only to make an explicit, loud exception for a deliberately partial (`--limit`) smoke build; it is
never a default and never silent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

CACHE = REPO / "data" / "cache" / "chembl_activities"
CANDIDATES = REPO / "data" / "candidates"

EXTRACTION_VERSION = "chembl-activities-cache-v2"

#: The tracked cache manifest that anchors the source's content identity.
CACHE_MANIFEST = (REPO / "data" / "source_snapshots"
                  / "chembl_snapshot_20261201T075425Z.cache_manifest.json")

#: Authoritative target registry supplying family (G-02). Never inferred from names.
TARGET_REGISTRY = REPO / "data" / "targets" / "cns_targets.json"

#: Transformation version of the candidate builder. Distinct from the structural schema version: this one
#: tracks the normalisation implementation, which is what changes the MEANING of values.
TRANSFORMATION_VERSION = "cns-transform-1.3.0"


def _sha256_dir(path: Path) -> tuple[str, int]:
    """Digest the cache deterministically: sorted names, then each file's bytes."""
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
        write_candidate,
    )
    from np_core.data.chembl import activity_to_evidence, evidence_to_frame
    from np_core.targets.registry import TargetRegistry

    registry = TargetRegistry.load(TARGET_REGISTRY)
    family_by_chembl = {
        str(r.chembl_target_id).upper(): str(r.family)
        for r in registry if r.chembl_target_id
    }

    # ---- VERIFY THE CACHE ON READ (fail closed) -----------------------------------------------------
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

    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        # The cache file name encodes the target, e.g. chembl_act_CHEMBL1075322_Ki_..._0_1000.json.
        target_chembl = f.stem.split("_")[2] if len(f.stem.split("_")) > 2 else "unknown"
        for a in payload.get("activities", []):
            key = str(a.get("molecule_chembl_id")
                      or a.get("parent_molecule_chembl_id")
                      or a.get("activity_id"))
            ev, reason = activity_to_evidence(
                a,
                target_id=target_chembl,
                compound_key=key,
                target_family=family_by_chembl.get(str(target_chembl).upper(), "unknown"),
            )
            if ev is None:
                # PRESERVED, not dropped: this is the row whose annotation the current pipeline loses.
                dropped.append((a, reason))
                per_target_dropped[target_chembl] = per_target_dropped.get(target_chembl, 0) + 1
            else:
                records.append(ev)

    print(f"records accepted: {len(records):,}   payloads quarantined: {len(dropped):,}")
    if dropped:
        by_reason: dict[str, int] = {}
        for _p, r in dropped:
            by_reason[r] = by_reason.get(r, 0) + 1
        print(f"quarantine reasons: {dict(sorted(by_reason.items(), key=lambda kv: -kv[1]))}")

    frame, summary = build_candidate_frame(
        records,
        dropped=dropped,
        emitter=evidence_to_frame,
        dropped_target_families=family_by_chembl,
    )

    # Attach the target id to the quarantined rows: at emit time it was unknown, here it is known from the
    # cache file the payload came from. Without this the preserved rows would be unattributable.
    if "target_id" in frame.columns:
        quarantine_mask = frame["target_id"].isna()
        if quarantine_mask.any():
            mapping = {}
            for f in files:
                tgt = f.stem.split("_")[2] if len(f.stem.split("_")) > 2 else None
                payload = json.loads(f.read_text(encoding="utf-8"))
                for a in payload.get("activities", []):
                    mapping[str(a.get("activity_id"))] = tgt
            filled = frame.loc[quarantine_mask, "source_record_id"].map(mapping)
            frame.loc[quarantine_mask, "target_id"] = filled
            # The target family is also known from the cache-file target and the
            # authoritative registry; fill it on quarantined rows after target_id.
            if "target_family" in frame.columns:
                fam_mask = frame["target_family"].isna() | (frame["target_family"] == "unknown")
                if fam_mask.any():
                    fam_fill = frame.loc[fam_mask, "target_id"].map(
                        lambda tid: family_by_chembl.get(str(tid).upper(), "unknown")
                    )
                    frame.loc[fam_mask, "target_family"] = fam_fill

    staging = Path(args.staging_root) / args.dataset_id
    source_snapshot = {
        "kind": "frozen-chembl-cache",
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
        "endpoint_filter": "none: every endpoint the conversion path accepts is retained",
        "per_target_limit": None,
        "target_registry": {
            "path": "data/targets/cns_targets.json",
            "version": registry.version,
            "targets": len(registry),
            "mapped_chembl_targets": len(family_by_chembl),
        },
        "semantic_fields": [
            "source_action_type", "target_family", "assay_modality", "functional_effect",
        ],
        "semantic_vocabulary": "npn-g2-g3-1.3",
    }

    # Capture code identity BEFORE writing any output so the builder's own untracked
    # artifact directory cannot make a clean source checkout look dirty (Phase 3.9.1.1).
    builder_identity = _executing_identity()
    written = write_candidate(
        frame,
        dataset_id=args.dataset_id,
        staging_root=staging,
        source_snapshot=source_snapshot,
        extraction=extraction,
        summary=summary,
        builder_identity=builder_identity,
    )

    # Complete the versioned artifact record with the pointer and the five-axis
    # declaration sidecar (same shape as the historical candidate, new dataset id).
    manifest = written["manifest_body"]
    artifact_path = Path(written["parquet"])
    manifest_path = Path(written["manifest"])
    if args.artifact_rel_path:
        rel_artifact = args.artifact_rel_path
    else:
        try:
            rel_artifact = str(artifact_path.resolve().relative_to(REPO.resolve())).replace("\\", "/")
        except ValueError:
            rel_artifact = str(artifact_path)
    pointer = {
        "artifact_bytes": artifact_path.stat().st_size,
        "artifact_path": rel_artifact,
        "artifact_sha256": manifest["content_sha256"],
        "builder_commit": (manifest.get("builder") or {}).get("commit"),
        "columns": len(frame.columns),
        "dataset_id": args.dataset_id,
        "dataset_status": manifest["dataset_status"],
        "retrieval": "The artifact is a versioned file at `artifact_path` (or within the local staging root if untracked); verify with scripts/verify_candidate_artifact.py --dataset-id <dataset_id> --root <root>. No network retrieval is required. Do not substitute an artifact from another dataset id.",
        "rows": int(len(frame)),
        "schema": manifest["schema_version"],
        "semantic_contract_version": manifest["semantic_contract_version"],
        "source_snapshot_id": "chembl-snapshot-20261201T075425Z",
        "transformation_version": manifest["transformation_version"],
        "verification": "sha256 of the file must equal artifact_sha256, its byte size must equal artifact_bytes, and the row/column counts recorded in the manifest must match the parquet. A missing or mismatched file is a failure, not a fallback.",
    }
    declaration = {
        "dataset_id": args.dataset_id,
        "evidence": {
            "schema_version": "49 columns: 45 historical candidate columns plus source_action_type, target_family, assay_modality, functional_effect (Phase 3.9.1 G-02/G-03)",
            "semantic_contract_version": "target-family-aware mechanism; explicit assay modality and functional effect separated from mechanism; binding_only only for binding assay + binding constant; source action type preserved verbatim",
            "transformation_version": "implementation that produced these values (Phase 3.9.1 G-02/G-03)",
        },
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "note": (
            "Versioned candidate built by scripts/build_candidate_dataset.py at the recorded "
            "builder commit; historical candidate artifacts remain byte-unchanged."
        ),
        "schema_version": manifest["schema_version"],
        "semantic_contract_version": manifest["semantic_contract_version"],
        "source_snapshot_id": "chembl-snapshot-20261201T075425Z",
        "transformation_version": manifest["transformation_version"],
    }
    pointer_path = staging / "pointer.json"
    declaration_path = staging / "version_declaration.json"
    if pointer_path.exists() or declaration_path.exists():
        raise SystemExit("refusing to overwrite pointer/version_declaration in staging directory")
    pointer_path.write_text(json.dumps(pointer, indent=2, sort_keys=True), encoding="utf-8")
    declaration_path.write_text(json.dumps(declaration, indent=2, sort_keys=True), encoding="utf-8")

    print("\n=== candidate written ===")
    def _rel(p: str) -> str:
        try:
            return str(Path(p).relative_to(REPO)).replace("\\", "/")
        except ValueError:
            return p

    print(f"  parquet  : {_rel(written['parquet'])}")
    print(f"  manifest : {_rel(written['manifest'])}")
    print(f"  sha256   : {written['manifest_body']['content_sha256']}")
    print(f"  rows     : {summary['rows_total']:,}")
    print(f"    with measurement   : {summary['rows_with_measurement']:,}")
    print(f"    without measurement: {summary['rows_without_measurement']:,}")
    print(f"  dispositions:")
    for k, v in sorted(summary["disposition_counts"].items()):
        print(f"    {k:42} {v:>8,}")

    problems = verify_candidate(args.dataset_id, staging)
    print("\n=== verification ===")
    if problems:
        for p in problems:
            print(f"  PROBLEM: {p}")
        return 1
    if per_target_dropped:
        print(f"  quarantined payloads retained across {len(per_target_dropped)} targets")
    print("  manifest and content agree; no label column present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

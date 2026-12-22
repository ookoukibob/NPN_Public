#!/usr/bin/env python3
"""Build the derived Layer A identity index from the frozen artifacts (offline, read-only source).

This script NEVER modifies the frozen cache or candidate artifacts. It writes a new derived
identity index parquet + manifest to the path given by ``--output-dir`` (default:
``data/layer_a_identity_index`` under the repo, which is git-ignored? No: use explicit path;
default is a local derived path that does not overwrite any frozen artifact).

Outputs:
    <output-dir>/identity_index.parquet
    <output-dir>/identity_index.manifest.json

Run from the repository root with the project venv:
    python scripts/build_layer_a_index.py --output-dir data/layer_a_identity_index
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

from np_core.layer_a.evidence import load_cache_records  # noqa: E402
from np_core.layer_a.frozen_source import sha256_file, verify_cache, verify_candidate  # noqa: E402
from np_core.layer_a.index import IdentityIndex  # noqa: E402

DEFAULT_CACHE = REPO / "data" / "cache" / "chembl_activities"
DEFAULT_CACHE_MANIFEST = REPO / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
DEFAULT_CANDIDATE = REPO / "data" / "candidates" / "cns_chembl_candidate_20261215" / "cns_chembl_candidate_20261215.activities.parquet"
DEFAULT_CANDIDATE_MANIFEST = REPO / "data" / "candidates" / "cns_chembl_candidate_20261215" / "cns_chembl_candidate_20261215.manifest.json"
SNAPSHOT_ID = "chembl-snapshot-20261201T075425Z"
EXPECTED_CACHE_SHA = "2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762"
EXPECTED_CANDIDATE_SHA = "ec990d62415955b2a6a87de0ff220a4d71eefd03ddd72987d144c2ba359ef9b1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE_MANIFEST)
    ap.add_argument("--output-dir", type=Path, default=REPO / "data" / "layer_a_identity_index")
    ap.add_argument("--skip-full-verify", action="store_true", help="only for fixture/small inputs; not for frozen artifacts")
    args = ap.parse_args()

    cache_ver = verify_cache(args.cache_dir, args.cache_manifest, expected_snapshot_id=SNAPSHOT_ID)
    cand_ver = verify_candidate(args.candidate, args.candidate_manifest)
    if not args.skip_full_verify:
        if not cache_ver.ok:
            print("CACHE VERIFICATION FAILED:", cache_ver.problems, file=sys.stderr)
            return 2
        if cache_ver.aggregate_sha256 != EXPECTED_CACHE_SHA:
            print("CACHE AGGREGATE MISMATCH:", cache_ver.aggregate_sha256, file=sys.stderr)
            return 2
        if not cand_ver.ok or cand_ver.sha256 != EXPECTED_CANDIDATE_SHA:
            print("CANDIDATE VERIFICATION FAILED:", cand_ver.to_dict(), file=sys.stderr)
            return 2

    from np_core.layer_a.source_audit import (
        audit_cache_molecule_consistency,
        molecule_records_from_cache,
    )

    # Read-only full consistency audit over every activity payload. All observed variants are
    # preserved; no first-seen-wins selection is made.
    audit = audit_cache_molecule_consistency(args.cache_dir)
    print(
        f"audit: {audit['activities_total']} activities, {audit['molecule_ids_audited']} molecules, "
        f"structure_conflicts={audit['structure_conflict_count']}, parent_conflicts={audit['parent_conflict_count']}, "
        f"availability_conflicts={audit['availability_conflict_count']}",
        flush=True,
    )
    audit_dir = out_dir = args.output_dir
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / "source_consistency_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    records, _file_map, stats = load_cache_records(args.cache_dir)
    molecules = molecule_records_from_cache(args.cache_dir, audit=audit)
    print(f"cache: {len(records)} activities, {len(molecules)} unique molecule IDs", flush=True)

    source_prov = {
        "snapshot_id": SNAPSHOT_ID,
        "source_consistency_audit": {
            "audit_version": audit["audit_version"],
            "audit_file_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            "activities_total": audit["activities_total"],
            "molecule_ids_audited": audit["molecule_ids_audited"],
            "structure_conflict_count": audit["structure_conflict_count"],
            "parent_conflict_count": audit["parent_conflict_count"],
            "availability_conflict_count": audit["availability_conflict_count"],
        },
        "cache_dir": str(args.cache_dir),
        "cache_files": stats["files"],
        "cache_activities": stats["activities"],
        "cache_content_sha256": cache_ver.aggregate_sha256,
        "cache_manifest_sha256": cache_ver.manifest_sha256,
        "cache_manifest_path": str(args.cache_manifest),
        "candidate_path": str(args.candidate),
        "candidate_sha256": cand_ver.sha256,
        "candidate_manifest_sha256": sha256_file(args.candidate_manifest),
        "candidate_rows": cand_ver.rows,
    }
    index = IdentityIndex.build_from_molecule_records(molecules, source_provenance=source_prov)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index.save_parquet(
        out_dir / "identity_index.parquet",
        out_dir / "identity_index.manifest.json",
    )
    print(json.dumps({"outputs": index.manifest["outputs"], "counts": index.manifest["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

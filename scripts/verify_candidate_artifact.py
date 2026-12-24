"""Verify a persisted candidate artifact against its full metadata chain.

Fail-closed: a missing artifact, pointer, manifest or version declaration, a wrong
size, a digest mismatch, a column/row disagreement, an unsupported version axis or a
semantic-contract violation is a failure. There is no fallback to another copy and
no download from a mutable upstream source.

    python scripts/verify_candidate_artifact.py --dataset-id <dataset_id>
    python scripts/verify_candidate_artifact.py --dataset-id <dataset_id> --root data/candidates

The implementation delegates to the shared ``np_core.bench.candidate_reconstruction``
verifier (``verify_candidate`` / ``verification_report``) so the CLI cannot drift
from the library contract. ``--dataset-id`` is required: there is no implicit
default dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

CANDIDATES = REPO / "data" / "candidates"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify a candidate artifact chain (parquet -> pointer -> manifest -> version declaration)."
    )
    ap.add_argument("--dataset-id", required=True,
                    help="explicit candidate dataset id (no default)")
    ap.add_argument("--root", default=str(CANDIDATES),
                    help="root directory containing <dataset_id>/ or the dataset directory itself")
    args = ap.parse_args()

    from np_core.bench.candidate_reconstruction import verify_candidate, verification_report

    root = Path(args.root)
    report = verification_report(args.dataset_id, root)
    problems = verify_candidate(args.dataset_id, root)

    print(f"dataset      : {args.dataset_id}")
    print(f"root         : {root}")
    print(f"candidate_dir: {report.get('candidate_dir')}")
    art = report.get("artifact") or {}
    print(f"artifact     : {report.get('paths', {}).get('artifact')}")
    if art.get("exists"):
        print(f"  bytes      : {art.get('bytes')}")
        print(f"  sha256     : {art.get('sha256')}")
        if "rows" in art:
            print(f"  rows       : {art.get('rows')}")
            print(f"  columns    : {art.get('columns')}")
    else:
        print("  ARTIFACT MISSING")

    manifest = report.get("manifest")
    manifest_path = report.get("paths", {}).get("manifest")
    if manifest is not None and Path(manifest_path).exists():
        import hashlib
        print(f"manifest     : {manifest_path}")
        print(f"  sha256     : {hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()}")
        print(f"  dataset_id : {manifest.get('dataset_id')}")
        print(f"  builder    : {(manifest.get('builder') or {}).get('commit')}")
        print(f"  status     : {manifest.get('dataset_status')}")
    else:
        print(f"manifest     : {manifest_path} (missing or unreadable)")

    ptr = report.get("pointer")
    print(f"pointer      : {report.get('paths', {}).get('pointer')}")
    if ptr is not None:
        print(f"  sha256     : {ptr.get('artifact_sha256')}")
        print(f"  rows       : {ptr.get('rows')}, columns: {ptr.get('columns')}")
    else:
        print("  pointer missing or unreadable")

    decl = report.get("version_declaration")
    print(f"declaration  : {report.get('paths', {}).get('version_declaration')}")
    if decl is not None:
        print(f"  manifest_sha256: {decl.get('manifest_sha256')}")

    versions = report.get("versions") or {}
    print("versions:")
    for key in ("schema_version", "semantic_contract_version", "transformation_version"):
        print(f"  {key}: {versions.get(key)}")
    compat = report.get("compatibility")
    if compat is not None:
        print(f"compatibility: readable={compat.get('readable')} problems={compat.get('problems')}")

    endpoint_contract = report.get("endpoint_contract")
    if endpoint_contract:
        acq = endpoint_contract.get("source_acquisition_filter") or {}
        print("endpoint contract:")
        print(f"  acquisition filter: {acq.get('standard_types')}")
        print(f"  candidate filter  : {(endpoint_contract.get('candidate_stage_endpoint_filter') or {}).get('mode')}")
        parser_eps = endpoint_contract.get("parser_supported_endpoints")
        print(f"  parser supported  : {parser_eps.get('endpoints') if isinstance(parser_eps, dict) else parser_eps}")

    if problems:
        for p in problems:
            print(f"  FAIL: {p}")
        print("VERIFICATION FAILED")
        return 1

    print(f"  OK artifact: {ptr.get('artifact_path') if ptr else report.get('paths', {}).get('artifact')}")
    print(f"  OK sha256  : {art.get('sha256')}")
    print(f"  OK bytes   : {art.get('bytes'):,}" if art.get("bytes") is not None else "  OK bytes   : n/a")
    print(f"  OK rows    : {art.get('rows'):,}  columns: {art.get('columns')}" if art.get("rows") is not None else "  OK rows    : n/a")
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

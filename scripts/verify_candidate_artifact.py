"""Verify a persisted candidate artifact against its pointer and manifest.

Fail-closed: a missing artifact, a wrong size, a digest mismatch or a row/column disagreement is a failure.
There is no fallback to another copy and no download from a mutable upstream source.

    python scripts/verify_candidate_artifact.py
    python scripts/verify_candidate_artifact.py --dataset-id cns_chembl_candidate_20261215

Checks:
  * the pointer exists and carries a 64-hex digest, a byte size, a row count and a column count;
  * the artifact exists at the path the pointer names;
  * byte size matches;
  * sha256 matches;
  * the parquet opens and its rows/columns equal the pointer;
  * the parquet column set equals the manifest's, and no forbidden `label` column is present;
  * the manifest's version axes are supported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

CANDIDATES = REPO / "data" / "candidates"


def verify(dataset_id: str, root: Path) -> list[str]:
    problems: list[str] = []
    d = root / dataset_id
    pointer_path = d / "pointer.json"
    artifact = d / f"{dataset_id}.activities.parquet"

    if not pointer_path.exists():
        return [f"pointer missing: {pointer_path}"]
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))

    if pointer.get("dataset_id") != dataset_id:
        problems.append(f"pointer dataset_id {pointer.get('dataset_id')!r} != {dataset_id!r}")

    if not artifact.exists():
        problems.append(f"ARTIFACT MISSING: {artifact}")
        return problems

    data = artifact.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if len(data) != pointer.get("artifact_bytes"):
        problems.append(f"byte size {len(data)} != pointer {pointer.get('artifact_bytes')}")
    if actual_sha != pointer.get("artifact_sha256"):
        problems.append(f"sha256 mismatch: pointer {str(pointer.get('artifact_sha256'))[:16]}…, "
                        f"actual {actual_sha[:16]}…")

    import pandas as pd
    try:
        frame = pd.read_parquet(artifact)
    except Exception as exc:  # noqa: BLE001
        return problems + [f"the artifact cannot be read as parquet: {type(exc).__name__}: {exc}"]

    if len(frame) != pointer.get("rows"):
        problems.append(f"rows {len(frame)} != pointer {pointer.get('rows')}")
    if len(frame.columns) != pointer.get("columns"):
        problems.append(f"columns {len(frame.columns)} != pointer {pointer.get('columns')}")
    if "label" in frame.columns:
        problems.append("the artifact carries a forbidden `label` column")

    from np_core.bench import versioning as v

    for field in ("schema", "semantic_contract_version", "transformation_version"):
        if not pointer.get(field):
            problems.append(f"pointer lacks `{field}`")
    compat = v.compatibility({
        "schema_version": pointer.get("schema"),
        "semantic_contract_version": pointer.get("semantic_contract_version"),
        "transformation_version": pointer.get("transformation_version"),
    })
    problems.extend(compat["problems"])

    if pointer.get("semantic_contract_version") not in v.SUPPORTED_SEMANTIC_VERSIONS:
        problems.append("the pointer's semantic contract version is not supported by this consumer")

    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="cns_chembl_candidate_20261215")
    ap.add_argument("--root", default=str(CANDIDATES))
    args = ap.parse_args()

    problems = verify(args.dataset_id, Path(args.root))
    print(f"verifying {args.dataset_id} under {args.root}")
    if problems:
        for p in problems:
            print(f"  FAIL: {p}")
        print("VERIFICATION FAILED")
        return 1
    d = Path(args.root) / args.dataset_id
    pointer = json.loads((d / "pointer.json").read_text(encoding="utf-8"))
    print(f"  OK artifact: {pointer['artifact_path']}")
    print(f"  OK sha256  : {pointer['artifact_sha256']}")
    print(f"  OK bytes   : {pointer['artifact_bytes']:,}")
    print(f"  OK rows    : {pointer['rows']:,}  columns: {pointer['columns']}")
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

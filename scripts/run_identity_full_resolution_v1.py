"""Full-population identity resolution driver (Phase 3.9.5).

Reads the frozen persisted identity index, writes a compact molecule-rows JSON, runs the existing
Layer A resolver in resumable chunks (worker processes load the index once each), and aggregates
chunk outputs into deterministic JSONL + manifest.

Usage:
  python -B scripts/run_identity_full_resolution_v1.py --output-dir <dir> [--chunk-size 500]
      [--workers 2] [--limit 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

import pandas as pd  # noqa: E402

from np_core.evidence_validation.identity_full_resolution import (  # noqa: E402
    aggregate_chunks,
    run_full_resolution,
)

DEFAULT_INDEX = ROOT / "data" / "layer_a_identity_index" / "identity_index.parquet"
DEFAULT_INDEX_MANIFEST = ROOT / "data" / "layer_a_identity_index" / "identity_index.manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--index-manifest", type=Path, default=DEFAULT_INDEX_MANIFEST)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    index_sha = _sha256(args.index)
    rows_path = out / "molecule_rows.json"
    if not args.aggregate_only:
        if not rows_path.exists():
            frame = pd.read_parquet(
                args.index,
                columns=["molecule_id", "status", "raw_canonical_smiles", "parent_molecule_id"],
            )
            records = [
                {
                    "molecule_id": str(row["molecule_id"]),
                    "status": str(row["status"]),
                    "raw_canonical_smiles": (
                        row["raw_canonical_smiles"]
                        if isinstance(row["raw_canonical_smiles"], str)
                        else None
                    ),
                    "parent_molecule_id": (
                        str(row["parent_molecule_id"])
                        if row["parent_molecule_id"] is not None
                        and str(row["parent_molecule_id"]) != "nan"
                        else None
                    ),
                }
                for row in frame.to_dict("records")
            ]
            del frame
            if args.limit:
                records = records[: args.limit]
            rows_path.write_text(
                json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
        with rows_path.open(encoding="utf-8") as fh:
            total_rows = len(json.load(fh))
        result = run_full_resolution(
            rows_path=str(rows_path),
            index_path=str(args.index),
            manifest_path=str(args.index_manifest),
            output_dir=str(out),
            chunk_size=args.chunk_size,
            workers=args.workers,
        )
        print(json.dumps({"run": result, "total_rows": total_rows, "index_sha256": index_sha}, indent=1))
    total_rows = len(json.loads(rows_path.read_text(encoding="utf-8")))
    summary = aggregate_chunks(
        chunk_dir=str(out / "chunks"),
        total_molecules=total_rows,
        input_index_sha256=index_sha,
        out_records_path=str(out / "identity_resolution_records.jsonl"),
        out_manifest_path=str(out / "identity_resolution_manifest.json"),
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

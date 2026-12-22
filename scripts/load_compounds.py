"""Populate the compound identity table from the built dataset.

Separate from `load_evidence.py` because it reads the dataset's compound table rather
than re-parsing 92 k SMILES: the dataset build already canonicalised every structure
and recorded the result, so re-standardizing would produce the same answer more slowly.

Usage
-----
    python scripts/load_compounds.py --dataset-id cns_chembl_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.store.sqlite_store import EvidenceStore  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
DB = ROOT / "data" / "np_core.sqlite"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="cns_chembl_v1")
    args = ap.parse_args()

    manifest_path = DATASETS / f"{args.dataset_id}.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    compound_path = DATASETS / manifest["compound_file"]
    df = pd.read_parquet(compound_path)
    print(f"compound table: {len(df):,} rows from {compound_path.name}")

    store = EvidenceStore(DB)
    t0 = time.time()
    n = store.upsert_compounds_from_dataset(
        df.to_dict(orient="records"), dataset_id=args.dataset_id
    )
    stats = store.stats()
    store.close()
    print(f"inserted {n:,} compound identities in {time.time() - t0:.1f}s")
    print(f"store: {stats.to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

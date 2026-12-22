"""Load the CNS evidence records into the SQLite evidence store.

Why this is a separate step from building the dataset
-----------------------------------------------------
The dataset build produces analytical artifacts (Parquet matrices + manifest) for
training. The evidence store is the *query surface* the API reads at request time:
"what measurements do we hold for this compound at this target?".

They are separate because they answer different questions and have different update
cadences — but they must contain the same records, derived from the same cached
ChEMBL payloads, with the same deterministic ids. Running this script twice is a
no-op (upserts are keyed by `evidence_id`).

Usage
-----
    python scripts/load_evidence.py
    python scripts/load_evidence.py --limit-targets 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.chembl import ingest_target  # noqa: E402
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

CACHE = ROOT / "data" / "cache" / "chembl_activities"
REGISTRY = ROOT / "data" / "targets" / "cns_targets.json"
DB = ROOT / "data" / "np_core.sqlite"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-target", type=int, default=1000)
    ap.add_argument("--limit-targets", type=int, default=None)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    registry = TargetRegistry.load(REGISTRY)
    targets = [r for r in registry if r.chembl_target_id]
    if args.limit_targets:
        targets = targets[: args.limit_targets]

    store = EvidenceStore(DB)
    store.upsert_targets(registry.records, registry_version=registry.version)

    t0 = time.time()
    total = 0
    compounds: set[str] = set()
    failures: list[dict[str, str]] = []

    for i, target in enumerate(targets, 1):
        try:
            records, report = ingest_target(
                target_id=target.target_id,
                chembl_target_id=target.chembl_target_id or "",
                cache_dir=CACHE,
                max_records=args.per_target,
                refresh=args.refresh,
            )
        except Exception as exc:
            failures.append({"target_id": target.target_id, "reason": str(exc)})
            continue
        if not records:
            continue
        store.upsert_experimental(records)
        total += len(records)
        compounds.update(r.compound_id for r in records)
        if i % 10 == 0:
            print(
                f"[{i}/{len(targets)}] {total:,} records, {len(compounds):,} compounds "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )

    stats = store.stats()
    store.set_meta("evidence_loaded_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    store.close()

    print(f"\nloaded {total:,} evidence records for {len(compounds):,} compounds "
          f"in {time.time() - t0:.0f}s")
    print(f"store: {stats.to_dict()}")
    if failures:
        print(f"failed targets ({len(failures)}):")
        for f in failures[:10]:
            print(f"  {f['target_id']}: {f['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

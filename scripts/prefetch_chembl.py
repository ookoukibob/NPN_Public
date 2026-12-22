"""Parallel ChEMBL activity prefetch.

The dataset builder is deliberately sequential and resumable; this prefetcher fills
the same cache in parallel so a full build does not spend hours waiting on HTTP.
Both processes write the *same* cache key scheme, so the builder simply finds the
files already present and does no network I/O.

Usage
-----
    python scripts/prefetch_chembl.py --per-target 800 --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.targets.registry import TargetRegistry  # noqa: E402

CACHE = ROOT / "data" / "cache" / "chembl_activities"
REGISTRY = ROOT / "data" / "targets" / "cns_targets.json"
API = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
TYPES = ["Ki", "Kd", "IC50", "EC50"]


def fetch_one(chembl_target_id: str, *, limit: int, page_size: int, tries: int = 4) -> dict:
    import requests

    cache_path = CACHE / f"chembl_act_{chembl_target_id}_{'_'.join(TYPES)}_0_{page_size}.json"
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return {"target": chembl_target_id, "status": "cached",
                    "activities": len(payload.get("activities") or [])}
        except json.JSONDecodeError:
            cache_path.unlink(missing_ok=True)

    params = {
        "target_chembl_id": chembl_target_id,
        "standard_type__in": ",".join(TYPES),
        "limit": min(page_size, limit),
        "offset": 0,
        "format": "json",
    }
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, timeout=120,
                             headers={"User-Agent": "np-core/0.1 (research; non-commercial)"})
            if r.status_code == 200:
                payload = r.json()
                CACHE.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
                return {"target": chembl_target_id, "status": "fetched",
                        "activities": len(payload.get("activities") or [])}
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except Exception as exc:
            last = str(exc)
        time.sleep(1.5 * (attempt + 1))
    return {"target": chembl_target_id, "status": "failed", "error": last}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-target", type=int, default=800)
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit-targets", type=int, default=None)
    args = ap.parse_args()

    registry = TargetRegistry.load(REGISTRY)
    ids = [r.chembl_target_id for r in registry if r.chembl_target_id]
    seen: list[str] = []
    for i in ids:
        if i not in seen:
            seen.append(i)
    if args.limit_targets:
        seen = seen[: args.limit_targets]
    print(f"prefetching {len(seen)} ChEMBL targets with {args.workers} workers")

    t0 = time.time()
    ok = failed = cached = 0
    total_acts = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_one, tid, limit=args.per_target, page_size=args.page_size): tid
            for tid in seen
        }
        for n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            if res["status"] == "failed":
                failed += 1
                print(f"  [{n}/{len(seen)}] {res['target']} FAILED: {res.get('error')}")
            else:
                if res["status"] == "cached":
                    cached += 1
                else:
                    ok += 1
                total_acts += res["activities"]
                if n % 10 == 0:
                    print(f"  [{n}/{len(seen)}] {res['target']}: {res['activities']} activities "
                          f"({time.time() - t0:.0f}s elapsed)")

    print(f"\nfetched={ok} cached={cached} failed={failed} activities={total_acts} "
          f"in {time.time() - t0:.0f}s")
    return 0 if failed < len(seen) else 1


if __name__ == "__main__":
    raise SystemExit(main())

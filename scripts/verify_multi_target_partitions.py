"""Verify every cohort partition, reading the registry so this cannot drift from the contracts.

An earlier version hardcoded query names and silently kept checking v2 after eligibility moved to a
stratified v3 - it reported "ALL PARTITIONS EXACT" while the real cohorts used different queries. The
registry is now the single source of which query defines each cohort.
"""
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, "services/np-core")
os.environ.setdefault(
    "NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

import psycopg

from np_core.benchmarks.patterns import cohort_params
from np_core.db import query

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
ROOT = Path(__file__).resolve().parents[1]


# Every check appends here; the process exits non-zero if it is non-empty.
VIOLATIONS: list[str] = []


def check(condition: bool, message: str) -> bool:
    if not condition:
        VIOLATIONS.append(message)
    return bool(condition)
OUT = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"

reg = yaml.safe_load(
    (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
    .read_text(encoding="utf-8"))

results = {}
for c in reg["candidates"]:
    if c.get("status") not in ("ready", "exploratory"):
        continue
    cid, tid = c["candidate_id"], c["target_id"]
    print("=" * 78)
    print(f"{cid}  query={c['canonical_query']}  context={c.get('default_assay_context')}")

    params = cohort_params(S, assay_context=c.get("default_assay_context"))
    e = query.run_query(c["canonical_query"], params)
    x = query.run_query(c["exclusion_query"], params)

    with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT source_activity_id FROM npn.source_activity"
            " WHERE snapshot_id=%s AND target_id=%s", (S, tid))
        cand = {r[0] for r in cur.fetchall()}

    E = set(e.frame["source_activity_id"].astype(str))
    X = set(x.frame["source_activity_id"].astype(str))
    dup = len(x.frame) - int(x.frame["source_activity_id"].astype(str).nunique())
    unresolved = int((x.frame["exclusion_reason"] == "UNRESOLVED").sum()) if len(x.frame) else 0
    ok = (E | X) == cand and not (E & X) and dup == 0 and unresolved == 0

    print(f"  candidate {len(cand):,}  eligible {len(E):,}  excluded {len(X):,}  "
          f"sum {len(E)+len(X):,}")
    print(f"  overlap {len(E & X)}  missing {len(cand-(E|X))}  dup {dup}  "
          f"UNRESOLVED {unresolved}  EXACT {ok}")
    if len(x.frame):
        for k, v in x.frame["exclusion_reason"].value_counts().items():
            print(f"    {k:34} {v:>7,}")

    results[cid] = {
        "target_id": tid,
        "query": c["canonical_query"],
        "exclusion_query": c["exclusion_query"],
        "assay_context": c.get("default_assay_context"),
        "candidate_universe": len(cand),
        "eligible": len(E),
        "excluded": len(X),
        "partition_exact": bool(ok),
        "overlap": len(E & X),
        "missing": len(cand - (E | X)),
        "duplicate_exclusion_rows": dup,
        "unresolved": unresolved,
        "exclusion_reasons": {k: int(v) for k, v in
                              x.frame["exclusion_reason"].value_counts().items()}
        if len(x.frame) else {},
        "query_versions": {
            "eligible": {"name": c["canonical_query"], "version": e.version,
                         "sha256": e.sql_sha256},
            "exclusions": {"name": c["exclusion_query"], "version": x.version,
                           "sha256": x.sql_sha256},
        },
    }

print()
for _cid, _v in results.items():
    check(_v["partition_exact"], f"{_cid}: partition is not exact")
    check(not _v.get("overlap"), f"{_cid}: eligible and excluded overlap")
    check(not _v.get("missing"), f"{_cid}: candidates are missing from the partition")
    check(not _v.get("duplicate_exclusion_rows"), f"{_cid}: duplicated rows in the partition")
    check(not _v.get("unresolved"), f"{_cid}: UNRESOLVED dispositions remain")
check(len(results) == 3, f"verified {len(results)} cohorts, expected 3")
print("ALL PARTITIONS EXACT:", all(v["partition_exact"] for v in results.values()))


# ---- verdict -------------------------------------------------------------------------
if VIOLATIONS:
    print()
    (OUT / "partition_verification.json").write_text(
        json.dumps({"verification_failed": True, "violations": VIOLATIONS}, indent=2),
        encoding="utf-8")
    print(f"VERIFICATION FAILED — {len(VIOLATIONS)} violation(s):")
    for _v in VIOLATIONS:
        print(f"  - {_v}")
    sys.exit(1)
print()
(OUT / "partition_verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("VERIFICATION PASSED")
sys.exit(0)

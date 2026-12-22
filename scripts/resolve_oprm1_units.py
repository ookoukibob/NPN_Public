

def _oprm1_exclusion_query() -> str:
    """The registry's current OPRM1 exclusion query name.

    Reading it from the registry rather than naming a version here is what keeps executable
    verification from drifting when the canonical definition is versioned again.
    """
    import yaml

    reg = yaml.safe_load(
        (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
        .read_text(encoding="utf-8"))
    return next(c for c in reg["candidates"]
                if c["candidate_id"] == "oprm1_ki")["exclusion_query"]
"""Stage D resolution: the OPRM1 636/637 difference, proved by ID.

Initial hypothesis (one activity with two labels) was WRONG - there are zero multi-label activities in
the 'other' stratum. Comparing ID sets found the actual cause:

    activity 23363984   assay CHEMBL4880042   "GPCRScan assay: inhibition of MOR"
    value = 1e9 nM, pKi = 0.0

The stratum is evaluated BEFORE the potency floor. So this activity is classified 'other' by the
description, appears in the exclusion ledger as other_assay_context, but is absent from a population
count that also applies `pIC50/pKi > 0`.

Two different queries, two legitimately different populations:

  636  = activities in the 'other' context stratum that ALSO pass the potency floor
  637  = activities excluded from the displacement cohort because their context is 'other',
         regardless of potency

The exclusion ledger's ordering is correct: context explains why the record is not in the displacement
cohort, and potency is irrelevant to that explanation. The registry figure was the one that needed
qualifying, not the ledger.
"""
import json
import os
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]


# Every check appends here; the process exits non-zero if it is non-empty.
VIOLATIONS: list[str] = []


def check(condition: bool, message: str) -> bool:
    if not condition:
        VIOLATIONS.append(message)
    return bool(condition)
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault(
    "NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

from np_core.benchmarks.patterns import cohort_params
from np_core.db import query

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
OUT = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"

# --- population 1: context stratum with the potency floor applied -------------------------
with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
    cur.execute(
        "SELECT DISTINCT l.source_activity_id"
        " FROM npn.atomic_label l"
        " JOIN npn.source_activity a ON a.snapshot_id=l.snapshot_id"
        "   AND a.source_activity_id=l.source_activity_id"
        " JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
        "   AND sa.assay_chembl_id=l.assay_chembl_id"
        " WHERE l.snapshot_id=%s AND l.target_id='TGT_OPRM1_HUMAN' AND l.endpoint='ki'"
        "   AND a.qualifier='=' AND a.value_nm>0 AND l.potency_log10_nm IS NOT NULL"
        "   AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation)='')"
        "   AND l.assay_type <> 'A' AND l.potency_log10_nm > 0"
        "   AND NOT (sa.description ILIKE %s OR sa.description ILIKE %s"
        "            OR sa.description ILIKE %s)",
        (S, "%displac%", "%radioligand%", "%binding assay%"))
    with_floor = {r[0] for r in cur.fetchall()}

    # --- same, WITHOUT the potency floor ------------------------------------------------
    cur.execute(
        "SELECT DISTINCT l.source_activity_id"
        " FROM npn.atomic_label l"
        " JOIN npn.source_activity a ON a.snapshot_id=l.snapshot_id"
        "   AND a.source_activity_id=l.source_activity_id"
        " JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
        "   AND sa.assay_chembl_id=l.assay_chembl_id"
        " WHERE l.snapshot_id=%s AND l.target_id='TGT_OPRM1_HUMAN' AND l.endpoint='ki'"
        "   AND a.qualifier='=' AND a.value_nm>0 AND l.potency_log10_nm IS NOT NULL"
        "   AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation)='')"
        "   AND l.assay_type <> 'A'"
        "   AND NOT (sa.description ILIKE %s OR sa.description ILIKE %s"
        "            OR sa.description ILIKE %s)",
        (S, "%displac%", "%radioligand%", "%binding assay%"))
    without_floor = {r[0] for r in cur.fetchall()}

x = query.run_query(_oprm1_exclusion_query(),
                    cohort_params(S, assay_context="displacement"))
ledger = set(x.frame.loc[x.frame["exclusion_reason"] == "other_assay_context",
                         "source_activity_id"].astype(str))

check(len(with_floor) == 636, f"with-floor is {len(with_floor)}, expected 636")
print(f"  'other' with potency floor    : {len(with_floor):,}")
check(len(without_floor) == 637, f"without-floor is {len(without_floor)}, expected 637")
print(f"  'other' without potency floor : {len(without_floor):,}")
print(f"  exclusion ledger other_ctx    : {len(ledger):,}")
print()
check(ledger == without_floor,
      "the exclusion ledger does not equal the no-floor population")
print(f"  ledger == without_floor : {ledger == without_floor}")
check(sorted(without_floor - with_floor, key=int) == ["23363984"],
      f"the floor drops {sorted(without_floor - with_floor, key=int)}, expected ['23363984']")
print(f"  difference (floor drops) : {sorted(without_floor - with_floor, key=int)}")

resolution = {
    "with_potency_floor": len(with_floor),
    "without_potency_floor": len(without_floor),
    "exclusion_ledger": len(ledger),
    "ledger_equals_without_floor": bool(ledger == without_floor),
    "activities_dropped_by_floor": sorted(without_floor - with_floor, key=int),
    "explanation": (
        "The two figures are different populations, not a defect. 636 counts activities in the "
        "'other' context stratum that ALSO pass the potency floor (pKi > 0). 637 counts activities "
        "excluded from the displacement cohort for having the 'other' context, regardless of "
        "potency. The single difference is activity 23363984 (CHEMBL4880042, 'GPCRScan assay: "
        "inhibition of MOR', Ki = 1e9 nM, pKi = 0.0), which the stratum places in 'other' and the "
        "potency rule separately disqualifies. The exclusion ledger applies context before potency "
        "because context is the reason the record is not in the displacement cohort; potency is "
        "irrelevant to that reason."
    ),
}

# Confirm the single activity's fields.
with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
    cur.execute(
        "SELECT a.endpoint, a.qualifier, a.value_nm, l.potency_log10_nm, sa.assay_chembl_id,"
        "       sa.description"
        " FROM npn.atomic_label l"
        " JOIN npn.source_activity a ON a.snapshot_id=l.snapshot_id"
        "   AND a.source_activity_id=l.source_activity_id"
        " LEFT JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
        "   AND sa.assay_chembl_id=l.assay_chembl_id"
        " WHERE l.snapshot_id=%s AND l.source_activity_id='23363984'", (S,))
    row = cur.fetchone()
if row:
    resolution["single_difference_record"] = {
        "source_activity_id": "23363984",
        "assay_chembl_id": row[4],
        "description": row[5],
        "value_nm": float(row[2]),
        "potency_log10_nm": float(row[3]),
    }

(OUT / "oprm1_636_637_resolution.json").write_text(
    json.dumps(resolution, indent=2), encoding="utf-8")
print()
print("written:", OUT / "oprm1_636_637_resolution.json")


# ---- verdict -------------------------------------------------------------------------
if VIOLATIONS:
    print()
    print(f"VERIFICATION FAILED — {len(VIOLATIONS)} violation(s):")
    for _v in VIOLATIONS:
        print(f"  - {_v}")
    sys.exit(1)
print()
print("VERIFICATION PASSED")
sys.exit(0)

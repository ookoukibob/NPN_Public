"""Cross-check the diagnostic 155/481 partition against CANONICAL OPRM1 membership.

`reconcile_oprm1_sets.py` builds its `other` population with its OWN SQL. A count that happens to
match a canonical query is not proof that the two define the same set - so this script intersects
the diagnostic sets with the canonical ones and reports set equality, not arithmetic equality.

Sets compared:

  canonical_other      the canonical query with assay_context='other'          -> 636
  ledger_other         exclusions_v4 rows with reason other_assay_context      -> 637
  other_with_floor     the diagnostic query with the potency floor             -> 636
  other_no_floor       the diagnostic query without the floor                  -> 637
  names_radiolabel     descriptions containing [3H] or [125I]                  -> 155
  names_none           descriptions containing neither                         -> 481

Required: canonical_other == other_with_floor (exact set equality, not just count), and
ledger_other - canonical_other == {23363984}.
"""
import os
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

import yaml

from np_core.benchmarks.patterns import cohort_params
from np_core.db import query

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]

VIOLATIONS: list[str] = []


def check(condition: bool, message: str) -> bool:
    if not condition:
        VIOLATIONS.append(message)
    return bool(condition)


def registry_candidate(cid: str) -> dict:
    reg = yaml.safe_load(
        (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
        .read_text(encoding="utf-8"))
    return next(c for c in reg["candidates"] if c["candidate_id"] == cid)


# ---- canonical sets ---------------------------------------------------------------
c = registry_candidate("oprm1_ki")
canonical_other = set(
    query.run_query(c["canonical_query"], cohort_params(S, assay_context="other"))
    .frame["source_activity_id"].astype(str))

ledger = query.run_query(c["exclusion_query"],
                         cohort_params(S, assay_context="displacement")).frame
ledger_other = set(ledger.loc[ledger["exclusion_reason"] == "other_assay_context",
                             "source_activity_id"].astype(str))

# ---- diagnostic sets (own SQL, deliberately independent) ---------------------------
CLASSIFIER = ["%displac%", "%radioligand%", "%binding assay%"]
TRACER = ["%[3H]%", "%[125I]%"]

BASE = (
    "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
    " FROM npn.atomic_label l"
    " JOIN npn.source_activity a ON a.snapshot_id=l.snapshot_id"
    "   AND a.source_activity_id=l.source_activity_id"
    " JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
    "   AND sa.assay_chembl_id=l.assay_chembl_id"
    " WHERE l.snapshot_id=%s AND l.target_id='TGT_OPRM1_HUMAN' AND l.endpoint='ki'"
    "   AND a.qualifier='=' AND a.value_nm>0 AND l.potency_log10_nm IS NOT NULL"
    "   AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation)='')"
    "   AND l.assay_type <> 'A'"
)


def ors(n: int) -> str:
    return " OR ".join(["sa.description ILIKE %s"] * n)


def fetch(extra: str, params: list) -> list[tuple]:
    with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(BASE + f" AND NOT ({ors(len(CLASSIFIER))})" + extra,
                    (S, *CLASSIFIER, *params))
        return cur.fetchall()


floor_rows = fetch(" AND l.potency_log10_nm > 0", [])
nofloor_rows = fetch("", [])
tracer_rows = fetch(f" AND ({ors(2)}) AND l.potency_log10_nm > 0", TRACER)
none_rows = fetch(f" AND NOT ({ors(2)}) AND l.potency_log10_nm > 0", TRACER)

other_with_floor = {r[0] for r in floor_rows}
other_no_floor = {r[0] for r in nofloor_rows}
names_radiolabel = {r[0] for r in tracer_rows}
names_none = {r[0] for r in none_rows}

floor_assays = {r[1] for r in floor_rows if r[1]}
tracer_assays = {r[1] for r in tracer_rows if r[1]}
none_assays = {r[1] for r in none_rows if r[1]}
nofloor_assays = {r[1] for r in nofloor_rows if r[1]}

# ---- report -----------------------------------------------------------------------
print("=" * 78)
print("Canonical vs diagnostic cross-check (SET equality, not count equality)")
print("=" * 78)
print(f"  canonical 'other' (query)     : {len(canonical_other):>4} activities")
print(f"  diagnostic 'other' (own SQL)  : {len(other_with_floor):>4} activities, "
      f"{len(floor_assays)} assays")
print(f"  exclusion ledger other_ctx    : {len(ledger_other):>4} activities")
print(f"  ledger without floor          : {len(other_no_floor):>4} activities, "
      f"{len(nofloor_assays)} assays")
print()
print(f"  canonical == diagnostic : {canonical_other == other_with_floor}")
print(f"  ledger - canonical      : {sorted(ledger_other - canonical_other, key=int)}")
print(f"  tracer | none == other  : {names_radiolabel | names_none == other_with_floor}")
print(f"  tracer & none == empty  : {not (names_radiolabel & names_none)}")
print()
print(f"  names_radiolabel : {len(names_radiolabel):>4} activities, {len(tracer_assays)} assays")
print(f"  names_none       : {len(names_none):>4} activities, {len(none_assays)} assays")

check(canonical_other == other_with_floor,
      "the diagnostic 'other' population is NOT the canonical 'other' population")
check(len(canonical_other) == 636, f"canonical 'other' is {len(canonical_other)}, expected 636")
check(len(ledger_other) == 637, f"ledger other_assay_context is {len(ledger_other)}, expected 637")
check(ledger_other - canonical_other == {"23363984"},
      f"ledger - canonical is {sorted(ledger_other - canonical_other)}, expected {{'23363984'}}")
check(canonical_other <= ledger_other, "canonical 'other' is not contained in the ledger set")
check(names_radiolabel | names_none == other_with_floor,
      "tracer + none does not cover the 'other' stratum")
check(not (names_radiolabel & names_none), "tracer and none overlap")
check(len(names_radiolabel) == 155,
      f"names_radiolabel is {len(names_radiolabel)}, expected 155")
check(len(names_none) == 481, f"names_none is {len(names_none)}, expected 481")
check(len(floor_assays) == 136, f"'other' assay count is {len(floor_assays)}, expected 136")
check(len(tracer_assays) == 24, f"tracer assay count is {len(tracer_assays)}, expected 24")
check(len(none_assays) == 112, f"none assay count is {len(none_assays)}, expected 112")
check(len(nofloor_assays) == 136, f"no-floor assay count is {len(nofloor_assays)}, expected 136")

print()
if VIOLATIONS:
    print(f"VERIFICATION FAILED — {len(VIOLATIONS)} violation(s):")
    for v in VIOLATIONS:
        print(f"  - {v}")
    sys.exit(1)
print("VERIFICATION PASSED")
sys.exit(0)

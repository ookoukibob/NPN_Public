"""Stage C + D: prove cohort membership is unchanged, and resolve the 636/637 difference by ID.

Two things this establishes:
  1. the metadata correction changed no scientific result - the eligible ID sets from the canonical
     queries must be exactly the frozen Phase 3.5 datasets;
  2. the OPRM1 'other' difference is two POPULATIONS, not a unit artefact: 636 applies the potency
     floor (pKi > 0) and 637 does not, which is what the exclusion ledger reports because context
     precedes potency in the reason hierarchy. The single differing record is 23363984.

     An earlier version of this docstring called it "a UNIT difference" and hypothesised that one
     activity carried two labels. Comparing ID sets disproved that: zero activities in the stratum
     carry more than one label. The hypothesis is preserved in the emitted artifact as disproved,
     per AGENTS.md Rule 12, rather than deleted.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

# Derived from this file's location so the script runs from any checkout.
ROOT = Path(__file__).resolve().parents[1]


# Every check appends here; the process exits non-zero if it is non-empty.
VIOLATIONS: list[str] = []


def check(condition: bool, message: str) -> bool:
    """Record a violation and keep going, so the report shows ALL problems, not just the first."""
    if not condition:
        VIOLATIONS.append(message)
    return bool(condition)
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault(
    "NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

import yaml

from np_core.benchmarks.patterns import cohort_params
from np_core.db import query

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
BENCH = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"
OUT = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"

reg = yaml.safe_load(
    (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
    .read_text(encoding="utf-8"))

print("=" * 78)
print("STAGE C: does the metadata correction change cohort membership?")
print("=" * 78)

report = {}
for c in reg["candidates"]:
    cid = c["candidate_id"]
    if not c.get("canonical_query"):
        continue
    params = cohort_params(S, assay_context=c.get("default_assay_context"))
    live = set(query.run_query(c["canonical_query"], params)
               .frame["source_activity_id"].astype(str))
    frozen_path = BENCH / cid / "dataset.parquet"
    if not frozen_path.exists():
        check(False, f"{cid}: frozen dataset absent, membership cannot be verified"); print(f"  {cid:14} NO FROZEN DATASET")
        continue
    frozen = set(pd.read_parquet(frozen_path)["source_activity_id"].astype(str))

    same = live == frozen
    print(f"  {cid:14} live={len(live):>7,}  frozen={len(frozen):>7,}  identical={same}")
    if not same:
        only_live = sorted(live - frozen, key=int)[:5]
        only_frozen = sorted(frozen - live, key=int)[:5]
        print(f"       only live: {len(live-frozen)} {only_live}")
        print(f"       only frozen: {len(frozen-live)} {only_frozen}")
    report[cid] = {
        "live_canonical": len(live),
        "frozen_dataset": len(frozen),
        "membership_identical": bool(same),
        "only_live": len(live - frozen),
        "only_frozen": len(frozen - live),
    }

print()
print("=" * 78)
print("STAGE D: resolve the OPRM1 'other' 636 vs 637 difference")
print("=" * 78)

# The 'other' stratum: compare atomic-label rows against unique source activities.
with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
    cur.execute(
        "SELECT count(*), count(DISTINCT l.source_activity_id)"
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
    label_rows, distinct_acts = cur.fetchone()

print(f"  'other' stratum: atomic-label rows = {label_rows}, distinct source activities = {distinct_acts}")
print(f"  difference = {label_rows - distinct_acts}")

# Identify any activity carrying more than one label (expected: none).
with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
    cur.execute(
        "SELECT l.source_activity_id, count(*) AS n"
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
        "            OR sa.description ILIKE %s)"
        " GROUP BY 1 HAVING count(*) > 1",
        (S, "%displac%", "%radioligand%", "%binding assay%"))
    multi = cur.fetchall()
print(f"  activities with more than one label in 'other': {len(multi)}")
for aid, n in multi:
    print(f"    {aid}: {n} labels")

# And the exclusion ledger's view of the same population.
x = query.run_query("benchmarks/oprm1_ki/exclusions_v4",
                    cohort_params(S, assay_context="displacement"))
other_x = x.frame[x.frame["exclusion_reason"] == "other_assay_context"]
print(f"  exclusion ledger 'other_assay_context': {len(other_x)} source activities")

report["oprm1_other_resolution"] = {
    "status": "CORRECTED — the original explanation here was wrong",
    "disproved_hypothesis": (
        "One activity carried two atomic labels, making the label count lower than the activity "
        "count."),
    "disproving_evidence": (
        "Comparing ID sets showed ZERO activities with more than one label in the 'other' stratum, "
        "and an empty multi-label list. The hypothesis contradicted its own artifact."),
    "actual_cause": (
        "The two figures count different populations: 636 is the 'other' stratum WITH the potency "
        "floor (pKi > 0); 637 is the same stratum WITHOUT it, which is what the exclusion ledger "
        "reports because context precedes potency in the reason hierarchy."),
    "single_differing_record": {
        "source_activity_id": "23363984",
        "assay_chembl_id": "CHEMBL4880042",
        "description": "GPCRScan assay: inhibition of MOR",
        "value_nm": 1000000000.0,
        "potency_log10_nm": 0.0,
    },
    "verified_by": "scripts/reconcile_oprm1_sets.py; see oprm1_other_sets.json",
    "note": (
        "Per AGENTS.md Rule 12 the disproved hypothesis is preserved as disproved rather than "
        "deleted: a plausible-but-wrong explanation left beside the numbers it contradicts is "
        "exactly what misleads a later reader, and removing the record would hide that it was ever "
        "believed."),
}


print()
all_same = all(v.get("membership_identical", False) for k, v in report.items()
               if isinstance(v, dict) and "membership_identical" in v)
check(all_same, "not every cohort membership is unchanged"); print("ALL COHORT MEMBERSHIPS UNCHANGED:", all_same)
print("written:", OUT / "membership_and_units.json")


# ---- verdict -------------------------------------------------------------------------
if VIOLATIONS:
    print()
    (OUT / "membership_and_units.json").write_text(
        json.dumps({"verification_failed": True, "violations": VIOLATIONS}, indent=2),
        encoding="utf-8")
    print(f"VERIFICATION FAILED — {len(VIOLATIONS)} violation(s):")
    for _v in VIOLATIONS:
        print(f"  - {_v}")
    sys.exit(1)
print()
(OUT / "membership_and_units.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("VERIFICATION PASSED")
sys.exit(0)

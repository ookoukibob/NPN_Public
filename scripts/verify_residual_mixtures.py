"""Stage 7: verify every residual-mixture claim against the frozen snapshot.

Each claim in the registry makes an exact numerical statement - rows, assays, share, witness. All of
them were produced during review; none was checked against the snapshot in an automated way until now.

A claim that cannot be reproduced is corrected. A claim without a resolvable witness is not a
finding, it is an assertion.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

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

from np_core.benchmarks.patterns import cohort_params
from np_core.db import query

S = "chembl-snapshot-20261201T075425Z"

# The expected OPRM1 excluded-tracer population. The assertion and its diagnostic both derive
# from this one object, so a mutation cannot change the comparison while leaving the message
# claiming the original expectation.
EXPECTED_OPRM1_EXCLUDED = (155, 24)
URL = os.environ["NPN_DATABASE_URL"]
OUT = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"


def q(sql: str, params) -> list[tuple]:
    with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def ors(n: int) -> str:
    return " OR ".join(["sa.description ILIKE %s"] * n)


def counts(ids: list[str], patterns: list[str]) -> tuple[int, int]:
    rows = q(
        "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
        " FROM npn.source_activity a"
        " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
        "   AND sa.assay_chembl_id=a.assay_chembl_id"
        f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({ors(len(patterns))})",
        (S, ids, *patterns))
    return len({r[0] for r in rows}), len({r[1] for r in rows if r[1]})


def witness(aid: str) -> dict | None:
    rows = q(
        "SELECT sa.assay_chembl_id, sa.description, a.value_nm"
        " FROM npn.source_activity a"
        " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
        "   AND sa.assay_chembl_id=a.assay_chembl_id"
        " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (S, aid))
    if not rows:
        return None
    return {"assay_chembl_id": rows[0][0], "description": rows[0][1],
            "value_nm": float(rows[0][2])}


results: dict = {}

# ---------------------------------------------------------------- KCNH2
def _oprm1_exclusion_query() -> str:
    """The registry's current OPRM1 exclusion query name.

    Read from the registry rather than named here, so executable verification cannot drift from the
    canonical definition when it is versioned again.
    """
    import yaml

    reg = yaml.safe_load(
        (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
        .read_text(encoding="utf-8"))
    return next(c for c in reg["candidates"]
                if c["candidate_id"] == "oprm1_ki")["exclusion_query"]


print("=" * 78)
print("KCNH2 functional_block — radioligand-binding rows admitted")
k = query.run_query("benchmarks/kcnh2_ic50/eligible_v3",
                    cohort_params(S, assay_context="functional_block")).frame
k_ids = [str(x) for x in k["source_activity_id"]]
n, na = counts(k_ids, ["%specific binding%", "%dofetilide%"])
w = witness("27081197")
in_cohort = "27081197" in set(k_ids)
check((n, na) == (150, 11), f"KCNH2 binding rows are {n}/{na}, expected 150/11"); print(f"  rows={n:,}  assays={na}  cohort={len(k):,}  share={n/len(k):.2%}")
check(in_cohort, "witness 27081197 is not in the functional_block cohort"); print(f"  witness 27081197 in cohort: {in_cohort}")
print(f"  desc: {str(w['description'])[:100] if w else 'MISSING'}")
results["kcnh2"] = {
    "rows": n, "assays": na, "cohort": len(k), "share": round(n / len(k), 4),
    "witness": "27081197", "witness_in_cohort": in_cohort,
    "witness_description": w["description"] if w else None,
}

# ---------------------------------------------------------------- OPRM1 excluded
print()
print("=" * 78)
print("OPRM1 'other' — genuine displacement rows excluded")
x = query.run_query(_oprm1_exclusion_query(),
                    cohort_params(S, assay_context="displacement")).frame
other = x[x["exclusion_reason"] == "other_assay_context"]
o_ids = [str(v) for v in other["source_activity_id"]]
n2, na2 = counts(o_ids, ["%[3H]%", "%[125I]%"])
w2 = witness("1016506")
in_other = "1016506" in set(o_ids)
check(
    (n2, na2) == EXPECTED_OPRM1_EXCLUDED,
    f"OPRM1 excluded tracer rows are {n2}/{na2}, "
    f"expected {EXPECTED_OPRM1_EXCLUDED[0]}/{EXPECTED_OPRM1_EXCLUDED[1]}",
)
print(f"  tracer rows={n2:,}  assays={na2}  other={len(other):,}  "
      f"share={n2/len(other):.2%}")
check(in_other, "witness 1016506 is not excluded as other_assay_context"); print(f"  witness 1016506 in 'other': {in_other}")
print(f"  desc: {str(w2['description'])[:100] if w2 else 'MISSING'}")
results["oprm1_excluded"] = {
    "rows": n2, "assays": na2, "other_total": len(other),
    "share_of_other": round(n2 / len(other), 4),
    "witness": "1016506", "witness_in_other": in_other,
    "witness_description": w2["description"] if w2 else None,
}

# ---------------------------------------------------------------- OPRM1 admitted functional
print()
print("=" * 78)
print("OPRM1 displacement — GTPgammaS functional rows admitted")
d = query.run_query("benchmarks/oprm1_ki/eligible_v2",
                    cohort_params(S, assay_context="displacement")).frame
d_ids = [str(x) for x in d["source_activity_id"]]
n3, na3 = counts(d_ids, ["%gtp%"])
w3 = witness("1982158")
in_disp = "1982158" in set(d_ids)
check((n3, na3) == (24, 5), f"OPRM1 GTP rows are {n3}/{na3}, expected 24/5"); print(f"  GTP rows={n3:,}  assays={na3}  displacement={len(d):,}  share={n3/len(d):.2%}")
check(in_disp, "witness 1982158 is not in the displacement cohort"); print(f"  witness 1982158 in displacement: {in_disp}")
print(f"  desc: {str(w3['description'])[:100] if w3 else 'MISSING'}")
results["oprm1_admitted_functional"] = {
    "rows": n3, "assays": na3, "displacement_total": len(d),
    "share": round(n3 / len(d), 4),
    "witness": "1982158", "witness_in_displacement": in_disp,
    "witness_description": w3["description"] if w3 else None,
}

# ---------------------------------------------------------------- ACHE BChE
print()
print("=" * 78)
print("ACHE — BChE rows filed under ACHE upstream")
a = query.run_query("benchmarks/ache_ic50/eligible_v1",
                    cohort_params(S, assay_context=None)).frame
a_ids = [str(x) for x in a["source_activity_id"]]
# Enumerate EVERY assay in the cohort and classify its description. Filtering with the
# pipeline's own patterns would replicate the blind spot being measured - it cannot match
# "BuChE" (no "bche" substring) or "AChE/BuChE", which is how 55/5 was produced instead of 60/6.
_ACHE_PAT = re.compile(
    r"acetylcholinesterase|acetylcholine\s+esterase|acetyl/butyrylcholin|\bache\b"
    r"|true\s+cholinesterase", re.I)
_BCHE_PAT = re.compile(
    r"butyrylcholinesterase|butyrylcholine|butyrylcholin|\bbche\b|\bbuche\b"
    r"|pseudo\s*cholinesterase", re.I)

with psycopg.connect(URL, connect_timeout=5) as _c, _c.cursor() as _cur:
    _cur.execute(
        "SELECT sa.assay_chembl_id, count(DISTINCT a.source_activity_id), min(sa.description)"
        " FROM npn.source_activity a"
        " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
        "   AND sa.assay_chembl_id=a.assay_chembl_id"
        " WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s)"
        " GROUP BY 1", (S, a_ids))
    _ache_rows = _cur.fetchall()
n4 = sum(n for _a, n, d in _ache_rows if _BCHE_PAT.search(d or ""))
na4 = sum(1 for _a, _n, d in _ache_rows if _BCHE_PAT.search(d or ""))
n4_dual = sum(n for _a, n, d in _ache_rows
              if _BCHE_PAT.search(d or "") and _ACHE_PAT.search(d or ""))
na4_dual = sum(1 for _a, _n, d in _ache_rows
               if _BCHE_PAT.search(d or "") and _ACHE_PAT.search(d or ""))
check((n4, na4) == (60, 6), f"ACHE BChE rows are {n4}/{na4}, expected 60/6")
check((n4_dual, na4_dual) == (42, 4),
      f"ACHE dual-named rows are {n4_dual}/{na4_dual}, expected 42/4")
print(f"  BChE rows={n4:,}  assays={na4}  cohort={len(a):,}  share={n4/len(a):.2%}")
print(f"  of which dual-named: {n4_dual} rows across {na4_dual} assays")

# Pick a real witness whose description actually supports the interpretation.
rows = q(
    "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id, sa.description FROM npn.source_activity a"
    " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
    "   AND sa.assay_chembl_id=a.assay_chembl_id"
    f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({ors(2)})"
    " ORDER BY a.source_activity_id", (S, a_ids, "%bche%", "%butyrylcholine%"))
bche_witness = None
for r in rows:
    d_txt = (r[2] or "").lower()
    # Require the description to actually name BChE / butyrylcholinesterase, not merely match
    # 'bche' inside another word.
    if _BCHE_PAT.search(d_txt):
        bche_witness = {"source_activity_id": r[0], "assay_chembl_id": r[1],
                        "description": r[2]}
        break
print(f"  representative witness: {bche_witness['source_activity_id'] if bche_witness else 'NONE FOUND'}")
if bche_witness:
    print(f"    {bche_witness['assay_chembl_id']}: {str(bche_witness['description'])[:96]}")
results["ache"] = {
    "rows": n4, "assays": na4, "cohort": len(a), "share": round(n4 / len(a), 4),
    "witness": bche_witness,
    "witness_found": bche_witness is not None,
}

print()
print("written:", OUT / "residual_mixture_verification.json")


# ---- verdict -------------------------------------------------------------------------
if VIOLATIONS:
    print()
    (OUT / "residual_mixture_verification.json").write_text(
        json.dumps({"verification_failed": True, "violations": VIOLATIONS}, indent=2),
        encoding="utf-8")
    print(f"VERIFICATION FAILED — {len(VIOLATIONS)} violation(s):")
    for _v in VIOLATIONS:
        print(f"  - {_v}")
    sys.exit(1)
print()
(OUT / "residual_mixture_verification.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8")
print("VERIFICATION PASSED")
sys.exit(0)

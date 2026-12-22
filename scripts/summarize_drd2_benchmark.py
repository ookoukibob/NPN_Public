"""Stage F: one canonical machine-readable benchmark summary, derived from actual artifacts.

The Phase 3.4 reports contained independently-maintained copies of the same numbers, and they
disagreed: the benchmark report still carried v1 query IDs, v1 split counts and v1 metrics while
describing a v2 population, and the acceptance report claimed 6,984 exclusions whose categories did
not sum to it.

This generates ONE summary from PostgreSQL and the emitted artifacts. Reports are then written from
it, so there is a single place a number can come from.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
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

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
DATA = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"
OUT = DATA / "summary"
OUT.mkdir(parents=True, exist_ok=True)

from np_core.db import query  # noqa: E402


def sha(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


s = {}

# --- candidate universe and partition ------------------------------------------------
with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT source_activity_id FROM npn.source_activity"
                " WHERE snapshot_id=%s AND target_id='TGT_DRD2_HUMAN'", (S,))
    cand = {r[0] for r in cur.fetchall()}

elig_q = query.run_query("benchmarks/drd2_ki/eligible_v2", {"snapshot_id": S})
excl_q = query.run_query("benchmarks/drd2_ki/exclusions_v3", {"snapshot_id": S})
E = set(elig_q.frame["source_activity_id"].astype(str))
X = set(excl_q.frame["source_activity_id"].astype(str))

s["query"] = {
    "eligible": {"name": elig_q.name, "version": elig_q.version,
                 "sql_sha256": elig_q.sql_sha256},
    "exclusions": {"name": excl_q.name, "version": excl_q.version,
                   "sql_sha256": excl_q.sql_sha256},
}
s["candidate_universe"] = len(cand)
s["eligible"] = len(E)
s["excluded"] = len(X)
s["partition"] = {
    "union_equals_universe": (E | X) == cand,
    "intersection_empty": not (E & X),
    "missing": len(cand - (E | X)),
    "extra": len((E | X) - cand),
    "exclusion_rows": int(len(excl_q.frame)),
    "one_row_per_activity": len(excl_q.frame) == len(X),
}
s["exclusion_reasons"] = {
    k: int(v) for k, v in excl_q.frame["exclusion_reason"].value_counts().items()
}
s["exclusion_reasons_total"] = int(sum(s["exclusion_reasons"].values()))
s["unresolved_reason_count"] = int(
    (excl_q.frame["exclusion_reason"] == "UNRESOLVED").sum())

# --- frozen dataset ------------------------------------------------------------------
man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
s["dataset"] = {
    "manifest": man,
    "rows": man["counts"]["dataset_rows"],
    "compounds": man["counts"]["unique_compounds"],
    "scaffolds": man["counts"]["unique_scaffolds"],
    "documents": man["counts"]["unique_documents"],
    "sha256": sha(DATA / "dataset.parquet"),
    "query": man["canonical_query"],
}

# --- structure identity --------------------------------------------------------------
with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT count(*), count(structure_sha256) FROM npn.compound_structure"
                " WHERE snapshot_id=%s", (S,))
    total, hashed = cur.fetchone()
    cur.execute("SELECT count(*) FROM (SELECT structure_sha256 FROM npn.compound_structure"
                " WHERE snapshot_id=%s AND structure_sha256 IS NOT NULL"
                " GROUP BY structure_sha256 HAVING count(*)>1) t", (S,))
    shared = cur.fetchone()[0]
s["structures"] = {
    "rows_in_postgres": int(total),
    "with_hash": int(hashed),
    "hashes_shared_by_multiple_keys": int(shared),
}

# --- splits --------------------------------------------------------------------------
splits = {}
for kind in ("compound_identity", "scaffold_disjoint", "document_holdout"):
    a = json.loads((DATA / "splits" / kind / "audit.json").read_text(encoding="utf-8"))
    splits[kind] = {
        "rows": a["rows"], "compounds": a["compounds"],
        "scaffolds": a["scaffolds"], "documents": a["documents"],
        "crossings": a["groups_crossing_partitions"],
        "primary_key_crossings": a["groups_crossing_partitions"][
            {"compound_identity": "compounds", "scaffold_disjoint": "scaffolds",
             "document_holdout": "documents"}[kind]],
    }
s["splits_original"] = splits

dua = {}
dm = json.loads((DATA / "splits_duplicate_aware" / "manifest.json").read_text(encoding="utf-8"))
for p in dm["protocols"]:
    dua[p["protocol"]] = {
        "rows": p["rows"], "documents": p["documents"], "compounds": p["compounds"],
        "components": p["n_components"],
        "largest_component_rows": p["largest_component_rows"],
        "components_crossing": p["components_crossing_partitions"],
    }
s["splits_duplicate_aware"] = dua

# --- duplicates ----------------------------------------------------------------------
dup = json.loads((DATA / "duplicates" / "duplicate_summary.json").read_text(encoding="utf-8"))
s["duplicates"] = dup

# --- metrics -------------------------------------------------------------------------
def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

orig = load(DATA / "baselines" / "metrics.json")
daware = load(DATA / "baselines_duplicate_aware" / "metrics.json")


def test_rows(payload, key):
    out = {}
    for split, res in payload[key].items():
        out[split] = {}
        for k, m in res.items():
            if not k.endswith("|test"):
                continue
            out[split][k.replace("|test", "")] = {
                "mae": m.get("mae"), "rmse": m.get("rmse"), "r2": m.get("r2"),
                "spearman": m.get("spearman"), "frac_within_1_0": m.get("frac_within_1_0"),
                "n_observations": m.get("n_observations"),
                "n_compounds": m.get("n_compounds"),
            }
    return out


s["metrics_original"] = test_rows(orig, "splits") if orig else None
s["metrics_duplicate_aware"] = test_rows(daware, "protocols") if daware else None

# --- identity audit ------------------------------------------------------------------
ia = load(DATA / "duplicates" / "identity_audit.json")
s["identity_audit"] = ia

# --- provenance ----------------------------------------------------------------------
s["provenance"] = {
    "snapshot_id": S,
    "schema_version": 3,
    "generated_by": "scripts/summarize_drd2_benchmark.py",
}

(OUT / "benchmark_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")

print("=== canonical summary ===")
print(f"  candidate universe : {s['candidate_universe']:,}")
print(f"  eligible           : {s['eligible']:,}")
print(f"  excluded           : {s['excluded']:,}")
check(s["partition"]["union_equals_universe"],
      "eligible + excluded does not equal the candidate universe")
check(s["partition"]["intersection_empty"],
      "eligible and excluded overlap")
check(s["partition"]["missing"] == 0,
      f'{s["partition"]["missing"]} candidates are missing from the partition')
check(s["partition"]["extra"] == 0,
      f'{s["partition"]["extra"]} activities lie outside the candidate universe')
check(s["partition"]["one_row_per_activity"],
      "the exclusion ledger has more than one row per activity")
check(s["exclusion_reasons_total"] == s["excluded"],
      f'exclusion reasons sum to {s["exclusion_reasons_total"]}, '
      f'excluded count is {s["excluded"]}')
print(f"  partition holds    : {s['partition']['union_equals_universe']}")
print(f"  exclusion sum      : {s['exclusion_reasons_total']:,}")
print(f"  UNRESOLVED         : {s['unresolved_reason_count']}")
print()
print("  exclusion reasons:")
for k, v in s["exclusion_reasons"].items():
    print(f"    {k:32} {v:>6,}")
print(f"    {'TOTAL':32} {s['exclusion_reasons_total']:>6,}")
print()
print(f"  dataset rows       : {s['dataset']['rows']:,}")
print(f"  structures in PG   : {s['structures']['rows_in_postgres']:,}")
print()
print("  duplicate-aware splits:")
for k, v in s["splits_duplicate_aware"].items():
    print(f"    {k:42} components={v['components']:,} rows={v['rows']}")
print()
print("written:", OUT / "benchmark_summary.json")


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

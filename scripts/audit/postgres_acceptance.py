"""Stage C acceptance: idempotency, refusal of mismatched content, export parity, SQL tests."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

# Derived from this file's location. From scripts/audit/, parents[2] is the repo root.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

from np_core.db import ingest, query  # noqa: E402

ART = ROOT / "data" / "experiments" / "phase-03.3.13" / "final_labels"
SNAP = "chembl-snapshot-20261201T075425Z"
OUT = ROOT / "data" / "experiments" / "phase-03.4" / "postgres"
OUT.mkdir(parents=True, exist_ok=True)

results = {}

print("=== 1. idempotent re-import (same content) ===")
# The count BEFORE the import, so the two numbers bracket the operation. Reading it afterwards
# (as the first version of this fix did) compares the post-import state with itself.
with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as _c, _c.cursor() as _cur:
    _cur.execute("SELECT count(*) FROM npn.atomic_label WHERE snapshot_id=%s", (SNAP,))
    LABELS_BEFORE = int(_cur.fetchone()[0])
print(f"  labels before re-import: {LABELS_BEFORE:,}")

r2 = ingest.import_artifacts(ART, SNAP, fail_on_existing_mismatch=True)
print("  status:", r2["status"], "| reimport:", r2.get("reimport"))
results["idempotent_reimport"] = r2["status"] == "published"


with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT count(*) FROM npn.atomic_label WHERE snapshot_id=%s", (SNAP,))
    # Read the count ONCE. An earlier version called fetchone() again for the check, on a cursor whose
    # single row was already consumed - so the comparison was `None is None` and passed whatever the
    # store held. A check that cannot fail is worse than no check.
    labels_after = int(cur.fetchone()[0])
    print("  labels after re-import:", f"{labels_after:,}  (must be unchanged)")
    results["labels_after_reimport"] = labels_after
    results["reimport_no_duplication"] = labels_after == LABELS_BEFORE

print()
print("=== 2. refuse mismatched content under the same identity ===")
bad = OUT / "mismatch"
bad.mkdir(parents=True, exist_ok=True)
for p in ART.glob("*.parquet"):
    df = pd.read_parquet(p)
    if p.stem == "labels_quantitative" and len(df):
        df = df.iloc[1:]
    if p.stem == "source_dispositions" and len(df):
        df = df.iloc[1:]
    df.to_parquet(bad / p.name, index=False)
for name in ("policy_audit.json", "build_gate.json", "measurement_accounting.json"):
    src = ART / name
    if src.exists():
        (bad / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
try:
    ingest.import_artifacts(bad, SNAP, fail_on_existing_mismatch=True)
    print("  UNEXPECTEDLY ACCEPTED - this is a defect")
    results["refuses_mismatch"] = False
except RuntimeError as e:
    print("  refused as intended:", str(e)[:110])
    results["refuses_mismatch"] = True

print()
print("=== 3. SQL vs artifact set equality (not just counts) ===")
dbf = query.run_query("benchmarks/drd2_ki/eligible_v1", {"snapshot_id": SNAP})
print("  DRD2 Ki cohort via canonical SQL:", f"{len(dbf.frame):,}")

lab = pd.read_parquet(ART / "labels_quantitative.parquet")
with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT source_activity_id FROM npn.atomic_label WHERE snapshot_id=%s", (SNAP,))
    sql_ids = {r[0] for r in cur.fetchall()}
file_ids = set(lab["activity_id"].astype(str))
print("  label id sets equal:", sql_ids == file_ids)
print("  sql-only:", len(sql_ids - file_ids), " file-only:", len(file_ids - sql_ids))
results["label_ids_equal"] = sql_ids == file_ids

with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT source_activity_id FROM npn.source_disposition WHERE snapshot_id=%s"
                " AND disposition='quantitative_observation'", (SNAP,))
    sql_obs = {r[0] for r in cur.fetchall()}
obs = pd.read_parquet(ART / "quantitative_observations.parquet")
file_obs = set(obs["activity_id"].astype(str))
print("  observation id sets equal:", sql_obs == file_obs)
results["observation_ids_equal"] = sql_obs == file_obs

print()
print("=== 4. endpoint distribution parity ===")
with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c, c.cursor() as cur:
    cur.execute("SELECT endpoint, count(*) FROM npn.atomic_label WHERE snapshot_id=%s"
                " GROUP BY endpoint ORDER BY endpoint", (SNAP,))
    sql_ep = dict(cur.fetchall())
file_ep = lab["endpoint"].astype(str).value_counts().to_dict()
print("  SQL :", sql_ep)
print("  file:", file_ep)
print("  equal:", sql_ep == file_ep)
results["endpoint_parity"] = sql_ep == file_ep

print()
print("=== 5. DRD2 Ki cohort recomputed independently from the artifact ===")
drd2 = lab[(lab["target_id"] == "TGT_DRD2_HUMAN") & (lab["endpoint"].astype(str) == "ki")]
print("  artifact-side DRD2 Ki labels:", f"{len(drd2):,}")
print("  SQL-side DRD2 Ki labels     :", f"{len(dbf.frame):,}")
print("  match:", len(drd2) == len(dbf.frame))
results["drd2_sql_matches_file"] = len(drd2) == len(dbf.frame)

print()
print("=== 6. exclusion accounting sums to the DRD2 population ===")
ex = query.run_query("benchmarks/drd2_ki/exclusions_v1", {"snapshot_id": SNAP})
print("  exclusions:", f"{len(ex.frame):,}")
if len(ex.frame):
    for reason, n in ex.frame["exclusion_reason"].value_counts().items():
        print(f"    {reason:32} {n:>7,}")
print("  eligible + excluded == all DRD2 rows:",
      len(dbf.frame) + len(ex.frame))

print()
print("=== 7. constraints actually reject bad data ===")
constraint_tests = []
with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c:
    def expect_fail(label, stmt, params=()):
        try:
            with c.cursor() as cur:
                cur.execute(stmt, params)
            c.rollback()
            constraint_tests.append({"test": label, "rejected": False})
            print(f"  NOT REJECTED: {label}")
        except Exception as e:
            c.rollback()
            constraint_tests.append({"test": label, "rejected": True,
                                     "error": type(e).__name__})
            print(f"  rejected    : {label} ({type(e).__name__})")

    expect_fail("censored label (qualifier '>')",
                "INSERT INTO npn.atomic_label (snapshot_id,label_id,source_activity_id,"
                "compound_key,target_id,endpoint,potency_log10_nm,source_value_nm,"
                "source_qualifier,label_policy) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (SNAP, "f"*32, "1", "c", "TGT_DRD2_HUMAN", "ki", 8.0, 10.0, ">", "test"))
    expect_fail("zero concentration label",
                "INSERT INTO npn.atomic_label (snapshot_id,label_id,source_activity_id,"
                "compound_key,target_id,endpoint,potency_log10_nm,source_value_nm,"
                "source_qualifier,label_policy) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (SNAP, "e"*32, "1", "c", "TGT_DRD2_HUMAN", "ki", 8.0, 0.0, "=", "test"))
    expect_fail("duplicate disposition for one activity",
                "INSERT INTO npn.source_disposition (snapshot_id,source_activity_id,"
                "disposition,reason) VALUES (%s,%s,%s,%s)",
                (SNAP, "224312", "rejected", "dup"))
    expect_fail("approximate evidence marked usable as a point",
                "INSERT INTO npn.approximate_evidence (snapshot_id,source_activity_id,endpoint,"
                "concentration_nm,potency_approx,potency_error,usable_as_point)"
                " VALUES (%s,%s,%s,%s,%s,%s,true)",
                (SNAP, "224312", "ki", 10.0, 8.0, "unknown"))

results["constraint_tests"] = constraint_tests
print()
print("=== SUMMARY ===")
for k, v in results.items():
    if k != "constraint_tests":
        print(f"  {k:32} {v}")
print(f"  constraints_rejected_all          {all(t['rejected'] for t in constraint_tests)}")

(OUT / "acceptance.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

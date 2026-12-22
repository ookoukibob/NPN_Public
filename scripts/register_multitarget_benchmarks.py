"""Register the three new cohorts in benchmark.* so they are queryable, not just on disk.

Phase 3.4 populated benchmark.* for DRD2 only. This extends the same registration to every cohort the
reusable builder produced, so a cohort can be traced to the SQL that made it without reading a file.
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
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

S = "chembl-snapshot-20261201T075425Z"
BENCH = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"


def main() -> int:
    from np_core.db import query

    manifests = json.loads((BENCH / "cohort_manifests.json").read_text(encoding="utf-8"))
    with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as conn, conn.cursor() as cur:
        for cid, m in manifests.items():
            # Recompute the hash from the file so a drift shows up here.
            recomputed = query.query_sha256(m["canonical_query"]["name"])
            if recomputed != m["canonical_query"]["sql_sha256"]:
                raise RuntimeError(
                    f"{cid}: query hash drift, manifest {m['canonical_query']['sql_sha256'][:12]} "
                    f"vs file {recomputed[:12]}")

            cur.execute(
                "SELECT dataset_version_id FROM benchmark.dataset_version"
                " WHERE name=%s AND version=%s", (cid, str(m["canonical_query"]["version"])))
            row = cur.fetchone()
            if row:
                dvid = row[0]
                print(f"  {cid}: already registered (id {dvid})")
            else:
                cur.execute(
                    "INSERT INTO benchmark.dataset_version (name, version, snapshot_id,"
                    " query_path, query_sha256, query_parameters, schema_version, code_commit_sha,"
                    " row_count, dataset_sha256, manifest)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING dataset_version_id",
                    (cid, str(m["canonical_query"]["version"]), S,
                     m["canonical_query"]["name"], recomputed,
                     json.dumps(m["canonical_query"]["parameters"]), 3,
                     m.get("code_commit_sha"), m["counts"]["eligible_rows"],
                     m["dataset_sha256"], json.dumps(m)))
                dvid = cur.fetchone()[0]
                print(f"  {cid}: registered (id {dvid}, {m['counts']['eligible_rows']:,} rows)")

            # Split assignments.
            for kind, audit in m["splits"].items():
                msha = hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()
                cur.execute(
                    "SELECT split_run_id FROM benchmark.split_run"
                    " WHERE dataset_version_id=%s AND split_kind=%s AND seed=%s",
                    (dvid, kind, m["seed"]))
                got = cur.fetchone()
                if got:
                    srid = got[0]
                else:
                    cur.execute(
                        "INSERT INTO benchmark.split_run (dataset_version_id, split_kind, seed,"
                        " manifest_sha256, manifest) VALUES (%s,%s,%s,%s,%s)"
                        " RETURNING split_run_id",
                        (dvid, kind, m["seed"], msha, json.dumps(audit)))
                    srid = cur.fetchone()[0]

                cur.execute(
                    "SELECT count(*) FROM benchmark.split_assignment WHERE split_run_id=%s",
                    (srid,))
                if cur.fetchone()[0]:
                    continue
                a = pd.read_parquet(BENCH / cid / "splits" / kind / "assignments.parquet")
                import csv as _csv
                import io as _io

                buf = _io.StringIO()
                w = _csv.writer(buf, quoting=_csv.QUOTE_MINIMAL)
                for r in a.itertuples(index=False):
                    w.writerow([srid, r.source_activity_id, r.compound_key,
                                getattr(r, "scaffold", ""), r.document_chembl_id, r.partition])
                buf.seek(0)
                with cur.copy(
                    "COPY benchmark.split_assignment (split_run_id, source_activity_id,"
                    " compound_key, scaffold, document_chembl_id, partition)"
                    " FROM STDIN WITH (FORMAT csv, NULL '')"
                ) as cp:
                    cp.write(buf.getvalue())
        conn.commit()

        cur.execute("SELECT count(*) FROM benchmark.dataset_version")
        print("\ndataset versions:", cur.fetchone()[0])
        cur.execute("SELECT count(*) FROM benchmark.split_run")
        print("split runs     :", cur.fetchone()[0])
        cur.execute("SELECT count(*) FROM benchmark.split_assignment")
        print("assignments    :", f"{cur.fetchone()[0]:,}")
        cur.execute("SELECT name, row_count FROM benchmark.dataset_version ORDER BY name")
        print("\nregistered cohorts:")
        for n, rc in cur.fetchall():
            print(f"  {n:14} {rc:>7,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())

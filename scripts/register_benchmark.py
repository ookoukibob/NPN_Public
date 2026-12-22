"""Register the frozen benchmark, its splits and its model runs in PostgreSQL.

The reviewer found `npn.artifact` and the whole `benchmark.*` schema unused: the dataset and splits
existed only as parquet, so the database could not answer "which SQL definition produced this
dataset?" or "which split run produced this metric?". This populates them from the artifacts that
were actually written.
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

from np_core.db import query  # noqa: E402

SNAP = "chembl-snapshot-20261201T075425Z"
DATA = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((DATA / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((DATA / "baselines" / "metrics.json").read_text(encoding="utf-8"))
    dataset = pd.read_parquet(DATA / "dataset.parquet")

    q = manifest["canonical_query"]
    # The manifest records the canonical (LF-normalised) hash; recompute it the same way so a
    # regression shows up here rather than silently mismatching.
    recomputed = query.query_sha256(q["name"])
    if recomputed != q["sql_sha256"]:
        raise RuntimeError(
            f"query hash drift: manifest says {q['sql_sha256'][:16]}, file is {recomputed[:16]}"
        )

    with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute("SELECT snapshot_id FROM npn.dataset_snapshot WHERE snapshot_id=%s", (SNAP,))
        if not cur.fetchone():
            raise RuntimeError("snapshot not imported; run the import first")

        cur.execute("SELECT build_run_id FROM npn.build_run WHERE snapshot_id=%s"
                    " ORDER BY build_run_id DESC LIMIT 1", (SNAP,))
        build_run_id = cur.fetchone()[0]

        # Register the artifacts the build produced, so the DB can attest them.
        lab = ROOT / "data" / "experiments" / "phase-03.3.13" / "final_labels"
        for p in sorted(lab.glob("*.parquet")):
            n = len(pd.read_parquet(p, columns=None) if p.stat().st_size < 2_000_000 else pd.read_parquet(p))
            df = pd.read_parquet(p)
            cur.execute(
                "INSERT INTO npn.artifact (build_run_id, name, sha256, row_count, column_count)"
                " VALUES (%s,%s,%s,%s,%s) ON CONFLICT (build_run_id, name) DO NOTHING",
                (build_run_id, p.name, sha(p), len(df), len(df.columns)))

        # Dataset version.
        cur.execute("SELECT dataset_version_id FROM benchmark.dataset_version"
                    " WHERE name=%s AND version=%s", ("drd2_ki", q["version"]))
        row = cur.fetchone()
        if row:
            dataset_version_id = row[0]
        else:
            cur.execute(
                "INSERT INTO benchmark.dataset_version (name, version, snapshot_id, query_path,"
                " query_sha256, query_parameters, schema_version, code_commit_sha, row_count,"
                " dataset_sha256, manifest)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING dataset_version_id",
                ("drd2_ki", str(q["version"]), SNAP, q["sql_path"], recomputed,
                 json.dumps(q["parameters"]), 2, manifest.get("code_commit_sha"),
                 len(dataset), manifest["dataset_sha256"], json.dumps(manifest)))
            dataset_version_id = cur.fetchone()[0]
        print(f"dataset_version_id: {dataset_version_id} (query v{q['version']})")

        # Split runs and assignments.
        for kind, audit in split_manifest["splits"].items():
            asg_path = DATA / "splits" / kind / "assignments.parquet"
            msha = hashlib.sha256(
                json.dumps(audit, sort_keys=True).encode()).hexdigest()
            cur.execute(
                "INSERT INTO benchmark.split_run (dataset_version_id, split_kind, seed,"
                " manifest_sha256, manifest) VALUES (%s,%s,%s,%s,%s)"
                " ON CONFLICT DO NOTHING RETURNING split_run_id",
                (dataset_version_id, kind, int(split_manifest["seed"]), msha, json.dumps(audit)))
            got = cur.fetchone()
            if not got:
                cur.execute("SELECT split_run_id FROM benchmark.split_run"
                            " WHERE dataset_version_id=%s AND split_kind=%s AND seed=%s",
                            (dataset_version_id, kind, int(split_manifest["seed"])))
                got = cur.fetchone()
            split_run_id = got[0]

            cur.execute("SELECT count(*) FROM benchmark.split_assignment WHERE split_run_id=%s",
                        (split_run_id,))
            if cur.fetchone()[0] == 0:
                asg = pd.read_parquet(asg_path)
                from io import StringIO
                buf = StringIO()
                asg[["source_activity_id", "compound_key", "scaffold",
                     "document_chembl_id", "partition"]].to_csv(buf, index=False, header=False)
                buf.seek(0)
                with cur.copy("COPY benchmark.split_assignment (split_run_id, source_activity_id,"
                              " compound_key, scaffold, document_chembl_id, partition)"
                              " FROM STDIN WITH (FORMAT csv)") as cp:
                    for line in buf:
                        cp.write(f"{split_run_id},{line}")
            print(f"  split_run_id {split_run_id}: {kind}")

            # Model runs and metrics.
            for key, m in metrics["splits"][kind].items():
                model_name, _, partition = key.partition("|")
                is_ctrl = model_name.startswith("NEGATIVE_CONTROL")
                cur.execute(
                    "INSERT INTO benchmark.model_run (split_run_id, model_family, config, seed,"
                    " is_negative_control) VALUES (%s,%s,%s,%s,%s) RETURNING model_run_id",
                    (split_run_id, model_name,
                     json.dumps({"source": "run_drd2_ki_baselines.py",
                                 "test_partition": partition}),
                     int(metrics.get("seed", 0)), is_ctrl))
                mrun = cur.fetchone()[0]
                for metric_name in ("mae", "rmse", "r2", "spearman", "frac_within_0_5",
                                    "frac_within_1_0", "median_abs_error"):
                    val = m.get(metric_name)
                    cur.execute(
                        "INSERT INTO benchmark.metric (model_run_id, partition, metric_name, value,"
                        " n_observations, n_compounds) VALUES (%s,%s,%s,%s,%s,%s)"
                        " ON CONFLICT (model_run_id, partition, metric_name) DO NOTHING",
                        (mrun, partition, metric_name, val,
                         int(m.get("n_observations", 0)), int(m.get("n_compounds", 0))))

        conn.commit()

        cur.execute("SELECT count(*) FROM npn.artifact")
        print("npn.artifact rows:", cur.fetchone()[0])
        cur.execute("SELECT count(*) FROM benchmark.split_assignment")
        print("split assignments:", f"{cur.fetchone()[0]:,}")
        cur.execute("SELECT count(*) FROM benchmark.metric")
        print("metrics:", cur.fetchone()[0])
        cur.execute("SELECT count(*) FROM benchmark.model_run WHERE is_negative_control")
        print("negative-control runs:", cur.fetchone()[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())

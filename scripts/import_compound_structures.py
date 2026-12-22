"""Stage E: import standardised structures into PostgreSQL and switch retrieval to SQL.

The dataset builder recovered SMILES by reopening a Phase 3.3.10 Parquet file after getting the
cohort from SQL. That made the structure source a mutable artifact outside the database with no
recorded version. This imports them relationally and adds a canonical query so the builder reads
structures the same way it reads everything else.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault(
    "NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
VERSION = "rdkit-2026.09.2-murcko-v1"

SRC = (ROOT / "data" / "experiments" / "phase-03.3.10" / "build_A2"
       / "cns_chembl_v2_snapshot.compounds.parquet")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


print(f"source artifact: {SRC.name}")
print(f"sha256: {sha_file(SRC)[:32]}")

df = pd.read_parquet(SRC)
print(f"rows: {len(df):,}")

# Fail closed on a non-unique key -> structure mapping rather than taking the first row.
per_key = df.groupby("compound_key")["canonical_smiles"].nunique()
bad = per_key[per_key > 1]
if len(bad):
    raise SystemExit(f"compound_key maps to multiple structures for {len(bad)} keys: {bad.index[:5]}")

# Hash the source artifact ONCE. Calling sha_file() inside the loop recomputed a 206k-row file
# hash for every row - the import had not written a single row after ten minutes.
SRC_SHA = sha_file(SRC)

rows = []
for r in df.itertuples(index=False):
    smi = r.canonical_smiles
    ok = isinstance(smi, str) and smi.strip() != ""
    rows.append((
        S, r.compound_key, VERSION,
        smi if ok else None,
        getattr(r, "inchikey", None),
        sha_text(smi) if ok else None,
        "ok" if ok else "no_structure",
        None if ok else "empty canonical_smiles",
        SRC.name,
        SRC_SHA,
    ))
print(f"prepared {len(rows):,} structure rows")

with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
    cur.execute(
        "SELECT count(*) FROM npn.compound_structure WHERE snapshot_id=%s AND"
        " standardization_version=%s", (S, VERSION))
    existing = cur.fetchone()[0]
    if existing:
        print(f"  {existing:,} rows already present for this version - re-import is a no-op")
    else:
        cur.execute("SET LOCAL synchronous_commit = off")
        with cur.copy(
            "COPY npn.compound_structure (snapshot_id, compound_key, standardization_version,"
            " canonical_smiles, inchikey, structure_sha256, standardization_status,"
            " standardization_reason, source_artifact, source_artifact_sha256)"
            " FROM STDIN WITH (FORMAT csv, NULL '')"
        ) as cp:
            import csv as _csv
            import io as _io

            buf = _io.StringIO()
            w = _csv.writer(buf, quoting=_csv.QUOTE_MINIMAL)
            n = 0
            for row in rows:
                w.writerow(["" if v is None else v for v in row])
                n += 1
                if n % 50000 == 0:
                    buf.seek(0)
                    cp.write(buf.getvalue())
                    buf = _io.StringIO()
                    w = _csv.writer(buf, quoting=_csv.QUOTE_MINIMAL)
            buf.seek(0)
            cp.write(buf.getvalue())
        conn.commit()

    cur.execute("SELECT count(*), count(structure_sha256) FROM npn.compound_structure"
                " WHERE snapshot_id=%s AND standardization_version=%s", (S, VERSION))
    total, with_hash = cur.fetchone()
    print(f"  stored: {total:,} rows, {with_hash:,} with a structure hash")

    cur.execute(
        "SELECT count(*) FROM ("
        "  SELECT structure_sha256 FROM npn.compound_structure"
        "  WHERE snapshot_id=%s AND standardization_version=%s AND structure_sha256 IS NOT NULL"
        "  GROUP BY structure_sha256 HAVING count(*) > 1) t", (S, VERSION))
    shared = cur.fetchone()[0]
    print(f"  structure hashes shared by >1 compound_key: {shared:,}")

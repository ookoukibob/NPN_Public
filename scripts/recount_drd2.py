"""Recount the haloperidol/DRD2 evidence used in the documentation.

Written as a script rather than an inline command so the numbers in
`scientific-gaps.md` §G9 can be re-derived by anyone.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data" / "np_core.sqlite"
INCHIKEY = "LNEPOXFFQSENCJ-UHFFFAOYSA-N"
TARGET = "TGT_DRD2_HUMAN"


def main() -> int:
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    keys = [
        r["compound_key"]
        for r in conn.execute("SELECT compound_key FROM compound WHERE inchikey=?", (INCHIKEY,))
    ]
    if not keys:
        print(f"compound not in store: {INCHIKEY}")
        return 1
    key = keys[0]
    print(f"compound_key: {key}")

    rows = conn.execute(
        """
        SELECT endpoint, COUNT(*) AS n, COUNT(DISTINCT replication_group) AS g,
               MIN(value) AS lo, MAX(value) AS hi,
               SUM(CASE WHEN qualifier != '=' THEN 1 ELSE 0 END) AS censored
        FROM experimental_evidence
        WHERE target_id=? AND compound_key=?
        GROUP BY endpoint
        """,
        (TARGET, key),
    ).fetchall()
    for r in rows:
        print(
            f"  {r['endpoint']:6s} n={r['n']:3d} groups={r['g']:3d} "
            f"range=[{r['lo']:g}, {r['hi']:g}] censored={r['censored']}"
        )

    tot = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT replication_group) AS g "
        "FROM experimental_evidence WHERE target_id=? AND compound_key=?",
        (TARGET, key),
    ).fetchone()
    ki = conn.execute(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT replication_group) AS g "
        "FROM experimental_evidence WHERE target_id=? AND compound_key=? AND endpoint='ki'",
        (TARGET, key),
    ).fetchone()
    print(f"\nTOTAL   n={tot['n']} groups={tot['g']}")
    print(f"Ki only n={ki['n']} groups={ki['g']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

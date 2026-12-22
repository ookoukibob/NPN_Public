"""Populate the denormalised source tables so multi-target queries have a home for organism/assay.

`npn.source_target`, `npn.source_document` and `npn.source_assay` exist in schema v1 but were never
populated - every target, document and assay existed only as a string column on `source_activity`.
That is why a qualification check for KCNH2's organism returned "target not present": the target WAS
present in 20,119 activities, but the table the check read was empty.

For multi-target work this matters: target organism, assay format and document provenance are exactly
the fields that must be queryable per candidate.

The raw snapshot carries `target_organism`; it is read from the pages rather than inferred.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

S = "chembl-snapshot-20261201T075425Z"
URL = os.environ["NPN_DATABASE_URL"]
PAGES = ROOT / "data" / "experiments" / "phase-03.3.10" / "chembl_snapshot" / "pages"


def main() -> int:
    print("scanning raw pages for target / assay / document metadata...")
    targets: dict[str, dict] = {}
    assays: dict[str, dict] = {}
    docs: set[str] = set()

    for path in sorted(PAGES.glob("chembl_act_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for a in payload.get("activities") or []:
            tid = a.get("target_chembl_id")
            if tid:
                t = targets.setdefault(tid, {"organism": None, "tax": None})
                # target_organism is uniform per target in this snapshot; record the first.
                if t["organism"] is None and a.get("target_organism"):
                    t["organism"] = a.get("target_organism")
                if t["tax"] is None and a.get("target_tax_id"):
                    t["tax"] = a.get("target_tax_id")
            aid = a.get("assay_chembl_id")
            if aid:
                x = assays.setdefault(aid, {"type": None, "bao": None, "desc": None})
                if x["type"] is None and a.get("assay_type"):
                    x["type"] = a.get("assay_type")
                if x["bao"] is None and a.get("bao_label"):
                    x["bao"] = a.get("bao_label")
                if x["desc"] is None and a.get("assay_description"):
                    x["desc"] = a.get("assay_description")
            doc = a.get("document_chembl_id")
            if doc:
                docs.add(doc)

    print(f"  targets: {len(targets):,}  assays: {len(assays):,}  documents: {len(docs):,}")

    # Our internal target_id is not the ChEMBL id, so map through source_activity.
    with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT target_id FROM npn.source_activity"
            " WHERE snapshot_id=%s AND target_id IS NOT NULL", (S,))
        internal = [r[0] for r in cur.fetchall()]
        print(f"  internal target ids: {len(internal):,}")

        # The registry maps internal id -> chembl id; read it rather than guessing.
        import yaml

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        mapping = {c["target_id"]: c.get("chembl_target_id")
                   for c in reg["candidates"] if c.get("chembl_target_id")}

        cur.execute("SELECT count(*) FROM npn.source_target WHERE snapshot_id=%s", (S,))
        already = cur.fetchone()[0]
        if already:
            print(f"  source_target already has {already:,} rows; skipping insert")
        else:
            rows = []
            for tid in internal:
                ch = mapping.get(tid)
                info = targets.get(ch) if ch else None
                rows.append((S, tid, None, (info or {}).get("organism")))
            import csv as _csv2
            import io as _io2

            with cur.copy(
                "COPY npn.source_target (snapshot_id, target_id, gene_symbol, target_organism)"
                " FROM STDIN WITH (FORMAT csv, NULL '')"
            ) as cp:
                # A tab join drops trailing empty fields and COPY then reports a missing column.
                # csv.writer emits the empty field explicitly.
                buf2 = _io2.StringIO()
                w2 = _csv2.writer(buf2, quoting=_csv2.QUOTE_MINIMAL)
                for r in rows:
                    w2.writerow(["" if v is None else v for v in r])
                buf2.seek(0)
                cp.write(buf2.getvalue())
            print(f"  inserted {len(rows):,} target rows")

        cur.execute("SELECT count(*) FROM npn.source_assay WHERE snapshot_id=%s", (S,))
        if cur.fetchone()[0]:
            print("  source_assay already populated; skipping")
        else:
            with cur.copy(
                "COPY npn.source_assay (snapshot_id, assay_chembl_id, assay_type, bao_label,"
                " description) FROM STDIN WITH (FORMAT csv, NULL '')"
            ) as cp:
                import csv as _csv
                import io as _io

                buf = _io.StringIO()
                w = _csv.writer(buf, quoting=_csv.QUOTE_MINIMAL)
                for aid, x in assays.items():
                    w.writerow([S, aid, x["type"] or "", x["bao"] or "", x["desc"] or ""])
                buf.seek(0)
                cp.write(buf.getvalue())
            print(f"  inserted {len(assays):,} assay rows")

        cur.execute("SELECT count(*) FROM npn.source_document WHERE snapshot_id=%s", (S,))
        if cur.fetchone()[0]:
            print("  source_document already populated; skipping")
        else:
            with cur.copy(
                "COPY npn.source_document (snapshot_id, document_chembl_id)"
                " FROM STDIN WITH (FORMAT csv, NULL '')"
            ) as cp:
                for d in sorted(docs):
                    cp.write(f"{S},{d}\n")
            print(f"  inserted {len(docs):,} document rows")
        conn.commit()

        for t in ("source_target", "source_assay", "source_document"):
            cur.execute(f"SELECT count(*) FROM npn.{t}")  # noqa: S608 - fixed table names
            print(f"  {t}: {cur.fetchone()[0]:,}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

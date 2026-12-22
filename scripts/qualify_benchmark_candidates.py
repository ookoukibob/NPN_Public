"""Stage B: rewrite the qualification tool to consume canonical cohort definitions.

The previous version rebuilt an accepted population in Python from registry fields
(`bao_label_in`, `assay_type_in`). That is dangerous once a registry field can be stale: a
contradictory field silently made the qualification report describe a population the builder never
constructed.

Now the accepted population IS the canonical query's result set. Composition statistics are
diagnostics attached to that population, never alternate predicates.
"""
from __future__ import annotations

import argparse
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
URL = os.environ.get("NPN_DATABASE_URL")
OUT = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"


def _db():
    return psycopg.connect(URL, connect_timeout=5)


def measure(c: dict) -> dict:
    """Measure a candidate. The accepted population comes from the canonical query, verbatim."""
    from np_core.benchmarks.patterns import cohort_params
    from np_core.db import query

    cid, tid, ep = c["candidate_id"], c["target_id"], c["endpoint"].lower()

    # ---- populations, each with its own explicitly named denominator -------------------
    with _db() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM npn.source_activity"
                    " WHERE snapshot_id=%s AND target_id=%s", (S, tid))
        universe = cur.fetchone()[0]

        cur.execute(
            "SELECT count(*) FROM npn.source_activity a"
            " JOIN npn.source_disposition d ON d.snapshot_id=a.snapshot_id"
            "   AND d.source_activity_id=a.source_activity_id"
            " WHERE a.snapshot_id=%s AND a.target_id=%s AND a.endpoint=%s"
            "   AND d.disposition='quantitative_observation'", (S, tid, ep))
        endpoint_obs = cur.fetchone()[0]

        cur.execute(
            "SELECT count(*) FROM npn.atomic_label l"
            " WHERE l.snapshot_id=%s AND l.target_id=%s AND l.endpoint=%s", (S, tid, ep))
        label_count = cur.fetchone()[0]

        cur.execute(
            "SELECT t.target_organism FROM npn.source_target t"
            " WHERE t.snapshot_id=%s AND t.target_id=%s", (S, tid))
        row = cur.fetchone()
        organism = row[0] if row else None

    # ---- the accepted population IS the canonical query -------------------------------
    params = cohort_params(S, assay_context=c.get("default_assay_context"))
    res = query.run_query(c["canonical_query"], params)
    accepted = res.frame
    acc_ids = set(accepted["source_activity_id"].astype(str))

    # ---- diagnostics on that population, labelled as diagnostics ----------------------
    diag: dict = {}
    if len(accepted):
        diag["assay_type_composition_accepted"] = {
            str(k): int(v) for k, v in accepted["assay_type"].astype(str).value_counts().items()}
        if "bao_label" in accepted.columns:
            diag["bao_label_composition_accepted"] = {
                str(k): int(v) for k, v in
                accepted["bao_label"].astype(str).value_counts().items()}
        if "assay_context" in accepted.columns:
            diag["assay_context_composition_accepted"] = {
                str(k): int(v) for k, v in
                accepted["assay_context"].astype(str).value_counts().items()}

        pot = "pki" if ep == "ki" else "pic50"
        diag["potency"] = {
            "column": pot,
            "min": float(accepted[pot].min()),
            "max": float(accepted[pot].max()),
            "median": float(accepted[pot].median()),
            "at_or_below_zero": int((accepted[pot] <= 0).sum()),
            "above_14": int((accepted[pot] > 14).sum()),
        }
        doc_counts = accepted["document_chembl_id"].astype(str).value_counts()
        diag["dominant_document_share"] = round(
            float(doc_counts.iloc[0]) / len(accepted), 4) if len(doc_counts) else None

    # ---- stratum populations available for this candidate ----------------------------
    strata: dict = {}
    if c.get("context_strata"):
        for s_name in c["context_strata"]:
            r = query.run_query(c["canonical_query"],
                                cohort_params(S, assay_context=s_name))
            strata[s_name] = {
                "source_activities": int(len(r.frame)),
                "compounds": int(r.frame["compound_key"].nunique()) if len(r.frame) else 0,
            }

    # ---- exclusion complement --------------------------------------------------------
    x = query.run_query(c["exclusion_query"], params)

    return {
        "candidate_id": cid,
        "target_id": tid,
        "endpoint": c["endpoint"],
        "selected_assay_context": c.get("default_assay_context"),
        "target_organism": organism,
        "populations": {
            "source_activities_on_target": universe,
            "endpoint_matched_quantitative_observations": endpoint_obs,
            "atomic_labels_for_endpoint": label_count,
            "canonical_eligible_source_activities": len(acc_ids),
            "excluded_source_activities": int(len(x.frame)),
        },
        "accepted_composition": {
            "compounds": int(accepted["compound_key"].nunique()) if len(accepted) else 0,
            "documents": int(accepted["document_chembl_id"].nunique()) if len(accepted) else 0,
            "assays": int(accepted["assay_chembl_id"].nunique()) if len(accepted) else 0,
        },
        "diagnostics": diag,
        "strata_available": strata,
        "exclusion_reasons": {k: int(v) for k, v in
                              x.frame["exclusion_reason"].value_counts().items()}
        if len(x.frame) else {},
        "query": {"name": c["canonical_query"], "version": res.version,
                  "sha256": res.sql_sha256},
        "exclusion_query": {"name": c["exclusion_query"], "version": x.version,
                            "sha256": x.sql_sha256},
    }


def judge(m: dict, c: dict) -> tuple[str, list[str]]:
    """Status from the canonical population, using stated project conventions."""
    reasons: list[str] = []
    p = m["populations"]
    a = m["accepted_composition"]
    n = p["canonical_eligible_source_activities"]

    if not m.get("target_organism"):
        return "rejected", ["target not present in the snapshot"]
    reasons.append(f"target organism: {m['target_organism']}")

    if n == 0:
        return "insufficient_evidence", reasons + ["canonical query returns no rows"]
    if n < 50:
        return "insufficient_evidence", reasons + [f"only {n} eligible rows"]
    if a["documents"] < 10:
        return "exploratory", reasons + [f"only {a['documents']} documents"]
    dds = m["diagnostics"].get("dominant_document_share")
    if dds is not None and dds > 0.80:
        return "exploratory", reasons + [f"dominant document {dds:.0%} of evidence"]

    reasons.append(f"{n:,} eligible source activities from the canonical query")
    return "ready", reasons


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    args = ap.parse_args()

    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_candidate").mkdir(parents=True, exist_ok=True)

    results = {}
    for c in reg["candidates"]:
        if args.candidate and c["candidate_id"] != args.candidate:
            continue
        if not c.get("canonical_query"):
            continue
        print(f"\n=== {c['candidate_id']} ({c['endpoint']}"
              f"{', context=' + str(c.get('default_assay_context')) if c.get('default_assay_context') else ''}) ===")
        m = measure(c)
        status, reasons = judge(m, c)
        m["status"] = status
        m["status_reasons"] = reasons
        results[c["candidate_id"]] = m

        p = m["populations"]
        a = m["accepted_composition"]
        print(f"  status            : {status}")
        for r in reasons:
            print(f"    - {r}")
        print(f"  source activities on target : {p['source_activities_on_target']:,}")
        print(f"  endpoint observations       : {p['endpoint_matched_quantitative_observations']:,}")
        print(f"  atomic labels for endpoint  : {p['atomic_labels_for_endpoint']:,}")
        print(f"  CANONICAL ELIGIBLE          : {p['canonical_eligible_source_activities']:,}")
        print(f"  excluded                    : {p['excluded_source_activities']:,}")
        print(f"  compounds / docs / assays   : {a['compounds']:,} / {a['documents']:,} / {a['assays']:,}")
        if m["strata_available"]:
            print(f"  strata available            : "
                  f"{ {k: v['source_activities'] for k, v in m['strata_available'].items()} }")
        print(f"  exclusion reasons           : {m['exclusion_reasons']}")

        (OUT / "per_candidate" / f"{c['candidate_id']}.json").write_text(
            json.dumps(m, indent=2), encoding="utf-8")

    (OUT / "qualification_summary.json").write_text(
        json.dumps({"registry_version": reg["registry_version"], "snapshot_id": S,
                    "candidates": results}, indent=2), encoding="utf-8")

    print()
    print("=== summary (canonical populations) ===")
    for k, v in results.items():
        p = v["populations"]
        print(f"  {k:14} {v['status']:22} eligible={p['canonical_eligible_source_activities']:>7,} "
              f"excluded={p['excluded_source_activities']:>7,}")
    print()
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

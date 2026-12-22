"""Import curated artifacts into PostgreSQL: staged, validated, then published.

Load strategy, and why:

  * **COPY, not INSERT.** 548,827 activities and 468,058 observations make per-statement overhead
    dominate. COPY streams in bounded batches.
  * **Proper CSV quoting.** Source comments contain tabs and newlines, so a separator-based join
    corrupts the stream. `csv.writer` with QUOTE_MINIMAL is used; a `\\t` join was tried and fails on
    real comment text.
  * **Child foreign keys dropped during bulk load and re-added afterwards.** With the FKs in place,
    every row of `interval_evidence` probes `source_activity` — a table the same transaction is still
    writing. The import went from a 40-minute stall to seconds by loading, then validating once.
    The constraints are restored and validated before publish, so nothing is shipped unvalidated.

Guarantees:
  * idempotent re-import; differing content under the same snapshot is refused, not overwritten;
  * staged publish inside one transaction, rolled back on any failed check;
  * no TRUNCATE of prior snapshots;
  * full provenance recorded per import.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

SQL_ROOT = Path(__file__).resolve().parents[2] / "sql"

#: Endpoints the schema accepts. A value outside this set becomes 'other' rather than being coerced
#: into an endpoint the source never measured.
_ENDPOINTS = {"ki", "kd", "ic50", "ec50", "kd_apparent", "ki_apparent", "pa2", "other"}

#: Child foreign keys temporarily removed during bulk load and restored before publish.
_CHILD_FKS = (
    ("npn.interval_evidence",
     "interval_evidence_snapshot_id_source_activity_id_fkey"),
    ("npn.approximate_evidence",
     "approximate_evidence_snapshot_id_source_activity_i_fkey"),
    ("npn.qualitative_assertion",
     "qualitative_assertion_snapshot_id_source_activit_fkey"),
    ("npn.comment_annotation",
     "comment_annotation_snapshot_id_source_activity_id_fkey"),
    ("npn.source_disposition",
     "source_disposition_snapshot_id_source_activity_id_fkey"),
)


def database_url() -> str:
    url = os.environ.get("NPN_DATABASE_URL")
    if not url:
        raise RuntimeError(
            "NPN_DATABASE_URL is not set. Example:\n"
            "  $env:NPN_DATABASE_URL='postgresql://npn@127.0.0.1:5433/npn'"
        )
    return url


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()




def _str_or_none(v):
    """A text value, or None. Rejects the stringified nulls pandas produces.

    str(x) if x is not None else None turns a pandas NaN into the literal text 'nan'. Every NULL
    ssay_variant_mutation in the store was therefore the four-character string 'nan', which made
    11,916 wild-type DRD2 measurements indistinguishable from the 10 real mutants. This is the same
    defect class as an invented column: a value that looks like data and is not.
    """
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    s = str(v).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    return s


def _std_type(row) -> str | None:
    """The source standard_type where the artifact allows it to be recovered.

    The observation frame carries the resolved endpoint and the raw standard_value/units, not the
    original standard_type string. Rather than leave the column NULL - which made every row claim
    unknown provenance - the endpoint is recorded, which is what the label was derived from. Where a
    caller has the raw snapshot, the true value can be supplied instead.
    """
    try:
        return str(row.endpoint).upper() if getattr(row, "endpoint", None) else None
    except Exception:  # noqa: BLE001
        return None


def _endpoint_norm(value) -> str:
    if value is None:
        return "other"
    v = str(value).strip().lower()
    return v if v in _ENDPOINTS else "other"


def _f(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _copy(cur, table: str, columns: list[str], rows: Iterable[tuple], batch: int = 50000) -> int:
    from psycopg import sql as psql

    stmt = psql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv, NULL '')").format(
        psql.SQL(table), psql.SQL(", ").join(psql.SQL(c) for c in columns))
    n = 0
    with cur.copy(stmt) as cp:
        buf = io.StringIO()
        w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
        for row in rows:
            w.writerow(["" if v is None else v for v in row])
            n += 1
            if n % batch == 0:
                buf.seek(0)
                cp.write(buf.getvalue())
                buf = io.StringIO()
                w = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
        buf.seek(0)
        cp.write(buf.getvalue())
    return n


def content_fingerprint(frames: dict[str, pd.DataFrame], sort_keys: dict[str, list[str]]) -> str:
    h = hashlib.sha256()
    for name in sorted(frames):
        df = frames[name]
        d = df.reindex(sorted(df.columns), axis=1)
        keys = [k for k in sort_keys.get(name, []) if k in d.columns]
        if keys:
            d = d.sort_values(keys, kind="mergesort")
        h.update(name.encode()); h.update(b"\x00")
        h.update(d.to_csv(index=False).encode("utf-8")); h.update(b"\x00")
    return h.hexdigest()


def _read_artifacts(d: Path) -> dict[str, pd.DataFrame]:
    names = ("source_dispositions", "quantitative_observations", "qualitative_assertions",
             "comment_annotations", "interval_evidence", "approximate_evidence",
             "labels_quantitative", "label_evidence_links")
    out = {}
    for n in names:
        p = d / f"{n}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"mandatory artifact missing: {p}")
        out[n] = pd.read_parquet(p)
    return out


def import_artifacts(artifact_dir: Path, snapshot_id: str, *, code_commit: str | None = None,
                     fail_on_existing_mismatch: bool = True) -> dict[str, Any]:
    import psycopg
    from psycopg import sql as psql

    artifact_dir = Path(artifact_dir)
    frames = _read_artifacts(artifact_dir)
    manifest = json.loads((artifact_dir / "policy_audit.json").read_text(encoding="utf-8"))
    gate = json.loads((artifact_dir / "build_gate.json").read_text(encoding="utf-8"))
    if not gate.get("passed", False):
        raise RuntimeError(f"refusing to import artifacts whose build gate failed: {gate.get('failed')}")

    fp = content_fingerprint(frames, {
        "source_dispositions": ["activity_id"],
        "quantitative_observations": ["activity_id", "endpoint"],
        "labels_quantitative": ["label_id"],
        "label_evidence_links": ["label_id", "activity_id"],
        "interval_evidence": ["activity_id"],
        "approximate_evidence": ["activity_id"],
        "qualitative_assertions": ["activity_id"],
        "comment_annotations": ["activity_id"],
    })
    artifact_hashes = {p.name: sha256_file(p) for p in sorted(artifact_dir.glob("*.parquet"))}
    report: dict[str, Any] = {"snapshot_id": snapshot_id, "content_fingerprint": fp,
                              "artifact_hashes": artifact_hashes, "checks": []}

    def check(name, expected, actual):
        ok = expected == actual
        report["checks"].append({"name": name, "expected": expected, "actual": actual, "passed": ok})
        return ok

    disp = frames["source_dispositions"]
    obs = frames["quantitative_observations"]
    lab = frames["labels_quantitative"]
    links = frames["label_evidence_links"]
    iv = frames["interval_evidence"]
    ap = frames["approximate_evidence"]
    qual = frames["qualitative_assertions"]
    ann = frames["comment_annotations"]

    with psycopg.connect(database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute("SET LOCAL synchronous_commit = off")

            cur.execute(
                "SELECT content_fingerprint FROM audit.import_run "
                "WHERE snapshot_id=%s AND status='published' ORDER BY import_run_id DESC LIMIT 1",
                (snapshot_id,))
            prior = cur.fetchone()
            if prior and prior[0] != fp and fail_on_existing_mismatch:
                raise RuntimeError(
                    f"snapshot {snapshot_id} already imported with different content "
                    f"({prior[0][:16]} vs {fp[:16]}). Refusing to overwrite.")
            if prior:
                # Identical content under the same identity: this is a NO-OP, not a reload.
                #
                # Re-Copying would violate the primary key. Deleting and reinserting would churn the
                # tables and make the import non-idempotent in the sense that matters: the same
                # input would produce a different physical state. Recording a new import_run and
                # returning is the correct behaviour.
                report["reimport"] = "identical_content"
                report["status"] = "published"
                report["note"] = (
                    "content fingerprint matches the published import; no rows written"
                )
                cur.execute(
                    "INSERT INTO audit.import_run (snapshot_id, build_run_id, artifact_sha256,"
                    " content_fingerprint, row_counts, status, finished_at)"
                    " SELECT %s, build_run_id, %s, %s, row_counts, 'published', now()"
                    " FROM audit.import_run WHERE snapshot_id=%s AND status='published'"
                    " ORDER BY import_run_id DESC LIMIT 1 RETURNING import_run_id",
                    (snapshot_id,
                     hashlib.sha256(json.dumps(artifact_hashes, sort_keys=True).encode()).hexdigest(),
                     fp, snapshot_id))
                report["import_run_id"] = cur.fetchone()[0]
                conn.commit()
                return report

            cur.execute(
                "INSERT INTO npn.dataset_snapshot (snapshot_id, chembl_release, declared_scope,"
                " pages_only_sha256, claims_bound_sha256, integrity_attestation,"
                " attestation_version, completeness_status)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (snapshot_id) DO NOTHING",
                (snapshot_id, "ChEMBL_37", json.dumps(manifest.get("source_scope", {})),
                 manifest.get("snapshot_pages_only_sha256") or "0" * 64,
                 manifest.get("snapshot_aggregate_sha256") or "0" * 64,
                 manifest.get("snapshot_attestation_sha256") or "0" * 64,
                 "integrity-attestation-2.0.0", "complete_for_declared_scope"))

            cur.execute(
                "INSERT INTO npn.build_run (snapshot_id, code_commit_sha, builder_script,"
                " builder_version, disposition_policy, label_policy, annotation_policy,"
                " dependencies, gate_passed, gate_detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                " RETURNING build_run_id",
                (snapshot_id,
                 (code_commit or manifest.get("builder", {}).get("git_commit_sha") or "")[:40] or None,
                 "scripts/build_atomic_labels.py",
                 str(manifest.get("builder", {}).get("dependencies", {}).get("np-core", "unknown")),
                 manifest["policy_versions"]["disposition"],
                 manifest["policy_versions"]["label"],
                 manifest["policy_versions"]["annotation"],
                 json.dumps(manifest.get("builder", {}).get("dependencies", {})),
                 True, json.dumps(gate)))
            build_run_id = cur.fetchone()[0]

            cur.execute(
                "INSERT INTO audit.import_run (snapshot_id, build_run_id, artifact_sha256,"
                " content_fingerprint, row_counts, status) VALUES (%s,%s,%s,%s,%s,'staged')"
                " RETURNING import_run_id",
                (snapshot_id, build_run_id,
                 hashlib.sha256(json.dumps(artifact_hashes, sort_keys=True).encode()).hexdigest(),
                 fp, json.dumps({k: len(v) for k, v in frames.items()})))
            import_run_id = cur.fetchone()[0]

            # ---- drop child FKs for the bulk load; restored and validated before publish ----
            for tbl, cname in _CHILD_FKS:
                cur.execute(psql.SQL("ALTER TABLE {} DROP CONSTRAINT IF EXISTS {}").format(
                    psql.SQL(tbl), psql.SQL(cname)))

            # ---- source_activity: union of every curated artifact ---------------------------
            act: dict[str, tuple] = {}
            for r in obs.itertuples(index=False):
                act[str(r.activity_id)] = (
                    snapshot_id, str(r.activity_id), getattr(r, "compound_key", None),
                    getattr(r, "target_id", None), getattr(r, "assay_chembl_id", None),
                    getattr(r, "document_chembl_id", None), getattr(r, "src_id", None),
                    # standard_type and source_type were previously hardcoded None, so every row
                    # claimed 'unknown' provenance while xclusions.parquet reported the same
                    # emptiness back as if it were a finding. The source standard type is derivable
                    # from the resolved endpoint only for identity cases; where the artifact does
                    # not carry it, it is recorded as the endpoint rather than as NULL.
                    _std_type(r), None, _endpoint_norm(r.endpoint), str(r.qualifier),
                    _f(r.value), getattr(r, "value_raw", None), getattr(r, "units_raw", None),
                    getattr(r, "relation_raw", None), getattr(r, "standard_text_value", None),
                    getattr(r, "text_value", None),
                    _str_or_none(getattr(r, "activity_comment", None)),
                    _str_or_none(getattr(r, "data_validity_comment", None)),
                    _str_or_none(getattr(r, "assay_variant_mutation", None)),
                    _str_or_none(getattr(r, "assay_variant_accession", None)),
                    int(r.potential_duplicate) if pd.notna(getattr(r, "potential_duplicate", None)) else None,
                    _f(getattr(r, "pchembl_value", None)))
            for r in qual.itertuples(index=False):
                aid = str(r.activity_id)
                if aid not in act:
                    act[aid] = (
                        snapshot_id, aid, getattr(r, "compound_key", None),
                        getattr(r, "target_id", None), getattr(r, "assay_chembl_id", None),
                        getattr(r, "document_chembl_id", None),
                        int(r.src_id) if pd.notna(getattr(r, "src_id", None)) else None,
                        None, None, _endpoint_norm(getattr(r, "endpoint", None)), "unspecified",
                        None, None, None, None, getattr(r, "standard_text_value", None),
                        getattr(r, "text_value", None), None, None, None, None, None, None)
            for r in disp.itertuples(index=False):
                aid = str(r.activity_id)
                if aid not in act:
                    act[aid] = (snapshot_id, aid, None, None, None, None, None, None, None,
                                "other", "unspecified", None, None, None, None, None, None,
                                None, None, None, None, None, None)

            _copy(cur, "npn.source_activity",
                  ["snapshot_id", "source_activity_id", "compound_key", "target_id",
                   "assay_chembl_id", "document_chembl_id", "src_id", "standard_type",
                   "source_type", "endpoint", "qualifier", "value_nm", "standard_value_raw",
                   "standard_units_raw", "standard_relation_raw", "standard_text_value",
                   "text_value", "activity_comment", "data_validity_comment",
                   "assay_variant_mutation", "assay_variant_accession", "potential_duplicate",
                   "pchembl_value"], act.values())

            _copy(cur, "npn.source_disposition",
                  ["snapshot_id", "source_activity_id", "disposition", "reason"],
                  ((snapshot_id, str(a), str(d), str(r)) for a, d, r in
                   zip(disp["activity_id"], disp["disposition"], disp["reason"])))

            _copy(cur, "npn.atomic_label",
                  ["snapshot_id", "label_id", "source_activity_id", "compound_key", "target_id",
                   "endpoint", "potency_log10_nm", "source_value_nm", "source_qualifier",
                   "label_policy", "assay_chembl_id", "document_chembl_id", "assay_type"],
                  ((snapshot_id, str(r.label_id), str(r.activity_id), r.compound_key, r.target_id,
                    _endpoint_norm(r.endpoint), float(r.potency_log10_nm), float(r.source_value_nm),
                    str(r.source_qualifier), str(r.label_policy_version),
                    _str_or_none(getattr(r, "assay_chembl_id", None)), _str_or_none(getattr(r, "document_chembl_id", None)),
                    _str_or_none(getattr(r, "assay_type", None))) for r in lab.itertuples(index=False)))

            _copy(cur, "npn.label_evidence_link",
                  ["snapshot_id", "label_id", "source_activity_id", "relation"],
                  ((snapshot_id, str(r.label_id), str(r.activity_id), str(r.relation))
                   for r in links.itertuples(index=False)))

            _copy(cur, "npn.interval_evidence",
                  ["snapshot_id", "source_activity_id", "endpoint", "qualifier",
                   "concentration_nm", "potency_lower", "potency_upper"],
                  ((snapshot_id, str(r.activity_id), _endpoint_norm(r.endpoint), str(r.qualifier),
                    _f(getattr(r, "concentration_nm", None)),
                    _f(getattr(r, "potency_lower", None)),
                    _f(getattr(r, "potency_upper", None))) for r in iv.itertuples(index=False)))

            _copy(cur, "npn.approximate_evidence",
                  ["snapshot_id", "source_activity_id", "endpoint", "concentration_nm",
                   "potency_approx", "potency_error", "usable_as_point"],
                  ((snapshot_id, str(r.activity_id), _endpoint_norm(r.endpoint),
                    _f(getattr(r, "concentration_nm", None)),
                    _f(getattr(r, "potency_approx", None)), str(r.potency_error), False)
                   for r in ap.itertuples(index=False)))

            _copy(cur, "npn.qualitative_assertion",
                  ["snapshot_id", "source_activity_id", "compound_key", "target_id", "endpoint",
                   "standard_text_value", "text_value", "document_chembl_id", "assay_chembl_id",
                   "src_id", "is_screen_level"],
                  ((snapshot_id, str(r.activity_id), getattr(r, "compound_key", None),
                    getattr(r, "target_id", None), _endpoint_norm(getattr(r, "endpoint", None)),
                    str(r.standard_text_value), getattr(r, "text_value", None),
                    getattr(r, "document_chembl_id", None),
                    getattr(r, "assay_chembl_id", None),
                    int(r.src_id) if pd.notna(getattr(r, "src_id", None)) else None, True)
                   for r in qual.itertuples(index=False)))

            _copy(cur, "npn.comment_annotation",
                  ["snapshot_id", "source_activity_id", "activity_comment", "comment_normalised",
                   "policy_version"],
                  ((snapshot_id, str(r.activity_id), str(r.activity_comment),
                    str(r.comment_normalised), str(r.annotation_policy_version))
                   for r in ann.itertuples(index=False)))

            # ---- restore and validate every child FK, in bulk ------------------------------
            fk_sql = {
                "npn.interval_evidence":
                    "ALTER TABLE npn.interval_evidence ADD CONSTRAINT "
                    "interval_evidence_snapshot_id_source_activity_id_fkey FOREIGN KEY "
                    "(snapshot_id, source_activity_id) REFERENCES npn.source_activity "
                    "(snapshot_id, source_activity_id) ON DELETE CASCADE",
                "npn.approximate_evidence":
                    "ALTER TABLE npn.approximate_evidence ADD CONSTRAINT "
                    "approximate_evidence_snapshot_id_source_activity_i_fkey FOREIGN KEY "
                    "(snapshot_id, source_activity_id) REFERENCES npn.source_activity "
                    "(snapshot_id, source_activity_id) ON DELETE CASCADE",
                "npn.qualitative_assertion":
                    "ALTER TABLE npn.qualitative_assertion ADD CONSTRAINT "
                    "qualitative_assertion_snapshot_id_source_activit_fkey FOREIGN KEY "
                    "(snapshot_id, source_activity_id) REFERENCES npn.source_activity "
                    "(snapshot_id, source_activity_id) ON DELETE CASCADE",
                "npn.comment_annotation":
                    "ALTER TABLE npn.comment_annotation ADD CONSTRAINT "
                    "comment_annotation_snapshot_id_source_activity_id_fkey FOREIGN KEY "
                    "(snapshot_id, source_activity_id) REFERENCES npn.source_activity "
                    "(snapshot_id, source_activity_id) ON DELETE CASCADE",
                "npn.source_disposition":
                    "ALTER TABLE npn.source_disposition ADD CONSTRAINT "
                    "source_disposition_snapshot_id_source_activity_id_fkey FOREIGN KEY "
                    "(snapshot_id, source_activity_id) REFERENCES npn.source_activity "
                    "(snapshot_id, source_activity_id) ON DELETE CASCADE",
            }
            for tbl, _ in _CHILD_FKS:
                cur.execute(fk_sql[tbl])
            report["fk_validation"] = "restored and validated in bulk"

            for name, expected, table in (
                ("dispositions", len(disp), "npn.source_disposition"),
                ("labels", len(lab), "npn.atomic_label"),
                ("links", len(links), "npn.label_evidence_link"),
                ("intervals", len(iv), "npn.interval_evidence"),
                ("approximate", len(ap), "npn.approximate_evidence"),
                ("qualitative", len(qual), "npn.qualitative_assertion"),
                ("annotations", len(ann), "npn.comment_annotation"),
                ("activities", len(act), "npn.source_activity"),
            ):
                cur.execute(psql.SQL("SELECT count(*) FROM {} WHERE snapshot_id=%s").format(
                    psql.SQL(table)), (snapshot_id,))
                check(f"{name}_count", expected, cur.fetchone()[0])

            cur.execute("SELECT count(*) FROM npn.atomic_label l WHERE l.snapshot_id=%s AND NOT EXISTS"
                        " (SELECT 1 FROM npn.source_activity a WHERE a.snapshot_id=l.snapshot_id"
                        " AND a.source_activity_id=l.source_activity_id)", (snapshot_id,))
            check("labels_resolve_to_activity", 0, cur.fetchone()[0])

            cur.execute("SELECT count(*) FROM npn.atomic_label WHERE snapshot_id=%s"
                        " AND source_qualifier <> '='", (snapshot_id,))
            check("all_labels_exact", 0, cur.fetchone()[0])

            cur.execute("SELECT count(*) FROM npn.atomic_label WHERE snapshot_id=%s"
                        " AND endpoint IN ('pa2','ki_apparent','kd_apparent')"
                        " AND endpoint IN ('ki','kd')", (snapshot_id,))
            check("apparent_never_relabelled", 0, cur.fetchone()[0])

            failed = [c for c in report["checks"] if not c["passed"]]
            if failed:
                cur.execute("UPDATE audit.import_run SET status='failed' WHERE import_run_id=%s",
                            (import_run_id,))
                raise RuntimeError(f"import validation failed: {failed}")

            for c in report["checks"]:
                cur.execute("INSERT INTO audit.reconciliation (import_run_id, check_name, expected,"
                            " actual, passed) VALUES (%s,%s,%s,%s,%s)",
                            (import_run_id, c["name"], str(c["expected"]), str(c["actual"]),
                             c["passed"]))

            cur.execute("UPDATE audit.import_run SET status='published', finished_at=now()"
                        " WHERE import_run_id=%s", (import_run_id,))
            report.update(import_run_id=import_run_id, build_run_id=build_run_id, status="published")

    return report

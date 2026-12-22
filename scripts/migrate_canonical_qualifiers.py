"""Versioned canonical-store remediation migration. NOT APPLIED — requires owner authorization.

Design principles, each enforced by a check below:

  1. NO historical value is overwritten. The qualifier correction is append-only; the original stays readable.
  2. Placeholder removal is idempotent, confined to the two audited columns, and logged before it happens.
  3. The correction is DERIVED FROM THE SOURCE, never guessed. A row whose payload does not support the
     correction is recorded as REJECTED, not silently dropped.
  4. Any failure aborts the whole transaction.
  5. Authorization is an EXACT value, not truthiness.

    python scripts/migrate_canonical_qualifiers.py --dry-run
    NPN_OWNER_AUTHORIZED=1 python scripts/migrate_canonical_qualifiers.py \
        --apply --expected-before-digest <digest printed by the dry run>

Phase 3.8.9 changes, from the independent review of the Phase 3.8.8 script:

  F1  the gate checked truthiness: `0`, `false`, `yes` and whitespace all passed. It now requires the
      exact string "1". Anything else is refused with exit 3 before any connection is opened.
  F2  the 10 refused rows were only warned about on stderr. They are now recorded in
      `npn.qualifier_correction_rejected` with a reason, so a consumer can tell them apart from the
      82,186 rows whose source simply declares no relation.
  F3  any inserted correction immediately took effect through the view — a proposed correction was
      indistinguishable from an approved one. Corrections now carry `status` (PROPOSED | APPROVED |
      REJECTED), default PROPOSED, and the view applies only APPROVED rows. `--approve` (owner-gated)
      is a separate step.
  F4  `--apply` did not require the before-digest, and the digest omitted the comment columns it
      nulls. The digest now covers them, and `--apply` refuses without a matching digest.
  F5  the sentinel UPDATE had no audit. `npn.sentinel_removal_log` records the pre-change count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

MIGRATION_VERSION = "qualifier-restore-1.2.0"
CORRECTION_VERSION = "relation-restore-1.0.0"
SNAPSHOT = "chembl-snapshot-20261201T075425Z"
AUTH_VALUE = "1"

DDL = """
CREATE TABLE IF NOT EXISTS npn.qualifier_correction (
    snapshot_id            text        NOT NULL,
    source_activity_id     text        NOT NULL,
    previous_qualifier     text        NOT NULL,
    corrected_qualifier    text        NOT NULL,
    previous_relation_raw  text,
    corrected_relation_raw text,
    source_evidence        text        NOT NULL,
    correction_version     text        NOT NULL,
    status                 text        NOT NULL DEFAULT 'PROPOSED',
    created_at             timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (snapshot_id, source_activity_id, correction_version),
    CONSTRAINT qualifier_correction_status_valid
        CHECK (status IN ('PROPOSED', 'APPROVED', 'REJECTED')),
    CONSTRAINT qualifier_correction_changes_something
        CHECK (corrected_qualifier <> previous_qualifier)
);

CREATE TABLE IF NOT EXISTS npn.qualifier_correction_rejected (
    snapshot_id            text        NOT NULL,
    source_activity_id     text        NOT NULL,
    source_relation_raw    text,
    reason                 text        NOT NULL,
    correction_version     text        NOT NULL,
    recorded_at            timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (snapshot_id, source_activity_id, correction_version)
);

CREATE TABLE IF NOT EXISTS npn.sentinel_removal_log (
    snapshot_id            text        NOT NULL,
    column_name            text        NOT NULL,
    rows_nulled            integer     NOT NULL,
    migration_version      text        NOT NULL,
    logged_at              timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (snapshot_id, column_name, migration_version)
);

CREATE OR REPLACE VIEW npn.v_source_activity_corrected AS
SELECT a.snapshot_id,
       a.source_activity_id,
       a.target_id,
       a.endpoint,
       COALESCE(c.corrected_qualifier, a.qualifier) AS qualifier,
       a.qualifier                                  AS qualifier_as_stored,
       c.corrected_qualifier IS NOT NULL            AS qualifier_corrected,
       a.value_nm,
       a.activity_comment,
       a.data_validity_comment
  FROM npn.source_activity a
  LEFT JOIN (
        SELECT snapshot_id, source_activity_id, corrected_qualifier
          FROM npn.qualifier_correction
         WHERE correction_version = '{correction_version}'
           AND status = 'APPROVED'
       ) c
    ON c.snapshot_id = a.snapshot_id
   AND c.source_activity_id = a.source_activity_id;
""".format(correction_version=CORRECTION_VERSION)


def authorized() -> bool:
    """F1: the gate requires the exact value '1'. Truthiness is not authorization."""
    return os.environ.get("NPN_OWNER_AUTHORIZED") == AUTH_VALUE


def before_digest(cur) -> str:
    """A reproducible inventory of the state the plan was made against.

    F4: covers the columns the migration changes, including the two comment columns it nulls.
    """
    cur.execute("""
        SELECT snapshot_id, source_activity_id, qualifier,
               coalesce(standard_relation_raw, E'\\\\N'),
               coalesce(activity_comment, E'\\\\N'),
               coalesce(data_validity_comment, E'\\\\N')
        FROM npn.source_activity WHERE snapshot_id = %s
        ORDER BY source_activity_id
    """, (SNAPSHOT,))
    h = hashlib.sha256()
    for row in cur.fetchall():
        h.update("|".join("" if v is None else str(v) for v in row).encode())
        h.update(b"\n")
    return h.hexdigest()


def derive_corrections(cur, cache: Path) -> tuple[list[tuple], list[tuple]]:
    """Read every payload whose DB qualifier is `unspecified` and derive the correction from the source.

    Returns (corrections, rejected). A payload whose relation cannot be safely mapped is REJECTED with a
    reason — F2: it is recorded, not just warned about.
    """
    cur.execute("""SELECT source_activity_id FROM npn.source_activity
                   WHERE snapshot_id = %s AND qualifier = 'unspecified'""", (SNAPSHOT,))
    ids = {str(r[0]) for r in cur.fetchall()}
    if not ids:
        return [], []

    payloads: dict[str, dict] = {}
    for f in sorted(cache.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for a in data.get("activities", []):
            aid = str(a.get("activity_id"))
            if aid in ids:
                payloads[aid] = a
        if len(payloads) == len(ids):
            break

    out: list[tuple] = []
    rejected: list[tuple] = []
    for aid, a in payloads.items():
        sr = str(a.get("standard_relation") or "").strip()
        rr = str(a.get("relation") or "").strip()
        # Both fields must agree, and must be a known operator. Anything else is not corrected.
        if sr and sr == rr and sr in {"=", "<", ">", "<=", ">=", "~"}:
            out.append((SNAPSHOT, aid, "unspecified", sr, None, sr,
                        f"payload standard_relation={sr!r} and relation={rr!r}",
                        CORRECTION_VERSION, "PROPOSED"))
        elif not sr and not rr:
            continue  # faithful: the source declares nothing
        else:
            reason = ("relation operator cannot be safely mapped: "
                      f"standard_relation={sr!r} relation={rr!r}")
            rejected.append((SNAPSHOT, aid, (sr or rr) or None, reason, CORRECTION_VERSION))
    return out, rejected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--approve", action="store_true",
                    help="mark PROPOSED corrections APPROVED; requires owner authorization")
    ap.add_argument("--cache", default=str(REPO / "data" / "cache" / "chembl_activities"))
    ap.add_argument("--expected-before-digest", default=None)
    args = ap.parse_args()

    # F1: exact-value authorization, checked before any connection is opened.
    if (args.apply or args.approve) and not authorized():
        print("refusing — NPN_OWNER_AUTHORIZED must be exactly '1'.\n"
              "A migration that rewrites a canonical store requires explicit owner authorization; "
              "any other value (including '0', 'false', 'yes') is not authorization.",
              file=sys.stderr)
        return 3
    if not (args.dry_run or args.apply or args.approve):
        print("choose --dry-run, --apply or --approve", file=sys.stderr)
        return 2
    if args.apply and not args.expected_before_digest:
        # F4: apply must state the state it was planned against.
        print("refusing --apply without --expected-before-digest", file=sys.stderr)
        return 5

    import psycopg
    url = os.environ.get("NPN_DATABASE_URL")
    if not url:
        print("NPN_DATABASE_URL is not set", file=sys.stderr)
        return 2

    with psycopg.connect(url, connect_timeout=5) as c, c.cursor() as cur:
        digest = before_digest(cur)
        print(f"before-digest: {digest}")
        if args.expected_before_digest and digest != args.expected_before_digest:
            print("the live store does not match the digest this migration was planned against; "
                  "refusing to proceed", file=sys.stderr)
            return 4

        counts = Counter()
        cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAPSHOT,))
        counts["rows_total"] = cur.fetchone()[0]
        for col in ("activity_comment", "data_validity_comment"):
            cur.execute(f"SELECT count(*) FROM npn.source_activity "
                        f"WHERE snapshot_id=%s AND {col}='nan'", (SNAPSHOT,))
            counts[f"{col}_sentinel"] = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM npn.source_activity "
                    "WHERE snapshot_id=%s AND qualifier='unspecified'", (SNAPSHOT,))
        counts["unspecified"] = cur.fetchone()[0]

        print(f"plan: rows={counts['rows_total']:,} "
              f"comment_sentinels={counts['activity_comment_sentinel']:,} "
              f"dvc_sentinels={counts['data_validity_comment_sentinel']:,} "
              f"unspecified={counts['unspecified']:,}")

        corrections, rejected = derive_corrections(cur, Path(args.cache))
        print(f"  derived corrections: {len(corrections):,}  rejected: {len(rejected):,}")
        dist = Counter(c[3] for c in corrections)
        print(f"  corrected qualifiers: {dict(dist)}")

        if args.dry_run:
            print("\nDRY RUN: nothing written.")
            print("  would create npn.qualifier_correction, npn.qualifier_correction_rejected, "
                  "npn.sentinel_removal_log and view npn.v_source_activity_corrected")
            print(f"  would insert {len(corrections):,} PROPOSED corrections and "
                  f"{len(rejected):,} rejected records")
            print(f"  would null {counts['activity_comment_sentinel']:,} + "
                  f"{counts['data_validity_comment_sentinel']:,} sentinels, logged")
            print("  corrections are PROPOSED until --approve is run by the owner")
            return 0

        if args.approve:
            cur.execute("UPDATE npn.qualifier_correction SET status='APPROVED' "
                        "WHERE snapshot_id=%s AND correction_version=%s AND status='PROPOSED'",
                        (SNAPSHOT, CORRECTION_VERSION))
            n = cur.rowcount
            print(f"approved {n:,} corrections (only APPROVED rows are applied by the view)")
            return 0

        # ---- apply ----
        cur.execute(DDL)
        cur.executemany(
            "INSERT INTO npn.qualifier_correction (snapshot_id, source_activity_id, "
            "previous_qualifier, corrected_qualifier, previous_relation_raw, "
            "corrected_relation_raw, source_evidence, correction_version, status) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING", corrections)
        cur.executemany(
            "INSERT INTO npn.qualifier_correction_rejected (snapshot_id, source_activity_id, "
            "source_relation_raw, reason, correction_version) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT DO NOTHING", rejected)

        # F5: log before nulling.
        for col in ("activity_comment", "data_validity_comment"):
            cur.execute(
                "INSERT INTO npn.sentinel_removal_log (snapshot_id, column_name, rows_nulled, "
                "migration_version) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (SNAPSHOT, col, counts[f"{col}_sentinel"], MIGRATION_VERSION))
        cur.execute("UPDATE npn.source_activity SET activity_comment=NULL "
                    "WHERE snapshot_id=%s AND activity_comment='nan'", (SNAPSHOT,))
        cur.execute("UPDATE npn.source_activity SET data_validity_comment=NULL "
                    "WHERE snapshot_id=%s AND data_validity_comment='nan'", (SNAPSHOT,))

        # ---- validation: abort on any disagreement ----
        cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAPSHOT,))
        if cur.fetchone()[0] != counts["rows_total"]:
            raise SystemExit("row count changed; rolling back")
        for col in ("activity_comment", "data_validity_comment"):
            cur.execute(f"SELECT count(*) FROM npn.source_activity "
                        f"WHERE snapshot_id=%s AND {col}='nan'", (SNAPSHOT,))
            if cur.fetchone()[0] != 0:
                raise SystemExit(f"{col} still has sentinels; rolling back")
        cur.execute("SELECT count(*) FROM npn.qualifier_correction")
        if cur.fetchone()[0] != len(corrections):
            raise SystemExit("correction count mismatch; rolling back")
        cur.execute("SELECT count(*) FROM npn.qualifier_correction_rejected")
        if cur.fetchone()[0] != len(rejected):
            raise SystemExit("rejected count mismatch; rolling back")

        print(f"\nAPPLIED {MIGRATION_VERSION}: {len(corrections):,} PROPOSED corrections, "
              f"{len(rejected):,} rejected, "
              f"{counts['activity_comment_sentinel'] + counts['data_validity_comment_sentinel']:,} "
              f"sentinels nulled (logged)")
        print("corrections take effect only after --approve; the original `qualifier` is unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

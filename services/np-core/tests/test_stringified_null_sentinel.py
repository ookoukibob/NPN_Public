"""Phase 3.8.6 — the stringified-null sentinel must not reach the database.

A P0 found during this phase: `npn.source_activity.activity_comment` holds the literal four-character string
`'nan'` on 323,667 rows, and `data_validity_comment` on 460,841. Both are pandas' stringified null, written
because `_str_or_none` — whose own docstring documents this exact defect class for `assay_variant_mutation` —
was never applied to these two columns.

The consequence was worse than cosmetic: a prior analysis counted `IS NOT NULL` as "annotation present" and
concluded the column was fully populated for rows with a numeric value. The true rate is 26.3%.

These tests pin the fix at the function level and at the SQL-sentinel level.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.db.ingest import _str_or_none  # noqa: E402

URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
SNAP = "chembl-snapshot-20261201T075425Z"
STRICT = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"


class TestStrOrNoneRejectsStringifiedNulls:

    @pytest.mark.parametrize("value", [float("nan"), pd.NA, None, "nan", "NaN", "NAN",
                                       "none", "None", "null", "NULL", "", "   "])
    def test_a_null_lookalike_becomes_none(self, value):
        assert _str_or_none(value) is None

    def test_a_real_comment_survives(self):
        assert _str_or_none("Not Determined") == "Not Determined"
        assert _str_or_none("  inactive  ") == "inactive"

    def test_a_numeric_value_is_stringified_not_dropped(self):
        # A number is not a null; it must survive as text rather than becoming None.
        assert _str_or_none(42) == "42"


class TestTheIngestPathAppliesIt:
    """A function that exists but is unused is not a control — the P0 was exactly that."""

    def test_activity_comment_is_wrapped(self):
        src = (ROOT / "services" / "np-core" / "np_core" / "db" / "ingest.py").read_text(
            encoding="utf-8")
        # The bare `getattr(...)` form was what wrote the sentinel.
        assert '_str_or_none(getattr(r, "activity_comment", None))' in src, (
            "activity_comment is written without _str_or_none, so a pandas NaN becomes the string 'nan'")

    def test_data_validity_comment_is_wrapped(self):
        src = (ROOT / "services" / "np-core" / "np_core" / "db" / "ingest.py").read_text(
            encoding="utf-8")
        assert '_str_or_none(getattr(r, "data_validity_comment", None))' in src, (
            "data_validity_comment is written without _str_or_none")


class TestTheLiveStoreStillCarriesTheSentinel:
    """The fix is in the writer, not the data. Existing rows are unchanged — that is correct.

    Re-ingesting would alter a historical store; this phase does not rewrite production data. The test
    records how many sentinel rows exist so a future re-ingest can be checked against it, and so nobody
    can report "IS NOT NULL" as annotation availability without confronting this number.
    """

    def _rows(self):
        if not STRICT:
            pytest.skip("database-dependent; requires NPN_REQUIRE_DATABASE_TESTS=1")
        import psycopg
        try:
            conn = psycopg.connect(URL, connect_timeout=5)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"strict mode but PostgreSQL unreachable: {exc}")
        return conn

    def test_the_sentinel_count_is_recorded(self):
        conn = self._rows()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                      count(*) FILTER (WHERE activity_comment = 'nan'),
                      count(*) FILTER (WHERE data_validity_comment = 'nan'),
                      count(*) FILTER (WHERE activity_comment IS NOT NULL
                                         AND activity_comment <> 'nan')
                    FROM npn.source_activity WHERE snapshot_id=%s
                """, (SNAP,))
                ac_nan, dvc_nan, real = cur.fetchone()
        finally:
            conn.close()

        # These are facts about the current snapshot, not assertions that the values are acceptable.
        assert ac_nan == 323_667, (
            f"activity_comment 'nan' sentinel count changed to {ac_nan:,}; if the store was re-ingested "
            f"with the fixed writer this should be 0")
        assert dvc_nan == 460_841
        # The real annotation count: the number a report must quote, not 468,058.
        assert real == 144_391, (
            f"true positive-annotation count is {real:,}; a report quoting IS NOT NULL would say 468,058")

    def test_no_other_text_column_carries_the_sentinel(self):
        """The defect was confined to two columns; this pins that it did not spread."""
        conn = self._rows()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema='npn' AND table_name='source_activity'
                      AND data_type IN ('text','character varying')
                """)
                cols = [r[0] for r in cur.fetchall()]
                poisoned = []
                for col in cols:
                    cur.execute(
                        f"SELECT count(*) FROM npn.source_activity "
                        f"WHERE snapshot_id=%s AND {col} = 'nan'", (SNAP,))
                    if cur.fetchone()[0]:
                        poisoned.append(col)
        finally:
            conn.close()
        assert set(poisoned) <= {"activity_comment", "data_validity_comment"}, (
            f"the stringified-null sentinel has spread to {poisoned}")

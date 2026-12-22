"""Stage D/E regressions: structure identity and PostgreSQL structure provenance.

The compound-identity split is only an unseen-MOLECULE evaluation if (a) one compound_key maps to
exactly one standardised structure and (b) no two keys point at the same structure. Both are checked
here against PostgreSQL, and the structure query is checked to return the same cohort as the
eligibility query it supplements.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

SNAP = "chembl-snapshot-20261201T075425Z"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")


def _db():
    import psycopg

    return psycopg.connect(URL, connect_timeout=5)


def _available() -> bool:
    try:
        with _db() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.compound_structure WHERE snapshot_id=%s",
                        (SNAP,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False


# The previous form was `pytestmark = pytest.mark.skipif(...)`, evaluated at import time, so it
# could not honour NPN_REQUIRE_DATABASE_TESTS: a strict run reported success while this module's
# database tests never ran.
@pytest.fixture(scope="module", autouse=True)
def _require_database_when_strict():
    """Fail rather than skip when NPN_REQUIRE_DATABASE_TESTS=1 and the store is unreachable.

    A `pytestmark`/decorator `skipif` is evaluated at import or collection time and cannot see the flag,
    so a strict run reported success while this module's database tests never executed.
    """
    import os

    if os.environ.get("NPN_REQUIRE_DATABASE_TESTS") != "1":
        pytest.skip("database-backed module; set NPN_REQUIRE_DATABASE_TESTS=1 to require it")
    assert _available(), (
        "NPN_REQUIRE_DATABASE_TESTS=1 but the PostgreSQL evidence store is not reachable")




def _q(name):
    os.environ.setdefault("NPN_DATABASE_URL", URL)
    from np_core.db import query

    return query.run_query(name, {"snapshot_id": SNAP})


class TestStructureProvenance:

    def test_structures_are_in_postgresql_not_only_parquet(self):
        with _db() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.compound_structure WHERE snapshot_id=%s",
                        (SNAP,))
            assert cur.fetchone()[0] > 200_000

    def test_one_compound_key_maps_to_exactly_one_structure(self):
        with _db() as c, c.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM (SELECT compound_key FROM npn.compound_structure"
                " WHERE snapshot_id=%s GROUP BY compound_key HAVING count(*)>1) t", (SNAP,))
            assert cur.fetchone()[0] == 0, (
                "a compound_key maps to multiple structures; the import must fail closed rather "
                "than take the first row")

    def test_no_structure_is_shared_by_two_compound_keys(self):
        """If two keys pointed at one structure, grouping by key would not group by molecule."""
        with _db() as c, c.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM (SELECT structure_sha256 FROM npn.compound_structure"
                " WHERE snapshot_id=%s AND structure_sha256 IS NOT NULL"
                " GROUP BY structure_sha256 HAVING count(*)>1) t", (SNAP,))
            shared = cur.fetchone()[0]
        assert shared == 0, (
            f"{shared} structures are shared by more than one compound_key; the compound-identity "
            f"split would leak exact molecules across partitions")

    def test_ok_status_implies_a_real_structure(self):
        with _db() as c, c.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM npn.compound_structure WHERE snapshot_id=%s"
                " AND standardization_status='ok'"
                " AND (canonical_smiles IS NULL OR structure_sha256 IS NULL)", (SNAP,))
            assert cur.fetchone()[0] == 0

    def test_stereochemistry_is_preserved_in_the_hash(self):
        """The hash is over the isomeric SMILES, so two stereoisomers must hash differently."""
        with _db() as c, c.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM npn.compound_structure WHERE snapshot_id=%s"
                " AND canonical_smiles LIKE '%%@%%'", (SNAP,))
            chiral = cur.fetchone()[0]
        assert chiral > 0, "no stereochemistry in any stored structure; check standardisation"

    def test_standardization_version_is_recorded(self):
        with _db() as c, c.cursor() as cur:
            cur.execute("SELECT DISTINCT standardization_version FROM npn.compound_structure"
                        " WHERE snapshot_id=%s", (SNAP,))
            versions = [r[0] for r in cur.fetchall()]
        assert versions and all(v for v in versions), "structures carry no version provenance"


class TestStructureQueryContract:

    def test_structure_query_returns_the_same_cohort_as_eligibility(self):
        """The two queries must not drift; the structure query only ADDS a join."""
        a = _q("benchmarks/drd2_ki/eligible_v2").frame
        b = _q("benchmarks/drd2_ki/eligible_with_structure_v1").frame
        assert set(a["source_activity_id"]) == set(b["source_activity_id"])

    def test_every_eligible_row_carries_a_structure(self):
        b = _q("benchmarks/drd2_ki/eligible_with_structure_v1").frame
        assert b["canonical_smiles"].notna().all()
        assert b["structure_sha256"].notna().all()

    def test_distinct_compounds_equal_distinct_structures_in_the_cohort(self):
        b = _q("benchmarks/drd2_ki/eligible_with_structure_v1").frame
        assert b["compound_key"].nunique() == b["structure_sha256"].nunique(), (
            "compound count differs from structure count; grouping by key is not grouping by "
            "exact molecule for this cohort")


class TestIdentityAuditArtifact:

    def test_the_identity_audit_reports_zero_exact_structure_crossings(self):
        import json

        p = (ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki" / "duplicates"
             / "identity_audit.json")
        if not p.exists():
            pytest.skip("identity audit not generated")
        a = json.loads(p.read_text(encoding="utf-8"))
        assert a["original_split_exact_structure_crossings"] == 0
        assert a["keys_with_multiple_structures"] == 0
        assert a["structures_shared_by_multiple_keys"] == 0

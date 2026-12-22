"""Stage A/B regressions: the exclusion ledger must be the exact complement of eligibility.

The defect these guard against: `exclusions_v2` anti-joined on "has a DRD2 Ki binding label" rather
than "is in the eligible set", so 11 records carrying such a label but failing another v2 condition
(mutants, implausible potency) vanished from both sets.

These tests run against PostgreSQL and check actual source activity ID sets, never a count the SQL
itself produced.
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
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAP,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False


# The previous form was `pytestmark = pytest.mark.skipif(...)`, evaluated at import time, so it
# could not honour NPN_REQUIRE_DATABASE_TESTS: a strict run reported success while this module
# never executed.
@pytest.fixture(scope="module", autouse=True)
def _require_database_when_strict():
    """Fail rather than skip when NPN_REQUIRE_DATABASE_TESTS=1 and the store is unreachable.

    A module-level `pytestmark = pytest.mark.skipif(...)` is evaluated at import time and cannot see the
    flag, so a strict run reported success while this module never executed.
    """
    import os

    if os.environ.get("NPN_REQUIRE_DATABASE_TESTS") != "1":
        pytest.skip("database-backed module; set NPN_REQUIRE_DATABASE_TESTS=1 to require it")
    assert _available(), (
        "NPN_REQUIRE_DATABASE_TESTS=1 but the PostgreSQL evidence store is not reachable")



def _query(name):
    os.environ.setdefault("NPN_DATABASE_URL", URL)
    from np_core.db import query

    return query.run_query(name, {"snapshot_id": SNAP})


def _candidate_ids() -> set[str]:
    with _db() as c, c.cursor() as cur:
        cur.execute(
            "SELECT source_activity_id FROM npn.source_activity"
            " WHERE snapshot_id=%s AND target_id='TGT_DRD2_HUMAN'", (SNAP,))
        return {r[0] for r in cur.fetchall()}


class TestExclusionPartition:

    def test_eligible_and_excluded_partition_the_candidate_universe(self):
        cand = _candidate_ids()
        elig = set(_query("benchmarks/drd2_ki/eligible_v2").frame["source_activity_id"].astype(str))
        excl = set(_query("benchmarks/drd2_ki/exclusions_v3").frame["source_activity_id"].astype(str))
        assert elig | excl == cand, (
            f"partition does not cover the universe: missing {len(cand - (elig | excl))}, "
            f"extra {len((elig | excl) - cand)}")
        assert not (elig & excl), f"{len(elig & excl)} activities are both eligible and excluded"

    def test_the_exclusion_ledger_has_one_row_per_activity(self):
        df = _query("benchmarks/drd2_ki/exclusions_v3").frame
        assert len(df) == df["source_activity_id"].nunique(), (
            "an activity has multiple exclusion rows; a one-to-many label join multiplied rows")

    def test_no_unresolved_reason_bucket(self):
        df = _query("benchmarks/drd2_ki/exclusions_v3").frame
        unresolved = int((df["exclusion_reason"] == "UNRESOLVED").sum())
        assert unresolved == 0, (
            f"{unresolved} activities fell through the reason hierarchy into UNRESOLVED")

    def test_mutant_records_with_a_ki_label_are_excluded_not_missing(self):
        """The specific defect: a mutant with a binding label used to vanish entirely."""
        excl = _query("benchmarks/drd2_ki/exclusions_v3").frame
        mutants = excl[excl["exclusion_reason"] == "mutant_receptor_not_wild_type"]
        assert len(mutants) >= 10, (
            f"only {len(mutants)} mutant exclusions; the 10 mutant records with binding labels "
            f"may be missing from the ledger again")
        assert mutants["assay_variant_mutation"].notna().all()

    def test_implausible_potency_records_are_excluded(self):
        excl = _query("benchmarks/drd2_ki/exclusions_v3").frame
        imp = excl[excl["exclusion_reason"] == "implausible_potency"]
        assert len(imp) >= 1, "the pKi<=0 record is missing from the exclusion ledger"

    def test_v2_eligibility_is_unchanged_by_the_v3_accounting_fix(self):
        """The fix must correct the ledger WITHOUT altering the eligible cohort."""
        elig = _query("benchmarks/drd2_ki/eligible_v2").frame
        assert len(elig) == 11_358, (
            f"eligible cohort changed to {len(elig)}; v3 was meant to be an accounting fix only")

    def test_eligible_rows_satisfy_every_v2_predicate(self):
        elig = _query("benchmarks/drd2_ki/eligible_v2").frame
        assert (elig["endpoint"].astype(str) == "ki").all()
        assert (elig["ki_nm"] > 0).all()
        assert elig["pki"].notna().all()
        assert (elig["pki"] > 0).all(), "a row with pKi<=0 reached the eligible cohort"
        assert elig["assay_type"].astype(str).eq("B").all(), "a non-binding assay is eligible"
        assert elig["assay_variant_mutation"].isna().all(), "a mutant receptor is eligible"


class TestPotencyBoundary:
    """The boundary must be justified by source evidence, not by a convenient number."""

    def test_the_boundary_excludes_exactly_the_pki_at_or_below_zero_rows(self):
        elig = _query("benchmarks/drd2_ki/eligible_v2").frame
        excl = _query("benchmarks/drd2_ki/exclusions_v3").frame
        imp = excl[excl["exclusion_reason"] == "implausible_potency"]
        # Every excluded-by-boundary row must genuinely be at or below zero.
        assert (imp["potency_log10_nm"] <= 0).all(), (
            "a row excluded as implausible is not actually at pKi<=0")
        # And no eligible row may be at or below zero.
        assert (elig["pki"] > 0).all()

    def test_the_boundary_is_the_only_potency_cut(self):
        """No hidden upper-potency cap: high-potency rows must survive."""
        elig = _query("benchmarks/drd2_ki/eligible_v2").frame
        assert elig["pki"].max() > 10, (
            "the highest-potency row is unexpectedly low; an upper cutoff may have been introduced")


class TestExclusionReasonPrecedence:

    def test_a_non_quantitative_disposition_outranks_endpoint_reasons(self):
        """A record that is not a quantitative observation must not be called wrong_endpoint."""
        excl = _query("benchmarks/drd2_ki/exclusions_v3").frame
        non_quant = excl[~excl["disposition"].isin(["quantitative_observation"])]
        if len(non_quant) == 0:
            pytest.skip("no non-quantitative DRD2 rows to check")
        for r in non_quant.itertuples(index=False):
            assert r.exclusion_reason in (
                "no_disposition", "no_atomic_label", "annotation_only",
                "no_compound_identity", "structure_outside_size_policy",
                "qualitative_source_assertion", "rejected", "unresolved",
            ), f"{r.source_activity_id}: disposition {r.disposition} got reason {r.exclusion_reason}"

    def test_missing_label_outranks_endpoint(self):
        excl = _query("benchmarks/drd2_ki/exclusions_v3").frame
        nl = excl[excl["exclusion_reason"] == "no_atomic_label"]
        assert len(nl) > 0
        assert nl["potency_log10_nm"].isna().all(), (
            "a row labelled no_atomic_label carries a potency, so it did have a label")

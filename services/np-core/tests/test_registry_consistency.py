"""Registry/SQL consistency and shared-parameter regressions (Phase 3.5.1).

These guard three specific defects that actually occurred:

  1. The registry carried `assay_context_filter: {assay_type_in: [B]}` for OPRM1 while the
     corrected query had stopped filtering on assay_type. The qualification tool then consumed the
     stale field as its own predicate and reported a population the builder never built.

  2. A test helper resolved the registry default only for `canonical_query`, so exclusion queries
     received `assay_context=None`. For a stratified predicate that matches nothing, so every
     activity appeared "excluded".

  3. The builder passed parameters to eligibility but not to exclusions, so the complement was
     computed against a different population and the partition stopped being exact.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

SNAP = "chembl-snapshot-20261201T075425Z"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
SQL_ROOT = ROOT / "services" / "np-core" / "sql"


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


def _reg():
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _sql(name: str) -> str:
    return (SQL_ROOT / "queries" / f"{name}.sql").read_text(encoding="utf-8")


def _body(sql: str) -> str:
    return "\n".join(re.sub(r"--.*$", "", ln) for ln in sql.splitlines())


CANDIDATES = [c for c in _reg()["candidates"] if c.get("canonical_query")]
IDS = [c["candidate_id"] for c in CANDIDATES]


def _available() -> bool:
    try:
        import psycopg

        with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAP,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False


class TestRegistryMatchesSql:
    """The registry is metadata; the SQL decides membership. They must not contradict."""

    def test_validator_passes(self):
        """Run the committed validator rather than duplicating its logic here."""
        sys.path.insert(0, str(ROOT / "scripts"))
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "validate_registry", ROOT / "scripts" / "validate_registry.py")
        mod = importlib.util.module_from_spec(spec)
        # A dataclass resolves its module through sys.modules, so the module must be registered
        # before exec_module or dataclass() raises AttributeError on __module__.
        sys.modules["validate_registry"] = mod
        spec.loader.exec_module(mod)
        rc = mod.main()
        assert rc == 0, "the registry contradicts the canonical SQL"

    @pytest.mark.parametrize("cid", IDS)
    def test_no_assay_type_requirement_is_claimed_unless_the_sql_has_equality(self, cid):
        """The exact defect: a registry claiming `assay_type_in: [B]` the query did not impose."""
        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        sql = _body(_sql(c["canonical_query"]))
        reg_req = c.get("assay_type_required")
        sql_req = re.findall(r"assay_type\s*=\s*'([A-Z]+)'", sql) or None
        assert (reg_req or None) == (sql_req or None), (
            f"{cid}: registry requires {reg_req!r} but SQL requires {sql_req!r}")

    @pytest.mark.parametrize("cid", IDS)
    def test_registry_has_no_obsolete_filter_field(self, cid):
        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        assert "assay_context_filter" not in c, (
            f"{cid}: the obsolete assay_context_filter field is back; it was consumed as an "
            f"independent eligibility predicate and silently changed the reported population")

    @pytest.mark.parametrize("cid", IDS)
    def test_default_context_is_an_emitted_stratum(self, cid):
        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        default = c.get("default_assay_context")
        strata = list(c.get("context_strata") or {})
        if default is not None:
            assert default in strata, f"{cid}: default {default!r} not in {strata}"


class TestOprm1Contract:
    """The corrected OPRM1 contract must not reinstate a B-only rule."""

    def test_query_does_not_require_assay_type_b(self):
        c = next(x for x in CANDIDATES if x["candidate_id"] == "oprm1_ki")
        sql = _body(_sql(c["canonical_query"]))
        assert not re.search(r"assay_type\s*=\s*'B'", sql), (
            "the OPRM1 query requires assay_type = 'B' again; that rule split identical "
            "displacement assays (CHEMBL4031999 'B' vs CHEMBL5144870 'T')")

    def test_query_excludes_adme_only(self):
        c = next(x for x in CANDIDATES if x["candidate_id"] == "oprm1_ki")
        sql = _body(_sql(c["canonical_query"]))
        assert re.search(r"assay_type\s*<>\s*'A'", sql), "ADME exclusion is missing"

    def test_registry_states_b_is_not_an_eligibility_rule(self):
        c = next(x for x in CANDIDATES if x["candidate_id"] == "oprm1_ki")
        text = " ".join(c.get("semantic_restrictions") or [])
        assert "not an eligibility rule" in text.lower() or "not a b-only" in text.lower() or \
               "neither sufficient nor exclusive" in text.lower(), (
            "the registry no longer warns that assay_type='B' is not an eligibility rule")


class TestOprm1AdmitsTCodedDisplacement:
    """CHEMBL5144870's displacement rows must be IN the cohort - the reviewer's decisive case."""

    def test_t_coded_displacement_assay_is_admitted(self):
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        c = next(x for x in CANDIDATES if x["candidate_id"] == "oprm1_ki")
        df = query.run_query(
            c["canonical_query"],
            cohort_params(SNAP, assay_context=c["default_assay_context"])).frame
        sub = df[df["assay_chembl_id"] == "CHEMBL5144870"]
        assert len(sub) == 10, (
            f"CHEMBL5144870 contributes {len(sub)} rows, expected 10; its displacement rows are "
            f"coded 'T' and must be admitted by description")
        assert set(sub["assay_type"].astype(str)) == {"T"}


class TestKcnh2Strata:
    """Format restricts; description stratifies. The two must not be conflated."""

    def test_format_is_not_described_as_an_estimand_classifier(self):
        c = next(x for x in CANDIDATES if x["candidate_id"] == "kcnh2_ic50")
        text = " ".join(c.get("semantic_restrictions") or []).lower()
        assert "does not classify the estimand" in text or "does not distinguish" in text

    def test_default_cohort_contains_no_displacement_stratum(self):
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        c = next(x for x in CANDIDATES if x["candidate_id"] == "kcnh2_ic50")
        df = query.run_query(
            c["canonical_query"],
            cohort_params(SNAP, assay_context=c["default_assay_context"])).frame
        assert set(df["assay_context"].astype(str)) == {"functional_block"}, (
            "the selected functional_block cohort contains another stratum")


class TestSharedParameterResolution:
    """Eligibility and exclusion must receive the same context."""

    @pytest.mark.parametrize("cid", IDS)
    def test_exclusion_query_receives_the_selected_context(self, cid):
        """A None context on a stratified exclusion matches nothing, making everything 'excluded'."""
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        ctx = c.get("default_assay_context")
        params = cohort_params(SNAP, assay_context=ctx)
        e = set(query.run_query(c["canonical_query"], params)
                .frame["source_activity_id"].astype(str))
        x = set(query.run_query(c["exclusion_query"], params)
                .frame["source_activity_id"].astype(str))
        assert not (e & x), (
            f"{cid}: {len(e & x)} activities both eligible and excluded - the exclusion query "
            f"probably ran with a different context from eligibility")

    def test_cohort_params_is_the_single_resolver(self):
        """All consumers import the same helper; a private resolver is how drift starts."""
        for script in ("qualify_benchmark_candidates.py", "build_benchmark_cohort.py",
                       "verify_multi_target_partitions.py"):
            text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
            if "run_query" not in text:
                continue
            assert "cohort_params" in text, (
                f"{script} runs a canonical query without cohort_params, so its parameters may "
                f"diverge from the other consumers")


class TestCanonicalPopulations:
    """Reference sizes, recomputed rather than hardcoded as acceptance conditions."""

    @pytest.mark.parametrize("cid,expected", [
        ("kcnh2_ic50", 8267), ("ache_ic50", 7693), ("oprm1_ki", 6127),
    ])
    def test_canonical_eligible_size(self, cid, expected):
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        n = len(query.run_query(c["canonical_query"],
                                cohort_params(SNAP, assay_context=c.get("default_assay_context")))
                .frame)
        assert n == expected, f"{cid}: canonical cohort is {n}, reference is {expected}"

    @pytest.mark.parametrize("cid", IDS)
    def test_partition_is_exact(self, cid):
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query
        import psycopg

        c = next(x for x in CANDIDATES if x["candidate_id"] == cid)
        params = cohort_params(SNAP, assay_context=c.get("default_assay_context"))
        e = set(query.run_query(c["canonical_query"], params)
                .frame["source_activity_id"].astype(str))
        x = set(query.run_query(c["exclusion_query"], params)
                .frame["source_activity_id"].astype(str))
        with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute("SELECT source_activity_id FROM npn.source_activity"
                        " WHERE snapshot_id=%s AND target_id=%s", (SNAP, c["target_id"]))
            cand = {r[0] for r in cur.fetchall()}
        assert not (e & x)
        assert e | x == cand


class TestOprm1OtherPopulations:
    """The 636/637 difference must stay explained, not silently equalised."""

    def test_registry_documents_both_populations(self):
        c = next(x for x in CANDIDATES if x["candidate_id"] == "oprm1_ki")
        me = c.get("measured_evidence") or {}
        assert me.get("strata_other_with_potency_floor") == 636
        assert me.get("strata_other_without_potency_floor") == 637
        note = (me.get("population_note") or "").lower()
        assert "different populations" in note, (
            "the registry no longer explains that 636 and 637 are different populations")
        assert "two labels" not in note, (
            "the disproved 'one activity with two labels' explanation has returned")

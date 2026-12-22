"""PostgreSQL integration tests: schema contract and canonical SQL behaviour.

WHAT THESE TESTS ARE FOR

Earlier phases verified database behaviour only on the developer machine. These run in CI against a real
PostgreSQL service container, so the schema contract and the canonical SQL are exercised on every push.

WHAT THEY ARE NOT

They do not verify the scientific cohorts. A hosted runner carries no ChEMBL snapshot, so no test here may
claim that DRD2 has 11,358 activities. The fixture below is a handful of hand-built rows, chosen to exercise
specific filter rules; passing here means the rules behave, not that the data is right.

Skipping rules: every test needs a database. If NPN_DATABASE_URL is unreachable the tests SKIP in normal
mode and FAIL when NPN_REQUIRE_DATABASE_TESTS=1 — an unreachable database in strict mode is a defect, not a
convenience.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
STRICT = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"
SNAP = "ci-fixture-snapshot"


def _connect():
    import psycopg

    return psycopg.connect(URL, connect_timeout=5)


@pytest.fixture(scope="module")
def db():
    """A connection to the migrated schema, or a skip/fail per the strict flag."""
    try:
        conn = _connect()
    except Exception as exc:  # noqa: BLE001
        if STRICT:
            pytest.fail(f"NPN_REQUIRE_DATABASE_TESTS=1 but PostgreSQL is unreachable: {exc}")
        pytest.skip(f"PostgreSQL unavailable: {type(exc).__name__}")
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('npn.source_activity')")
            if cur.fetchone()[0] is None:
                if STRICT:
                    pytest.fail("schema npn is not migrated")
                pytest.skip("npn schema not present; run scripts/apply_migrations.py")
        yield conn
    finally:
        conn.close()


class TestSchemaContract:
    """The schema the canonical SQL depends on must exist with its constraints."""

    def test_core_tables_exist(self, db):
        with db.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema='npn' ORDER BY 1")
            tables = {r[0] for r in cur.fetchall()}
        required = {
            "source_activity", "source_assay", "source_document", "source_target",
            "compound_structure", "source_disposition", "atomic_label",
            "interval_evidence", "approximate_evidence", "label_evidence_link",
            "qualitative_assertion", "schema_version",
        }
        missing = required - tables
        assert not missing, f"schema is missing required tables: {sorted(missing)}"

    def test_primary_keys_exist(self, db):
        with db.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM information_schema.table_constraints "
                "WHERE constraint_schema='npn' AND constraint_type='PRIMARY KEY'")
            n = cur.fetchone()[0]
        assert n >= 10, f"only {n} primary keys; the schema may be partially migrated"

    def test_schema_version_is_recorded(self, db):
        with db.cursor() as cur:
            cur.execute("SELECT version FROM npn.schema_version ORDER BY applied_at DESC LIMIT 1")
            row = cur.fetchone()
        assert row is not None, "no schema_version row: migrations did not record a version"
        assert row[0] >= 3, f"schema version {row[0]} is older than the canonical v3"

    def test_canonical_views_exist(self, db):
        with db.cursor() as cur:
            cur.execute(
                "SELECT table_name FROM information_schema.views WHERE table_schema='npn'")
            views = {r[0] for r in cur.fetchall()}
        expected = {"v_exact_measurement", "v_interval_measurement", "v_approximate_measurement"}
        missing = expected - views
        assert not missing, f"canonical views missing: {sorted(missing)}"


class TestCanonicalSqlExecutes:
    """Every LIVE canonical query must execute against the migrated schema.

    'LIVE' means referenced by the candidate registry. Historical versions are kept for reproducibility but
    are not run here: two of them use constructs a later PostgreSQL rejects, and rewriting a historical
    query would destroy the record it exists to preserve.
    """

    def _live_queries(self):
        import yaml

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        out = set()
        for c in reg["candidates"]:
            for key in ("canonical_query", "exclusion_query"):
                if c.get(key):
                    out.add(c[key])
        return sorted(out)

    def test_registry_references_at_least_the_four_cohorts(self):
        live = self._live_queries()
        assert len(live) >= 4, f"only {len(live)} live queries found in the registry"

    def test_each_live_query_runs(self, db):
        import re

        from np_core.benchmarks.patterns import cohort_params

        qdir = ROOT / "services" / "np-core" / "sql" / "queries"
        failures = []
        for stem in self._live_queries():
            p = qdir / f"{stem}.sql"
            assert p.exists(), f"registry references a missing query: {stem}"
            body = "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines()
                             if not ln.strip().startswith("--"))
            params = cohort_params(SNAP, assay_context=None)
            for name in re.findall(r"%\((\w+)\)s", body):
                params.setdefault(name, "")
            try:
                with db.cursor() as cur:
                    cur.execute(body, params)
                    cur.fetchall()
            except Exception as exc:  # noqa: BLE001
                failures.append((stem, str(exc).splitlines()[0][:90]))
        assert not failures, "live canonical queries failed to execute:\n" + "\n".join(
            f"  {s}: {e}" for s, e in failures)


class TestCohortFilterBehaviourOnAFixture:
    """Do the cohort rules behave on a small purpose-built fixture?

    The fixture is inserted into a temporary snapshot id and removed afterwards. It is NOT a simulation of
    ChEMBL: it is four rows chosen to make each rule's outcome unambiguous.
    """

    FIX = "ci-fixture-snapshot"

    def _cleanup(self, db) -> None:
        """Remove the fixture rows, starting from a known-good transaction state.

        If a prior statement failed the session is aborted and every subsequent command reports
        InFailedSqlTransaction, hiding the original cause. Rolling back first makes cleanup unconditional.
        """
        db.rollback()
        with db.cursor() as cur:
            for table in ("source_disposition", "atomic_label", "source_activity",
                          "compound_structure", "source_assay", "source_target",
                          "source_document", "dataset_snapshot"):
                try:
                    cur.execute(f"DELETE FROM npn.{table} WHERE snapshot_id=%s", (self.FIX,))
                except Exception:  # noqa: BLE001 - a table without snapshot_id is simply skipped
                    db.rollback()
        db.commit()

    def test_the_drd2_ki_eligible_query_rejects_mutants_and_functional_assays(self, db):
        """Insert four DRD2 activities that differ only in the properties the SQL constrains.

        Expected: only the wild-type binding assay with a plausible potency survives.

        Column requirements were read from the live schema rather than assumed — every table here has
        NOT NULL columns without defaults, and guessing them produced three successive insert failures
        before the real shape was consulted.
        """
        self._cleanup(db)
        try:
            with db.cursor() as cur:
                cur.execute(
                    "INSERT INTO npn.dataset_snapshot (snapshot_id, chembl_release, declared_scope, "
                    "pages_only_sha256, claims_bound_sha256, integrity_attestation, "
                    "attestation_version, completeness_status) "
                    "VALUES (%s,'CI-FIXTURE',%s::json,%s,%s,'fixture','ci-1','fixture') "
                    "ON CONFLICT DO NOTHING",
                    (self.FIX, '{"note": "test fixture, not a real snapshot"}', "0" * 64, "0" * 64))
                cur.execute(
                    "INSERT INTO npn.source_target (snapshot_id, target_id) "
                    "VALUES (%s,'TGT_DRD2_HUMAN') ON CONFLICT DO NOTHING", (self.FIX,))
                cur.execute(
                    "INSERT INTO npn.source_document (snapshot_id, document_chembl_id) "
                    "VALUES (%s,'CIDOC') ON CONFLICT DO NOTHING", (self.FIX,))

                rows = [
                    # (activity_id, compound_key, variant, value_nm, qualifier, assay_type)
                    ("A_KEEP", "CK_KEEP", None, 10.0, "=", "B"),
                    ("A_MUTANT", "CK_MUT", "E181V", 10.0, "=", "B"),
                    ("A_FUNCTIONAL", "CK_FUNC", None, 10.0, "=", "F"),
                    ("A_CENSORED", "CK_CENS", None, 10.0, ">", "B"),
                ]

                # One assay per activity: assay_type lives on source_assay, which has no target_id column.
                for i, (_aid, _ck, _variant, _val, _qual, atype) in enumerate(rows):
                    cur.execute(
                        "INSERT INTO npn.source_assay (snapshot_id, assay_chembl_id, assay_type) "
                        "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                        (self.FIX, f"CIASSAY{i}", atype))

                import math

                for i, (aid, ck, variant, val, qual, atype) in enumerate(rows):
                    cur.execute(
                        "INSERT INTO npn.compound_structure (snapshot_id, compound_key, "
                        "standardization_version, standardization_status, inchikey, canonical_smiles, "
                        "structure_sha256) "
                        "VALUES (%s,%s,'fixture-v1','ok',%s,'CCO',%s) ON CONFLICT DO NOTHING",
                        (self.FIX, ck, f"IK{ck}", "0" * 64))
                    cur.execute(
                        "INSERT INTO npn.source_activity (snapshot_id, source_activity_id, "
                        "compound_key, target_id, assay_chembl_id, document_chembl_id, endpoint, "
                        "qualifier, value_nm, pchembl_value, standard_relation_raw, "
                        "assay_variant_mutation) "
                        "VALUES (%s,%s,%s,'TGT_DRD2_HUMAN',%s,'CIDOC','ki',%s,%s,%s,%s,%s)",
                        (self.FIX, aid, ck, f"CIASSAY{i}", qual, val,
                         -math.log10(val * 1e-9), qual, variant))
                    cur.execute(
                        "INSERT INTO npn.source_disposition (snapshot_id, source_activity_id, "
                        "disposition, reason) VALUES (%s,%s,'quantitative_observation','fixture')",
                        (self.FIX, aid))
                    # A censored row is a real source activity but must NOT carry an atomic label: the
                    # `label_requires_exact` constraint enforces that, which is exactly L2's guarantee.
                    # The fixture therefore omits the label for the censored row -- and if the constraint
                    # were ever dropped, the assertion below would still catch the row reaching the cohort.
                    if qual != "=":
                        continue
                    cur.execute(
                        "INSERT INTO npn.atomic_label (snapshot_id, label_id, source_activity_id, "
                        "compound_key, target_id, endpoint, potency_log10_nm, source_value_nm, "
                        "source_qualifier, label_policy, assay_chembl_id, document_chembl_id, "
                        "assay_type) VALUES (%s,%s,%s,%s,'TGT_DRD2_HUMAN','ki',%s,%s,%s,"
                        "'atomic-label-1.0.0',%s,'CIDOC',%s)",
                        (self.FIX, f"L_{aid}", aid, ck,
                         -math.log10(val * 1e-9), val, qual, f"CIASSAY{i}", atype))
            db.commit()

            body = "\n".join(
                ln for ln in (ROOT / "services" / "np-core/sql/queries/benchmarks/drd2_ki"
                              / "eligible_v2.sql").read_text(encoding="utf-8").splitlines()
                if not ln.strip().startswith("--"))
            with db.cursor() as cur:
                cur.execute(body, {"snapshot_id": self.FIX, "assay_context": "displacement"})
                kept = {r[1] for r in cur.fetchall()}

            assert "A_KEEP" in kept, "the wild-type quantitative binding row was excluded"
            assert "A_MUTANT" not in kept, "a mutant-receptor row was admitted"
            assert "A_FUNCTIONAL" not in kept, "a functional assay row was admitted"
            assert "A_CENSORED" not in kept, "a censored (non-'=') row was admitted"
        finally:
            self._cleanup(db)

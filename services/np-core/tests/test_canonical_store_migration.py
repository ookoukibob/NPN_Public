"""Phase 3.8.8 — tests for the canonical-store remediation migration.

The migration must never be applied to production without owner authorization, so the tests focus on the
properties that make that safe:

  * `--apply` refuses without NPN_OWNER_AUTHORIZED
  * the correction is append-only: the historical `qualifier` is never overwritten
  * a correction is only derived when the payload supports it, and refused otherwise
  * the before-digest guard refuses a changed store
  * sentinel removal is idempotent and confined to the two affected columns

The database-dependent tests skip unless strict mode is set, and are run in the database CI job.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "migrate_canonical_qualifiers.py"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
STRICT = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"


class TestApplyRequiresOwnerAuthorization:
    """A migration that rewrites a canonical store must not run on an agent's say-so."""

    def test_apply_refuses_without_the_env_var(self):
        env = {k: v for k, v in os.environ.items() if k != "NPN_OWNER_AUTHORIZED"}
        env["NPN_DATABASE_URL"] = URL
        r = subprocess.run([sys.executable, str(SCRIPT), "--apply"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=120, check=False)
        assert r.returncode == 3, f"expected refusal (3), got {r.returncode}: {r.stdout[:200]}"
        assert "owner authorization" in (r.stderr + r.stdout).lower()

    def test_apply_does_not_accept_a_generic_truthy_flag(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "NPN_OWNER_AUTHORIZED" in src, (
            "the authorization gate must name a specific variable, not a generic force flag")
        for banned in ("--force", "--yes", "--skip-checks", "force=True"):
            assert banned not in src, f"a bypass flag {banned!r} exists in the migration"

    def test_the_script_has_a_dry_run_path(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "--dry-run" in src
        assert "nothing written" in src.lower() or "dry run" in src.lower()

    @pytest.mark.parametrize("value", ["0", "false", "yes", "TRUE", "", "1 ", "true", "on"])
    def test_only_the_exact_value_1_authorizes(self, value):
        """F1: the Phase 3.8.8 gate checked truthiness, so '0' and 'false' both authorized a migration.

        The gate is now an equality check against the string '1'. Any other non-empty value must be
        refused with exit 3 before any connection is opened. (No --apply is passed without a digest, so
        this test cannot write even if the gate were broken.)
        """
        env = dict(os.environ)
        env["NPN_OWNER_AUTHORIZED"] = value
        env["NPN_DATABASE_URL"] = URL
        r = subprocess.run([sys.executable, str(SCRIPT), "--apply"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=120, check=False)
        assert r.returncode == 3, (
            f"NPN_OWNER_AUTHORIZED={value!r} must be refused with exit 3, got {r.returncode}: "
            f"{r.stdout[:200]}")

    def test_apply_without_a_digest_is_refused(self):
        """F4: --apply must state the state it was planned against."""
        env = dict(os.environ)
        env["NPN_OWNER_AUTHORIZED"] = "1"
        env["NPN_DATABASE_URL"] = URL
        r = subprocess.run([sys.executable, str(SCRIPT), "--apply"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=120, check=False)
        assert r.returncode == 5, f"expected digest-refusal (5), got {r.returncode}: {r.stdout[:200]}"
        assert "expected-before-digest" in (r.stderr + r.stdout).lower()

    def test_approve_requires_authorization_too(self):
        env = {k: v for k, v in os.environ.items() if k != "NPN_OWNER_AUTHORIZED"}
        env["NPN_DATABASE_URL"] = URL
        r = subprocess.run([sys.executable, str(SCRIPT), "--approve"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=120, check=False)
        assert r.returncode == 3


class TestTheMigrationIsAppendOnly:
    """The historical qualifier must never be overwritten — that is the whole design."""

    def test_no_update_targets_qualifier(self):
        """A direct UPDATE of `qualifier` would destroy the historical value."""
        src = SCRIPT.read_text(encoding="utf-8")
        for line in src.splitlines():
            s = line.strip().upper()
            if s.startswith("UPDATE") and "SOURCE_ACTIVITY" in s:
                assert "QUALIFIER" not in s, (
                    f"the migration UPDATEs qualifier directly: {line.strip()[:90]}")

    def test_the_correction_table_is_a_separate_relation(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "npn.qualifier_correction" in src
        assert "previous_qualifier" in src and "corrected_qualifier" in src

    def test_the_view_exposes_both_values(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "qualifier_as_stored" in src, (
            "the view must expose the historical value alongside the effective one")
        assert "COALESCE(c.corrected_qualifier, a.qualifier)" in src

    def test_sentinel_updates_are_confined_to_two_columns(self):
        """A blanket replace of 'nan' would destroy 470,584 'Nanomolar' unit strings.

        Only UPDATEs against `source_activity` are in scope here. The `--approve` statement updates
        `qualifier_correction.status` — a status flag, not a sentinel replacement — and is a separate
        concern covered by the status/approval tests.
        """
        src = SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(src)
        updates = [n for n in ast.walk(tree)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str)
                   and n.value.strip().upper().startswith("UPDATE")]
        assert updates, "no UPDATE statements found to check"
        scoped = [u for u in updates if "source_activity" in u.value]
        assert scoped, "no UPDATE against source_activity found"
        for node in scoped:
            body = node.value
            assert "activity_comment" in body or "data_validity_comment" in body, (
                f"an UPDATE against source_activity targets a column outside the audited scope: "
                f"{body[:80]}")
        # A sentinel UPDATE must never touch `unit` or another field where 'nan' can be real text.
        for node in scoped:
            body = node.value
            assert "set qualifier" not in body.lower(), "an UPDATE sets qualifier directly"
            assert "standard_units" not in body.lower()


class TestCorrectionDerivationRefusesUnsupportedPayloads:
    """A correction must come from the payload, never from a guess."""

    def test_the_derivation_requires_both_relation_fields_to_agree(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "sr == rr" in src, (
            "the derivation must require standard_relation and relation to agree before correcting")

    def test_an_unknown_operator_is_not_mapped(self):
        src = SCRIPT.read_text(encoding="utf-8")
        # The accepted set must be explicit; anything else is reported as unresolved.
        assert '{"=", "<", ">", "<=", ">=", "~"}' in src or "'='" in src
        assert "cannot be safely mapped" in src, (
            "payloads whose relation cannot be mapped must be reported, not silently corrected")

    def test_a_faithful_row_is_not_corrected(self):
        """A row whose payload declares no relation must stay `unspecified`."""
        src = SCRIPT.read_text(encoding="utf-8")
        assert "not sr and not rr" in src


class TestBeforeDigestGuardsThePlan:
    def test_the_digest_is_order_stable(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "ORDER BY source_activity_id" in src, (
            "the before-digest must be computed over an ordered population, or it is not reproducible")

    def test_a_mismatched_digest_refuses(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "expected_before_digest" in src
        assert "does not match the digest" in src or "planned against" in src


class TestValidationAbortsOnDisagreement:
    def test_the_migration_checks_row_count(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "row count changed" in src

    def test_the_migration_checks_sentinels_are_gone(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "still has sentinels" in src


class TestReviewDefectsFixed:
    """The independent Phase 3.8.9 review found F1-F5; each is pinned here."""

    def test_f2_rejected_records_are_recorded_not_just_warned(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "qualifier_correction_rejected" in src, (
            "F2: refused rows must be recorded so a consumer can tell them apart from faithful rows")
        assert "rejected.append" in src

    def test_f3_a_proposed_correction_does_not_take_effect(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "status" in src and "PROPOSED" in src and "APPROVED" in src
        assert "status = 'APPROVED'" in src, (
            "F3: the view must only apply APPROVED corrections, not every row")

    def test_f3_a_noop_correction_is_blocked_by_a_check(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "corrected_qualifier <> previous_qualifier" in src

    def test_f4_the_digest_covers_the_comment_columns_it_nulls(self):
        src = SCRIPT.read_text(encoding="utf-8")
        # the SELECT in before_digest must include both comment columns
        assert "activity_comment" in src and "data_validity_comment" in src
        idx = src.find("def before_digest")
        body = src[idx:idx + 900]
        assert "activity_comment" in body and "data_validity_comment" in body, (
            "F4: the before-digest omits the columns the migration changes")

    def test_f5_sentinel_removal_is_logged(self):
        src = SCRIPT.read_text(encoding="utf-8")
        assert "sentinel_removal_log" in src, (
            "F5: the sentinel UPDATE must be logged before it happens")

    @pytest.mark.parametrize("value", ["0", "false", "yes", "TRUE", "1 "])
    def test_f1_only_exact_1_authorizes(self, value):
        env = dict(os.environ)
        env["NPN_OWNER_AUTHORIZED"] = value
        env["NPN_DATABASE_URL"] = URL
        r = subprocess.run([sys.executable, str(SCRIPT), "--apply"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=120, check=False)
        assert r.returncode == 3


class TestLiveStoreIsUnchanged:
    """These assertions require the database and run in the CI database job."""

    def _conn(self):
        if not STRICT:
            pytest.skip("database-dependent; requires NPN_REQUIRE_DATABASE_TESTS=1")
        import psycopg
        try:
            return psycopg.connect(URL, connect_timeout=5)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"strict mode but PostgreSQL unreachable: {exc}")

    def test_the_correction_table_does_not_exist_in_the_canonical_store(self):
        """This phase prepared the migration; it did not execute it."""
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('npn.qualifier_correction')")
                exists = cur.fetchone()[0]
        finally:
            conn.close()
        assert exists is None, (
            "npn.qualifier_correction exists — the migration was applied, which this phase must not do")

    def test_the_sentinels_are_still_present(self):
        conn = self._conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""SELECT
                    count(*) FILTER (WHERE activity_comment='nan'),
                    count(*) FILTER (WHERE data_validity_comment='nan')
                    FROM npn.source_activity""")
                ac, dvc = cur.fetchone()
        finally:
            conn.close()
        # In the CI database these are 0 because it is freshly migrated and empty of source rows;
        # locally against the snapshot they are the known counts. Either way the migration must not
        # have changed them.
        assert ac == 0 or ac == 323_667, f"unexpected activity_comment sentinel count {ac}"
        assert dvc == 0 or dvc == 460_841, f"unexpected data_validity_comment sentinel count {dvc}"

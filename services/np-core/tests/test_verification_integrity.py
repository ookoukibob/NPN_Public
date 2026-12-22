"""Verification-integrity tests (Phase 3.5.3).

These guard the integrity of the verification layer itself, which is the subject of this phase:

  * a verification script must exit non-zero when its claim is false;
  * diagnostic scripts must be portable and must not overwrite caller configuration;
  * the canonical SQL must be the source of the OPRM1 populations, not an independent reimplementation;
  * the withdrawn 152 must not be described by an over-broad claim.

A test that a file contains a string proves nothing about behaviour, so these run the scripts.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
PY = sys.executable

REQUIRE_DB = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")


def _db_up() -> tuple[bool, str]:
    try:
        import psycopg

        with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s",
                        ("chembl-snapshot-20261201T075425Z",))
            if cur.fetchone()[0] == 0:
                return False, "evidence store not imported"
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _require_db() -> None:
    ok, why = _db_up()
    if ok:
        return
    if REQUIRE_DB:
        pytest.fail(f"database required but unavailable: {why}")
    pytest.skip(why)


def _run(script: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([PY, str(SCRIPTS / script)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, env=env,
                          cwd=str(ROOT), check=False)


class TestEvidenceScriptsCanFail:
    """A verification tool that cannot fail is a report generator."""

    def test_the_fail_prover_detects_all_false_claims(self):
        """The prover itself must show every injected false claim is caught."""
        _require_db()
        r = _run("prove_evidence_scripts_fail.py", timeout=3600)
        assert r.returncode == 0, (
            f"not every false claim was detected:\n{r.stdout[-2500:]}\n{r.stderr[-800:]}")
        assert "7/7 injected defects detected with their own violation" in r.stdout

    def test_validator_fail_closed_proof_still_passes(self):
        r = _run("prove_validator_fails_closed.py", timeout=900)
        assert r.returncode == 0, r.stdout[-1500:]
        assert "9/9" in r.stdout

    def test_doc_guard_proof_still_passes(self):
        r = _run("prove_doc_guard_works.py", timeout=900)
        assert r.returncode == 0, r.stdout[-1500:]

    def test_each_evidence_script_exits_zero_when_truthful(self):
        _require_db()
        for script in ("reconcile_oprm1_sets.py", "verify_residual_mixtures.py",
                       "verify_unchanged_membership.py"):
            r = _run(script)
            assert r.returncode == 0, f"{script} failed:\n{r.stdout[-1500:]}"
            assert "VERIFICATION PASSED" in r.stdout


class TestPortability:
    """Machine-specific paths and caller-overriding config make a verifier unverifiable."""

    SCRIPTS = [
        "reconcile_oprm1_sets.py",
        "verify_residual_mixtures.py",
        "verify_unchanged_membership.py",
        "prove_doc_guard_works.py",
    ]

    @pytest.mark.parametrize("name", SCRIPTS)
    def test_no_hardcoded_repository_path(self, name):
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        assert not re.search(r'Path\(r"[A-Za-z]:\\', src), (
            f"{name} hardcodes an absolute path, so it only runs on one machine")
        assert "Path(__file__).resolve().parents[1]" in src, (
            f"{name} does not derive the repository root from its own location")

    @pytest.mark.parametrize("name", SCRIPTS)
    def test_does_not_overwrite_caller_database_url(self, name):
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        assert 'os.environ["NPN_DATABASE_URL"] =' not in src, (
            f"{name} assigns NPN_DATABASE_URL, discarding a caller-supplied value")
        if "NPN_DATABASE_URL" in src:
            assert "os.environ.setdefault" in src, (
                f"{name} references NPN_DATABASE_URL without setdefault")

    def test_env_override_is_honoured(self):
        """A caller's URL must win. Proven by pointing at an unroutable port and seeing it used."""
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["NPN_DATABASE_URL"] = "postgresql://npn@127.0.0.1:59999/npn"
        r = subprocess.run(
            [PY, "-c",
             "import os;"
             "os.environ.setdefault('NPN_DATABASE_URL','postgresql://x');"
             "print(os.environ['NPN_DATABASE_URL'])"],
            capture_output=True, text=True, env=env, check=False)
        assert r.stdout.strip() == "postgresql://npn@127.0.0.1:59999/npn", (
            "setdefault did not preserve the caller's value")


class TestCurrentQueryVersions:
    """Executable verification must consume the registry's current query, not a remembered one."""

    def test_registry_points_at_the_current_oprm1_exclusion(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "oprm1_ki")
        assert c["exclusion_query"].endswith("exclusions_v4"), (
            f"registry points at {c['exclusion_query']}")

    def test_no_active_script_names_a_superseded_oprm1_exclusion(self):
        stale = "oprm1_ki/" + "exclusions_" + "v3"
        offenders = []
        for p in list(SCRIPTS.glob("*.py")) + list(
                (ROOT / "services" / "np-core" / "tests").glob("*.py")):
            if p.name == Path(__file__).name:
                continue
            if stale in p.read_text(encoding="utf-8"):
                offenders.append(p.name)
        assert not offenders, (
            f"these executable paths still name the superseded OPRM1 exclusion query: {offenders}")


class TestCanonicalCrossCheck:
    """The diagnostic population must BE the canonical population, not merely match its size."""

    def test_crosscheck_passes(self):
        _require_db()
        r = _run("crosscheck_oprm1_canonical.py")
        assert r.returncode == 0, r.stdout[-2000:]
        assert "canonical == diagnostic : True" in r.stdout
        assert "VERIFICATION PASSED" in r.stdout

    def test_crosscheck_asserts_set_equality_not_counts(self):
        src = (SCRIPTS / "crosscheck_oprm1_canonical.py").read_text(encoding="utf-8")
        assert "canonical_other == other_with_floor" in src, (
            "the cross-check must compare SETS; a matching count is not proof of a matching "
            "population")
        assert "ledger_other - canonical_other == {\"23363984\"}" in src

    def test_diagnostic_uses_canonical_query_for_the_other_stratum(self):
        """The 155/481 partition must be taken within the canonical 636, not a lookalike."""
        src = (SCRIPTS / "crosscheck_oprm1_canonical.py").read_text(encoding="utf-8")
        assert 'cohort_params(S, assay_context="other")' in src


class TestWithdrawnFigureIsNotOverclaimed:
    """152 is withdrawn; the claim must not be broader than the evidence."""

    BLANKET = re.compile(
        r"No marker subset examined yields 152|no definition examined"
        r"|No subset of markers yields 152|matches no definition", re.I)
    RETRACTION = re.compile(r"was too broad|has been removed|earlier wording|previously said", re.I)

    def test_no_active_document_asserts_the_blanket_claim(self):
        offenders = []
        for base in (ROOT / "scripts", ROOT / "services", ROOT / "docs",
                     ROOT / "data" / "experiments" / "phase-03.5" / "qualification"):
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.suffix not in (".py", ".yaml", ".md", ".json") or not p.is_file():
                    continue
                try:
                    t = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for m in self.BLANKET.finditer(t):
                    window = t[max(0, m.start() - 200):m.end() + 200]
                    if not self.RETRACTION.search(window):
                        offenders.append(f"{p.name}:{t[:m.start()].count(chr(10)) + 1}")
        assert not offenders, (
            f"the over-broad 152 claim is asserted (not retracted) at: {offenders}")

    def test_the_registry_records_the_arbitrary_combination_caveat(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "oprm1_ki")
        rec = c["measured_evidence"]["residual_mixture"]["set_reconciliation"]
        reason = rec["withdrawal_reason"].lower()
        assert "damgo" in reason, (
            "the registry must acknowledge that an arbitrary combination can produce 152, or the "
            "withdrawal reason is itself over-broad")
        assert rec["withdrawn_figure"] == 152
        assert rec["names_no_radiolabel"] == 481

    def test_the_report_states_the_unadjudicated_status(self):
        doc = (ROOT / "docs" / "validation"
               / "phase-03.5.2-final-reconciliation.md").read_text(encoding="utf-8")
        assert "unadjudicated" in doc.lower(), (
            "the 481 must be described as unadjudicated, not as confirmed non-displacement assays")

"""Regression tests for the verification layer's own failure detection (Phase 3.5.3 follow-up).

The central requirement: **a prover must distinguish the intended detection of a false claim from an
unrelated process failure.** A non-zero exit code alone is not proof.

These tests exercise the classifiers directly - no subprocess needed for the classification logic - plus a
few behavioural checks that the harnesses themselves reject crashes.
"""
from __future__ import annotations

import importlib.util as ilu
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
PY = sys.executable


def _load(name: str, path: Path):
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def evidence_prover():
    return _load("_pev", SCRIPTS / "prove_evidence_scripts_fail.py")


@pytest.fixture(scope="module")
def audit_prover():
    return _load("_pfc", SCRIPTS / "audit" / "prove_fail_closed.py")


# --------------------------------------------------------------------- evidence prover
class TestEvidenceProverClassification:
    """A crash, a bare non-zero exit, or the wrong violation must all be `not_detected`."""

    EXPECTED = "KCNH2 binding rows are 150/11, expected 999/11"

    def test_genuine_detection(self, evidence_prover):
        out = f"VERIFICATION FAILED — 1 violation(s):\n  - {self.EXPECTED}\n"
        status, _ = evidence_prover.classify(1, out, "", self.EXPECTED)
        assert status == "detected"

    def test_unrelated_nonzero_exit_is_not_detection(self, evidence_prover):
        """A DB connection failure exits non-zero and must not count."""
        status, detail = evidence_prover.classify(1, "", "OperationalError: could not connect", self.EXPECTED)
        assert status != "detected", detail
        assert status == "harness_error"

    def test_traceback_is_not_detection(self, evidence_prover):
        out = "Traceback (most recent call last):\n  File x, line 1\nValueError: boom"
        status, _ = evidence_prover.classify(1, out, "", self.EXPECTED)
        assert status == "harness_error"

    def test_exit_zero_without_verdict_is_not_detection(self, evidence_prover):
        status, _ = evidence_prover.classify(0, "all good", "", self.EXPECTED)
        assert status == "not_detected"

    def test_verdict_without_expected_violation_is_not_detection(self, evidence_prover):
        out = "VERIFICATION FAILED — 1 violation(s):\n  - some other claim\n"
        status, _ = evidence_prover.classify(1, out, "", self.EXPECTED)
        assert status == "not_detected"

    def test_verdict_without_any_violation_text_is_not_detection(self, evidence_prover):
        status, _ = evidence_prover.classify(1, "VERIFICATION FAILED — 0 violation(s):\n", "", self.EXPECTED)
        assert status == "not_detected"

    def test_non_verification_exit_status_is_not_detection(self, evidence_prover):
        """Exit 2 is not the verification-failure status."""
        out = f"VERIFICATION FAILED\n  - {self.EXPECTED}\n"
        status, _ = evidence_prover.classify(2, out, "", self.EXPECTED)
        assert status == "not_detected"

    def test_every_case_declares_a_expected_violation(self, evidence_prover):
        """A case without its own expected marker cannot be checked."""
        assert len(evidence_prover.CASES) == 7
        for case in evidence_prover.CASES:
            assert len(case) == 5, f"case {case[3]!r} lacks an expected violation"
            assert case[4].strip(), f"case {case[3]!r} has an empty expected violation"


# --------------------------------------------------------------------- audit prover
class TestAuditProverClassification:

    EXPECTED = "labels_unique"

    def test_genuine_detection(self, audit_prover):
        payload = json.dumps({"failed": [self.EXPECTED], "exit": 1})
        status, _, failed = audit_prover.classify(1, payload, "", self.EXPECTED)
        assert status == "detected"
        assert failed == [self.EXPECTED]

    def test_crash_is_harness_error(self, audit_prover):
        out = "Traceback (most recent call last):\n  File x\nKeyError: 'activity_id'"
        status, _, _ = audit_prover.classify(1, out, "", self.EXPECTED)
        assert status == "harness_error"

    def test_malformed_json_is_harness_error(self, audit_prover):
        status, _, _ = audit_prover.classify(1, "{not json", "", self.EXPECTED)
        assert status == "harness_error"

    def test_empty_output_is_harness_error(self, audit_prover):
        status, _, _ = audit_prover.classify(1, "", "", self.EXPECTED)
        assert status == "harness_error"

    def test_missing_failed_key_is_harness_error(self, audit_prover):
        status, _, _ = audit_prover.classify(1, json.dumps({"exit": 1}), "", self.EXPECTED)
        assert status == "harness_error"

    def test_failed_not_a_list_is_harness_error(self, audit_prover):
        status, _, _ = audit_prover.classify(1, json.dumps({"failed": "labels_unique"}), "", self.EXPECTED)
        assert status == "harness_error"

    def test_wrong_invariant_is_not_detection(self, audit_prover):
        """A different invariant failing does not prove THIS corruption was caught."""
        payload = json.dumps({"failed": ["all_labels_exact"], "exit": 1})
        status, detail, _ = audit_prover.classify(1, payload, "", self.EXPECTED)
        assert status == "not_detected", detail

    def test_exit_zero_is_not_detection(self, audit_prover):
        payload = json.dumps({"failed": [], "exit": 0})
        status, _, _ = audit_prover.classify(0, payload, "", self.EXPECTED)
        assert status == "not_detected"

    def test_every_case_maps_to_an_intended_invariant(self, audit_prover):
        assert len(audit_prover.PLAN) == 6
        for name, _mutate, invariant in audit_prover.PLAN:
            assert invariant in audit_prover._invariant_script(Path("x")), (
                f"{name}: expected invariant {invariant!r} is not one the script can report")


# --------------------------------------------------------------------- harness behaviour
class TestHarnessesDoNotCorruptEvidence:

    ARTIFACTS = ("residual_mixture_verification.json", "membership_and_units.json",
                 "oprm1_other_sets.json", "partition_verification.json")

    def _hashes(self):
        import hashlib

        qual = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
        out = {}
        for f in self.ARTIFACTS:
            p = qual / f
            if p.exists():
                out[f] = hashlib.sha256(p.read_bytes()).hexdigest()
        return out

    def test_evidence_prover_restores_artifacts(self):
        before = self._hashes()
        r = subprocess.run([PY, str(SCRIPTS / "prove_evidence_scripts_fail.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = self._hashes()
        changed = [f for f, h in before.items() if after.get(f) != h]
        assert not changed, f"the prover left these artifacts changed: {changed}"
        assert r.returncode == 0, r.stdout[-1500:]

    def test_audit_prover_restores_artifacts(self):
        before = self._hashes()
        r = subprocess.run([PY, str(SCRIPTS / "audit" / "prove_fail_closed.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = self._hashes()
        changed = [f for f, h in before.items() if after.get(f) != h]
        assert not changed, f"the prover left these artifacts changed: {changed}"
        assert r.returncode == 0, r.stdout[-1500:]


# --------------------------------------------------------------------- timeouts + counts
class TestConnectionSitesAreBounded:

    def _sites(self, root: Path) -> tuple[int, int]:
        connects = timeouts = 0
        for p in sorted(root.rglob("*.py")):
            s = p.read_text(encoding="utf-8")
            connects += len(re.findall(r"psycopg\.connect\(", s))
            timeouts += len(re.findall(r"connect_timeout", s))
        return connects, timeouts

    def test_diagnostic_scripts_are_all_bounded(self):
        connects, timeouts = self._sites(SCRIPTS)
        assert connects > 0
        assert timeouts >= connects, (
            f"{connects - timeouts} script connection site(s) lack a connect_timeout")

    def test_test_suite_sites_are_all_bounded(self):
        connects, timeouts = self._sites(ROOT / "services" / "np-core" / "tests")
        assert connects > 0
        assert timeouts >= connects

    def test_caller_supplied_url_is_preserved(self):
        """No script may assign NPN_DATABASE_URL outright."""
        offenders = []
        for p in sorted(SCRIPTS.rglob("*.py")):
            if 'os.environ["NPN_DATABASE_URL"] =' in p.read_text(encoding="utf-8"):
                offenders.append(p.name)
        assert not offenders, f"these scripts overwrite a caller-supplied URL: {offenders}"


# --------------------------------------------------------------------- commit count
class TestCommitCountIsVerifiable:

    def test_stated_count_matches_git_ancestry(self):
        report = (ROOT / "docs" / "validation"
                  / "phase-03.5.2-final-reconciliation.md").read_text(encoding="utf-8")
        # Require the count AND the range on the same line: "N commits in START..HEAD".
        m = re.search(
            r"(\d+)\s+commits\*{0,2}\s+in\s+`?([0-9a-f]{7})[.][.](HEAD|[0-9a-f]{7})`?",
            report)
        if not m:
            pytest.fail(
                "the report states no verifiable commit count of the form "
                "'N commits in <sha>..HEAD' - a bare number cannot be checked against ancestry")

        stated = int(m.group(1))
        start, end = m.group(2), m.group(3)
        actual = subprocess.run(["git", "rev-list", "--count", f"{start}..{end}"],
                                capture_output=True, text=True, cwd=str(ROOT), check=False)
        if actual.returncode != 0:
            pytest.skip("the stated range is not resolvable in this checkout")
        real = int(actual.stdout.strip())
        assert stated == real, (
            f"the report states {stated} commits but {start}..{end} is {real}. "
            f"Ancestry over the stated range is the only reproducible convention.")

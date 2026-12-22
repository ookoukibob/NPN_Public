"""Regression tests for the 3.5.3c consistency fixes.

Each test targets a specific defect found in review, not a general property.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
REC = ROOT / "docs" / "validation" / "phase-03.5.2-final-reconciliation.md"
RUN_RECORD = ROOT / "data" / "experiments" / "phase-03.5" / "qualification" / "final_test_run.json"
PY = sys.executable


def _load(name: str, path: Path):
    import importlib.util as ilu

    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------- §1 report consistency
class TestReportMatchesRunRecord:

    def test_run_record_names_the_tested_code_commit(self):
        assert RUN_RECORD.exists(), (
            "final_test_run.json is missing; the pass-count check must not become a skip")
        d = json.loads(RUN_RECORD.read_text(encoding="utf-8"))
        assert d.get("commit"), "the run record does not identify the tested code SHA"
        assert re.fullmatch(r"[0-9a-f]{7,40}", str(d["commit"])), (
            f"commit {d['commit']!r} is not a SHA")

    def test_report_final_count_equals_run_record(self):
        d = json.loads(RUN_RECORD.read_text(encoding="utf-8"))
        text = REC.read_text(encoding="utf-8")
        m = re.search(r"\|\s*passed\s*\|\s*\*\*([\d,]+)\*\*\s*\|", text)
        assert m, "the report has no 'passed' row in its final-run table"
        stated = int(m.group(1).replace(",", ""))
        assert stated == d["passed"], (
            f"the report says {stated:,} passed; the run record says {d['passed']:,}")

    def test_report_final_count_is_not_a_superseded_value(self):
        """A superseded count may appear as history, but not in the final-run table."""
        d = json.loads(RUN_RECORD.read_text(encoding="utf-8"))
        text = REC.read_text(encoding="utf-8")
        m = re.search(r"## 7\. Tests — final run(.*?)(?=\n## )", text, re.S)
        assert m, "the final-run section is missing"
        section = m.group(1)

        # Any pass count inside the final-run section must be the recorded one.
        for token in re.findall(r"([\d,]{4,6})\s+passed", section):
            value = int(token.replace(",", ""))
            assert value == d["passed"], (
                f"the final-run section states {value:,} passed; the record says {d['passed']:,}")

    def test_run_record_skips_match_the_report(self):
        d = json.loads(RUN_RECORD.read_text(encoding="utf-8"))
        text = REC.read_text(encoding="utf-8")
        m = re.search(r"\|\s*skipped\s*\|\s*\*\*([\d,]+)\*\*\s*\|", text)
        assert m, "the report has no 'skipped' row"
        assert int(m.group(1).replace(",", "")) == d["skipped"]


# --------------------------------------------------------------------- §2 sensitivity history
class TestSensitivityHistoryIsHonest:

    def test_no_current_section_presents_18_of_18_as_the_result(self):
        """The 18-cell figure was withdrawn; it may appear as history only."""
        text = REC.read_text(encoding="utf-8")
        for m in re.finditer(r"18\s*/\s*18", text):
            window = text[max(0, m.start() - 500):m.end() + 500].lower()
            assert ("withdrawn" in window or "superseded" in window
                    or "assumed" in window or "never measured" in window), (
                f"'18/18' appears without being marked as withdrawn: ...{window[400:520]}...")

    def test_the_measured_denominator_is_stated(self):
        text = REC.read_text(encoding="utf-8")
        assert re.search(r"\b(19|seven)\b", text), (
            "the report does not state the measured sensitivity denominator")


# --------------------------------------------------------------------- §3 discovery prover
class TestSensitivityProverDiscovers:

    def test_no_hardcoded_line_windows(self):
        """Inspect the CODE, not the prose: the docstring quotes the removed block to explain it."""
        src = (SCRIPTS / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        tree = ast.parse(src)

        assigned = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assigned.add(tgt.id)
                        if tgt.id == "PASSAGES":
                            pytest.fail(
                                "the prover still assigns PASSAGES line windows; it must discover "
                                "occurrences from the document")

        # No tuple of two 3-digit integers anywhere in executable code.
        for node in ast.walk(tree):
            if isinstance(node, ast.Tuple) and len(node.elts) == 2:
                vals = [e.value for e in node.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, int)]
                if len(vals) == 2 and all(100 <= v <= 9999 for v in vals):
                    pytest.fail(
                        f"line {node.lineno}: integer pair {tuple(vals)} looks like a hardcoded "
                        f"line window")

    def test_prover_reports_discovered_tested_rejected_and_survivors(self):
        src = (SCRIPTS / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        for token in ("discovered cells", "tested cells", "rejected mutations",
                      "surviving mutations", "control"):
            assert token in src, f"the prover does not report {token!r}"

    def test_prover_fails_when_no_cells_are_discovered(self):
        src = (SCRIPTS / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        assert re.search(r"if not cells|discovered > 0|len\(cells\) == 0", src), (
            "the prover does not fail on zero discovered cells")

    def test_missing_label_fails_rather_than_shrinking(self):
        src = (SCRIPTS / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        assert "missing" in src and re.search(r"if missing", src), (
            "a vanished claim label must fail the proof, not reduce the denominator")

    def test_discovery_deduplicates_overlapping_matches(self):
        src = (SCRIPTS / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        assert "seen.setdefault" in src or "dedup" in src.lower(), (
            "overlapping matches must be deduplicated by source span")


# --------------------------------------------------------------------- §4 OPRM1 diagnostic
class TestOprm1DiagnosticSharesOneDefinition:

    def test_expected_value_is_a_single_constant(self):
        src = (SCRIPTS / "verify_residual_mixtures.py").read_text(encoding="utf-8")
        assert "EXPECTED_OPRM1_EXCLUDED" in src, (
            "the expected tuple must be a named constant shared by the assert and its message")
        # The message must reference the constant, not repeat the literal.
        assert "EXPECTED_OPRM1_EXCLUDED[0]" in src and "EXPECTED_OPRM1_EXCLUDED[1]" in src, (
            "the diagnostic must derive its expected values from the same object")

    def test_production_expectation_is_still_155_24(self):
        src = (SCRIPTS / "verify_residual_mixtures.py").read_text(encoding="utf-8")
        assert "EXPECTED_OPRM1_EXCLUDED = (155, 24)" in src, (
            "the production expectation must remain 155/24")

    def test_mutating_the_constant_changes_the_message(self, tmp_path):
        """The whole point: mutate one object, the diagnostic follows."""
        src = (SCRIPTS / "verify_residual_mixtures.py").read_text(encoding="utf-8")
        mutated = src.replace("EXPECTED_OPRM1_EXCLUDED = (155, 24)",
                              "EXPECTED_OPRM1_EXCLUDED = (999, 24)", 1)
        # The probe runs the real script, which WRITES its artifact. Snapshot and restore it, or this
        # test leaves the working tree changed for every artifact-integrity test after it.
        art = (ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
               / "residual_mixture_verification.json")
        saved = art.read_bytes() if art.exists() else None

        probe = SCRIPTS / "_probe_oprm1_msg.py"
        probe.write_text(mutated, encoding="utf-8")
        try:
            r = subprocess.run([PY, str(probe)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", cwd=str(ROOT),
                               timeout=1200, check=False)
            assert r.returncode == 1
            assert "expected 999/24" in r.stdout, (
                "the diagnostic still reports the original expectation after mutation")
        finally:
            probe.unlink(missing_ok=True)
            if saved is not None:
                art.write_bytes(saved)
            elif art.exists():
                art.unlink()


# --------------------------------------------------------------------- §6 artifact preservation
class TestProofHarnessesPreserveTheFilesystem:

    CASES = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_cases"
    RESULTS = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_results.json"

    def _state(self):
        st = {}
        for p in (self.CASES, self.RESULTS):
            if p.is_file():
                st[str(p)] = ("file", hashlib.sha256(p.read_bytes()).hexdigest())
            elif p.is_dir():
                st[str(p)] = ("dir", tuple(sorted(
                    (str(q.relative_to(p)),
                     hashlib.sha256(q.read_bytes()).hexdigest() if q.is_file() else "dir")
                    for q in p.rglob("*"))))
            else:
                st[str(p)] = ("absent",)
        return st

    def test_audit_prover_restores_existing_artifacts(self):
        before = self._state()
        r = subprocess.run([PY, str(SCRIPTS / "audit" / "prove_fail_closed.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = self._state()
        assert after == before, f"the audit prover changed the filesystem state"
        assert r.returncode == 0, r.stdout[-1500:]

    def test_audit_prover_removes_artifacts_it_created(self):
        """The absent-before case: outputs created solely by the probe must be removed."""
        backup = ROOT / "data" / "experiments" / "phase-03.4" / "_preserve_backup"
        backup.mkdir(parents=True, exist_ok=True)
        had_cases = self.CASES.exists()
        had_results = self.RESULTS.exists()
        if had_cases:
            shutil.move(str(self.CASES), str(backup / "cases"))
        if had_results:
            shutil.move(str(self.RESULTS), str(backup / "results.json"))
        try:
            r = subprocess.run([PY, str(SCRIPTS / "audit" / "prove_fail_closed.py")],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", cwd=str(ROOT), timeout=3600, check=False)
            assert r.returncode == 0, r.stdout[-1500:]
            assert not self.CASES.exists(), (
                "the prover left a directory it created in an absent-before run")
            assert not self.RESULTS.exists(), (
                "the prover left a results file it created in an absent-before run")
        finally:
            if (backup / "cases").exists():
                shutil.move(str(backup / "cases"), str(self.CASES))
            if (backup / "results.json").exists():
                shutil.move(str(backup / "results.json"), str(self.RESULTS))
            shutil.rmtree(backup, ignore_errors=True)

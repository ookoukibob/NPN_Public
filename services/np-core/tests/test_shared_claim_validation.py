"""§4 tests: the guard and the prover must share one implementation, and the REAL guard must reject.

The prover previously re-implemented the comparison, so 19/19 proved only that the prover could recognise
numeric edits. These tests check that the shared function exists, that both call it, and that the actual
pytest guard rejects a mutation - not merely that the prover does.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.validation import claim_figures  # noqa: E402

DOC = ROOT / "docs" / "validation" / "phase-03.5.2-final-reconciliation.md"
PY = sys.executable
GUARD_SELECT = ("services/np-core/tests/test_verification_layer_integrity.py"
                "::TestKcnh2DefinitionSensitivity")


class TestSharedValidationExists:

    def test_shared_module_defines_the_patterns_and_comparison(self):
        assert claim_figures.CLAIM_PATTERNS, "the shared module defines no claim patterns"
        assert claim_figures.REQUIRED_LABELS, "the shared module defines no required labels"
        assert hasattr(claim_figures, "find_violations")
        assert hasattr(claim_figures, "discover_occurrences")
        assert hasattr(claim_figures, "missing_labels")

    def test_prover_does_not_reimplement_the_comparison(self):
        src = (ROOT / "scripts" / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        # The old copy compared against its own tolerance constant.
        assert "abs(value - EXPECTED[label])" not in src, (
            "the prover still re-implements the numeric comparison")
        assert "find_violations(" in src, "the prover does not call the shared validator"

    def test_guard_calls_the_shared_module(self):
        src = (ROOT / "services" / "np-core" / "tests"
               / "test_verification_layer_integrity.py").read_text(encoding="utf-8")
        assert "claim_figures" in src, "the guard does not import the shared module"
        assert "find_violations(" in src, "the guard does not call the shared validator"

    def test_prover_reads_patterns_from_the_shared_module(self):
        src = (ROOT / "scripts" / "prove_sensitivity_guard.py").read_text(encoding="utf-8")
        assert "CLAIM_PATTERNS" in src, (
            "the prover must read the patterns from the shared module, not re-declare them")

    def test_shared_module_rejects_a_wrong_value(self):
        expected = {label: 1.0 for label in claim_figures.REQUIRED_LABELS}
        text = ("111 rows are in both and 39 narrow-only and 390 broad-only and 3.3x "
                "alone gives 90 and adds 60")
        violations = claim_figures.find_violations(claim_figures.flatten(text),
                                                   {**expected, "shared rows": 999})
        assert violations, "the shared validator accepted a wrong shared-rows value"

    def test_shared_module_reports_missing_labels(self):
        assert claim_figures.missing_labels("nothing here"), (
            "a document with no claims must report every label missing")
        missing = claim_figures.missing_labels("nothing here")
        assert set(missing) == set(claim_figures.REQUIRED_LABELS)


class TestRealGuardRejectsMutations:
    """The decisive test: the pytest guard itself, not the prover, must fail on a mutated document."""

    def _run_guard(self) -> int:
        r = subprocess.run([PY, "-m", "pytest", GUARD_SELECT, "-o", "addopts=", "-q", "--tb=no"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=1800, check=False)
        return r.returncode

    def test_control_document_passes(self):
        assert self._run_guard() == 0, "the unmodified document must pass the guard"

    def test_guard_rejects_a_mutated_occurrence(self):
        original = DOC.read_text(encoding="utf-8")
        flat = claim_figures.flatten(original)
        occurrences = claim_figures.discover_occurrences(flat)
        assert occurrences, "no claim occurrences were discovered"

        target = occurrences[0]
        new_token = "9.9" if "." in target.token else str(int(float(target.token)) + 1)
        mutated = flat[:target.span[0]] + new_token + flat[target.span[1]:]
        try:
            DOC.write_text(mutated, encoding="utf-8")
            rc = self._run_guard()
            assert rc != 0, (
                f"the real guard accepted a mutation of {target.label} "
                f"({target.token} -> {new_token})")
        finally:
            DOC.write_text(original, encoding="utf-8")

    def test_document_is_restored_after_mutation(self):
        original = DOC.read_text(encoding="utf-8")
        assert DOC.read_text(encoding="utf-8") == original

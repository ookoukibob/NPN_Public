"""§4: a real four-case mutation matrix against the ACTUAL pytest guard.

WHAT WAS WRONG

The report claimed "the real pytest guard rejected 4/4". The persisted test contained ONE mutation case. The
4/4 came from an ad-hoc script I ran once. A number produced by a throwaway script is not evidence that the
committed tests do that.

WHAT THIS DOES

Four named cases, each mutating one distinct claim, each verified by running the real pytest guard in a
subprocess. A control runs first. Every mutation is applied under `try/finally` and the document is restored,
with a SHA-256 check afterwards.

Layers, stated separately:
  * shared-function tests  -> the shared validator recognises a numeric inconsistency
  * real-guard mutation    -> the pytest guard the project runs FAILS on the mutated document

Only the second row is evidence for "the guard rejects it".
"""
from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.validation import claim_figures as cf  # noqa: E402

DOC = ROOT / "docs" / "validation" / "phase-03.5.2-final-reconciliation.md"
PY = sys.executable
GUARD_SELECT = ("services/np-core/tests/test_verification_layer_integrity.py"
                "::TestKcnh2DefinitionSensitivity")


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The pytest exit status for "tests failed". Other non-zero values (2 = interrupted, 3 = internal error,
# 4 = usage error, 5 = no tests collected) mean the run did not reach an assertion, so they prove nothing.
PYTEST_FAILED = 1

# The test that is expected to reject a mutated figure. A failure anywhere else is not evidence for this case.
TARGET_TEST = "test_the_two_sets_are_not_nested_and_every_stated_count_holds"


def _run_real_guard() -> tuple[int, str, str]:
    """Run the real guard. Returns (exit status, summary tail, full stdout)."""
    r = subprocess.run([PY, "-m", "pytest", GUARD_SELECT, "-o", "addopts=", "-q", "--tb=no"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=str(ROOT), timeout=1800, check=False)
    tail = [ln for ln in r.stdout.splitlines() if "passed" in ln or "failed" in ln]
    return r.returncode, (tail[-1].strip() if tail else r.stdout[-120:].strip()), r.stdout


# Four cases: one distinct claim each, with the token and its replacement stated explicitly.
MUTATION_CASES = [
    ("shared_rows", "shared rows", "111", "112"),
    ("narrow_only", "narrow-only", "39", "40"),
    ("broad_only", "broad-only", "390", "391"),
    ("ratio", "ratio", "3.3", "9.9"),
]


class TestRealGuardMutationMatrix:
    """Four independent mutations, each rejected by the actual pytest guard."""

    def test_control_document_passes(self):
        rc, detail, _out = _run_real_guard()
        assert rc == 0, f"the unmodified document must pass: {detail}"

    @pytest.mark.parametrize("case_name,label,old_token,new_token", MUTATION_CASES)
    def test_guard_rejects_each_mutation(self, case_name, label, old_token, new_token):
        original_text = DOC.read_text(encoding="utf-8")
        original_sha = _sha(DOC)
        flat = cf.flatten(original_text)

        target = next((o for o in cf.discover_occurrences(flat)
                       if o.label == label and o.token == old_token), None)
        assert target is not None, (
            f"{case_name}: no occurrence of {label} = {old_token} was discovered")

        mutated = flat[:target.span[0]] + new_token + flat[target.span[1]:]
        try:
            DOC.write_text(mutated, encoding="utf-8")
            rc, detail, out = _run_real_guard()

            # A non-zero exit is necessary but not sufficient: it must be pytest's failure status, and the
            # failure must be reported against the test that actually checks these figures.
            assert rc == PYTEST_FAILED, (
                f"{case_name}: exit {rc} is not pytest's failure status {PYTEST_FAILED} "
                f"({detail}) - the run did not reach an assertion about {label}")
            assert TARGET_TEST in out, (
                f"{case_name}: the failing run does not name {TARGET_TEST}, so the failure is not "
                f"attributable to a mutated claim")
        finally:
            DOC.write_text(original_text, encoding="utf-8")

        assert _sha(DOC) == original_sha, (
            f"{case_name}: the document was not restored byte-for-byte")

    def test_all_four_cases_are_distinct_claims(self):
        labels = [c[1] for c in MUTATION_CASES]
        assert len(set(labels)) == 4, "the four cases must target four different claims"
        assert len(set(c[0] for c in MUTATION_CASES)) == 4, "case names must be distinct"

"""Prove the evidence scripts FAIL when their claims are false.

A verification tool that cannot fail is a report generator. This injects a wrong expectation into a
COPY of each script and requires the process to report THAT specific violation.

THE DEFECT THIS REPLACES

The first version classified detection as `r.returncode != 0`. A database connection failure, an
ImportError, a syntax error, or any unrelated exception all produce a non-zero exit, so all of them were
counted as successful detections. A prover that cannot tell "the injected defect was caught" from "the
script crashed" proves nothing about the script.

WHAT IS REQUIRED NOW, per case

  * exit status is exactly the verification-failure status (1);
  * stdout contains the explicit `VERIFICATION FAILED` verdict;
  * stdout contains the violation message THIS mutation should produce, including the deliberately
    wrong expected value;
  * no traceback, and no import/connection error text.

Anything else is `not_detected`. The classification lives in `classify()` so it can be tested directly
without running a subprocess.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'services' / 'np-core'))
from np_core.validation.fs_snapshot import FsSnapshot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

VERDICT = "VERIFICATION FAILED"

# (script, original line, mutated line, label, expected violation fragment)
CASES = [
    ("scripts/verify_residual_mixtures.py",
     'check((n, na) == (150, 11), f"KCNH2 binding rows are {n}/{na}, expected 150/11")',
     'check((n, na) == (999, 11), f"KCNH2 binding rows are {n}/{na}, expected 999/11")',
     "KCNH2 residual-mixture count",
     "KCNH2 binding rows are 150/11, expected 999/11"),
    ("scripts/verify_residual_mixtures.py",
     "EXPECTED_OPRM1_EXCLUDED = (155, 24)",
     "EXPECTED_OPRM1_EXCLUDED = (999, 24)",
     "OPRM1 excluded-tracer count",
     # One constant drives both the comparison and the message, so mutating it changes the
     # diagnostic too. The expected fragment is therefore the MUTATED expectation - a diagnostic
     # that still said 155/24 here would be reporting a false agreement.
     "OPRM1 excluded tracer rows are 155/24, expected 999/24"),
    ("scripts/verify_residual_mixtures.py",
     'check((n3, na3) == (24, 5), f"OPRM1 GTP rows are {n3}/{na3}, expected 24/5")',
     'check((n3, na3) == (999, 5), f"OPRM1 GTP rows are {n3}/{na3}, expected 999/5")',
     "OPRM1 admitted GTPgammaS count",
     "OPRM1 GTP rows are 24/5, expected 999/5"),
    ("scripts/verify_residual_mixtures.py",
     'check((n4, na4) == (60, 6), f"ACHE BChE rows are {n4}/{na4}, expected 60/6")',
     'check((n4, na4) == (999, 6), f"ACHE BChE rows are {n4}/{na4}, expected 999/6")',
     "ACHE BChE count",
     "ACHE BChE rows are 60/6, expected 999/6"),
    ("scripts/verify_residual_mixtures.py",
     'check(in_cohort, "witness 27081197 is not in the functional_block cohort")',
     'check(False, "witness 27081197 is not in the functional_block cohort")',
     "KCNH2 witness membership",
     "witness 27081197 is not in the functional_block cohort"),
    ("scripts/reconcile_oprm1_sets.py",
     'check((tr_ids | nt_ids) == of_ids, "tracer + no-tracer does not cover other_with_floor")',
     'check(False, "tracer + no-tracer does not cover other_with_floor")',
     "OPRM1 tracer partition",
     "tracer + no-tracer does not cover other_with_floor"),
    ("scripts/verify_unchanged_membership.py",
     'check(all_same, "not every cohort membership is unchanged")',
     'check(False, "not every cohort membership is unchanged")',
     "unchanged cohort membership",
     "not every cohort membership is unchanged"),
]

_CONTROL_SCRIPTS = sorted({c[0] for c in CASES})

_QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
_ARTIFACTS = ("residual_mixture_verification.json", "membership_and_units.json",
              "oprm1_other_sets.json", "partition_verification.json")


_FAILURE_SIGNS = ("Traceback (most recent call last)", "ModuleNotFoundError", "ImportError",
                  "SyntaxError", "OperationalError", "connection", "Connection refused",
                  "could not connect")


def classify(returncode: int, stdout: str, stderr: str, expected_violation: str) -> tuple[str, str]:
    """Decide whether a mutation run detected ITS defect.

    Returns (status, detail) where status is:
      'detected'     the specific injected violation was reported;
      'not_detected' the run did not report it (passed, or reported something else);
      'harness_error' the run failed for a reason unrelated to the claim.

    A non-zero exit alone is never sufficient - that is the defect this function exists to prevent.
    """
    combined = f"{stdout}\n{stderr}"

    crashed = any(sign in combined for sign in _FAILURE_SIGNS if sign != "connection")
    if crashed:
        return "harness_error", "process failed with an exception, not a verification verdict"

    if returncode == 0:
        return "not_detected", f"exited 0; no failure reported"

    if returncode != 1:
        return "not_detected", f"exit {returncode} is not the verification-failure status 1"

    if VERDICT not in stdout:
        return "not_detected", f"exit 1 but no '{VERDICT}' verdict in stdout"

    if expected_violation not in stdout:
        return "not_detected", f"verdict present but not the expected violation: {expected_violation!r}"

    return "detected", expected_violation


def _run(script: Path, timeout: int = 1200) -> subprocess.CompletedProcess:
    return subprocess.run([PY, str(script)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout,
                          cwd=str(ROOT), check=False)


def main() -> int:
    """Run controls, then mutations, restoring the full filesystem state in one `finally`.

    The snapshot records, per artifact: whether it existed, its exact bytes if so, and the directory
    entry. A file a probe creates is therefore REMOVED on restore, which the old `_save`/`_restore`
    pair could not do.
    """
    artifacts = [_QUAL / f for f in _ARTIFACTS]
    snapshot = FsSnapshot(_QUAL, *artifacts)

    try:
        print("Controls first: every unmodified script must exit 0 and PASS.\n")
        control_ok = True
        for rel in _CONTROL_SCRIPTS:
            r = _run(ROOT / rel)
            ok = (r.returncode == 0 and "VERIFICATION PASSED" in r.stdout
                  and VERDICT not in r.stdout)
            print(f"  [{'ok ' if ok else 'BAD'}] control {rel.split('/')[-1]:38} "
                  f"exit={r.returncode}")
            if not ok:
                control_ok = False

        if not control_ok:
            print("\nA control failed. Aborting: a mutation result would be meaningless.")
            return 2

        print("\nMutations: each must report its own violation.\n")
        detected = 0
        for rel, old, new, label, expected in CASES:
            src = ROOT / rel
            text = src.read_text(encoding="utf-8")
            if old not in text:
                print(f"  [BAD] {label:34} anchor not found")
                continue
            probe = ROOT / "scripts" / f"_probe_{abs(hash(label)) % 100000}.py"
            probe.write_text(text.replace(old, new, 1), encoding="utf-8")
            try:
                r = _run(probe)
                status, detail = classify(r.returncode, r.stdout, r.stderr, expected)
                mark = {"detected": "ok ", "not_detected": "BAD",
                        "harness_error": "ERR"}[status]
                print(f"  [{mark}] {label:34} {status:14} {detail[:64]}")
                detected += status == "detected"
            except subprocess.TimeoutExpired:
                print(f"  [ERR] {label:34} harness_error   timed out")
            finally:
                probe.unlink(missing_ok=True)
                # Restore between cases so one mutation cannot influence the next.
                snapshot.restore()

        print()
        print(f"{detected}/{len(CASES)} injected defects detected with their own violation")
        return 0 if detected == len(CASES) else 1
    finally:
        fixed, problems = snapshot.restore_and_verify()
        if fixed:
            print(f"\n  restored filesystem state: {len(fixed)} correction(s)")
        if problems:
            print("\n  RESTORE FAILED - filesystem did not return to its recorded state:")
            for problem in problems:
                print(f"    - {problem}")
            raise SystemExit(3)



if __name__ == "__main__":
    sys.exit(main())

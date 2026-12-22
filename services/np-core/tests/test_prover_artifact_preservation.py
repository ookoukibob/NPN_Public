"""§2 tests: artifact preservation must cover created files, not only pre-existing ones.

The previous `_hashes()` helper recorded only files that existed before the run, so it could not detect a file
the prover CREATED. These tests compare path existence and directory contents as well as bytes.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
PY = sys.executable

EVIDENCE_ARTIFACTS = ("residual_mixture_verification.json", "membership_and_units.json",
                      "oprm1_other_sets.json", "partition_verification.json")


def _state(paths) -> dict:
    """Existence + exact bytes + directory contents. Catches files that did not exist before."""
    st = {}
    for p in (Path(x) for x in paths):
        if p.is_file():
            st[str(p)] = ("file", hashlib.sha256(p.read_bytes()).hexdigest())
        elif p.is_dir():
            st[str(p)] = ("dir", tuple(sorted(
                (str(q.relative_to(p)),
                 hashlib.sha256(q.read_bytes()).hexdigest() if q.is_file() else "<dir>")
                for q in p.rglob("*"))))
        else:
            st[str(p)] = ("absent",)
    return st


class TestEvidenceProverPreservesTheFilesystem:
    """The harness must restore bytes AND remove artifacts a probe created."""

    def test_present_before_bytes_are_identical(self):
        paths = [QUAL / f for f in EVIDENCE_ARTIFACTS] + [QUAL]
        before = _state(paths)
        r = subprocess.run([PY, str(SCRIPTS / "prove_evidence_scripts_fail.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = _state(paths)
        assert r.returncode == 0, r.stdout[-1500:]
        assert after == before, (
            "the evidence prover changed the filesystem: "
            f"{[k for k in before if before[k] != after.get(k)]}")

    def test_absent_before_stays_absent(self, tmp_path):
        """Move an artifact away, run the prover, and require it NOT to reappear.

        The backup lives in pytest's tmp_path - unique to this test - so an unrelated directory can never be
        overwritten or recursively deleted.
        """
        target = QUAL / "residual_mixture_verification.json"
        saved_path = tmp_path / "backup.json"

        existed = target.exists()
        if existed:
            saved_path.write_bytes(target.read_bytes())
            target.unlink()

        try:
            assert not target.exists(), "precondition: the artifact must be absent"
            r = subprocess.run([PY, str(SCRIPTS / "prove_evidence_scripts_fail.py")],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", cwd=str(ROOT), timeout=3600, check=False)
            assert r.returncode == 0, r.stdout[-1500:]
            assert not target.exists(), (
                "the evidence prover left an artifact it created in an absent-before run")
        finally:
            if existed:
                target.write_bytes(saved_path.read_bytes())
            elif target.exists():
                target.unlink()

    def test_no_probe_scripts_are_left_behind(self):
        before = {p.name for p in SCRIPTS.glob("_probe_*.py")}
        subprocess.run([PY, str(SCRIPTS / "prove_evidence_scripts_fail.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = {p.name for p in SCRIPTS.glob("_probe_*.py")}
        assert after == before, f"probe scripts left behind: {after - before}"

    def test_the_snapshot_is_actually_used(self):
        """The shared FsSnapshot must be constructed in main, not merely imported."""
        src = (SCRIPTS / "prove_evidence_scripts_fail.py").read_text(encoding="utf-8")
        assert "FsSnapshot(" in src, "the shared FsSnapshot is imported but never constructed"
        assert "from np_core.validation.fs_snapshot import" in src, (
            "the prover must use the shared snapshot, which restores empty directories")
        assert "_save()" not in src and "_restore(saved" not in src, (
            "the old _save/_restore helpers still exist alongside the snapshot")


class TestAuditProverPreservesTheFilesystem:

    CASES = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_cases"
    RESULTS = ROOT / "data" / "experiments" / "phase-03.4" / "fail_closed_results.json"

    def test_present_before_is_restored(self):
        before = _state([self.CASES, self.RESULTS])
        r = subprocess.run([PY, str(SCRIPTS / "audit" / "prove_fail_closed.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=str(ROOT), timeout=3600, check=False)
        after = _state([self.CASES, self.RESULTS])
        assert r.returncode == 0, r.stdout[-1500:]
        assert after == before, "the audit prover changed its case tree or results file"

    def test_absent_before_stays_absent(self, tmp_path):
        """Both paths removed first, then the prover run; neither may reappear.

        The directory is COPIED into tmp_path (preserving content and structure) rather than moved into a
        fixed sibling directory, and restored with `copytree` in `finally`.
        """
        saved_cases = tmp_path / "cases"
        saved_results = tmp_path / "results.json"

        had_cases = self.CASES.exists()
        had_results = self.RESULTS.exists()

        if had_cases:
            shutil.copytree(self.CASES, saved_cases)
            shutil.rmtree(self.CASES)
        if had_results:
            saved_results.write_bytes(self.RESULTS.read_bytes())
            self.RESULTS.unlink()

        try:
            assert not self.CASES.exists() and not self.RESULTS.exists(), (
                "precondition: both paths must be absent")
            r = subprocess.run([PY, str(SCRIPTS / "audit" / "prove_fail_closed.py")],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", cwd=str(ROOT), timeout=3600, check=False)
            assert r.returncode == 0, r.stdout[-1500:]
            assert not self.CASES.exists(), "the audit prover left a directory it created"
            assert not self.RESULTS.exists(), "the audit prover left a results file it created"
        finally:
            if self.CASES.exists():
                shutil.rmtree(self.CASES)
            if had_cases:
                shutil.copytree(saved_cases, self.CASES)
            if had_results:
                self.RESULTS.parent.mkdir(parents=True, exist_ok=True)
                self.RESULTS.write_bytes(saved_results.read_bytes())
            elif self.RESULTS.exists():
                self.RESULTS.unlink()

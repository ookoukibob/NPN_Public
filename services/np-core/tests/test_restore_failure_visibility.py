"""A restore that fails must be reported as a failure, not as a clean result.

Before this, `restore()` used `shutil.rmtree(..., ignore_errors=True)` and no caller ever ran `verify()`: a
locked or unremovable path was discarded silently and the prover printed a normal "restored" line.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.validation.fs_snapshot import FsSnapshot  # noqa: E402


class TestRestoreFailuresAreVisible:

    def test_verify_catches_state_that_drifted(self, tmp_path):
        """restore_and_verify must not report success when the filesystem disagrees."""
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"original")
        snap = FsSnapshot(root)

        # Tamper AFTER the snapshot and never let restore fix it: simulate a restore that cannot complete by
        # calling verify() directly on the drifted state.
        (root / "keep.json").write_bytes(b"tampered")
        problems = snap.verify()
        assert problems, "verify() must report a byte difference"
        assert any("keep.json" in p for p in problems)

    def test_restore_and_verify_returns_empty_when_clean(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"original")
        snap = FsSnapshot(root)
        (root / "keep.json").write_bytes(b"tampered")

        _fixed, problems = snap.restore_and_verify()
        assert problems == [], f"a successful restore must verify clean: {problems}"

    def test_a_failed_removal_is_surfaced_as_a_problem(self, tmp_path, monkeypatch):
        """If a removal raises, the failure must appear in the returned problems."""
        import shutil as _shutil

        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"original")
        snap = FsSnapshot(root)

        created = root / "probe_dir"
        created.mkdir()
        (created / "junk.txt").write_text("x", encoding="utf-8")

        real_rmtree = _shutil.rmtree

        def failing_rmtree(path, *a, **kw):
            if str(path).endswith("probe_dir"):
                raise OSError("simulated: directory is in use")
            return real_rmtree(path, *a, **kw)

        monkeypatch.setattr(_shutil, "rmtree", failing_rmtree)
        fixed, problems = snap.restore_and_verify()

        assert any("FAILED" in f for f in fixed), (
            f"the failed removal was not reported: {fixed}")
        assert any("FAILED" in p for p in problems), (
            f"the failure did not surface as a problem: {problems}")

    def test_absent_before_semantics_unchanged(self, tmp_path):
        """A root that did not exist before still must not exist after."""
        missing = tmp_path / "never"
        snap = FsSnapshot(missing)
        missing.mkdir()
        _fixed, problems = snap.restore_and_verify()
        assert not missing.exists()
        assert problems == []

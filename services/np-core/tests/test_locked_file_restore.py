"""A locked file must be reported, not crash the restore.

Found while testing §3: the directory-removal path was wrapped in try/except but the file-removal path was
not, so on Windows a file held open elsewhere raised PermissionError straight out of restore(). The caller
never learned which path was stuck and the remaining repair work was abandoned.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.validation.fs_snapshot import FsSnapshot  # noqa: E402


@pytest.mark.skipif(os.name != "nt", reason="file locking semantics are Windows-specific")
class TestLockedFileIsReported:

    def test_locked_file_does_not_raise_and_is_reported(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"original")

        snap = FsSnapshot(root)

        probe_dir = root / "probe"
        probe_dir.mkdir()
        locked = probe_dir / "locked.txt"
        locked.write_text("held open", encoding="utf-8")

        handle = os.open(str(locked), os.O_RDONLY)
        try:
            fixed, problems = snap.restore_and_verify()
        except PermissionError:  # pragma: no cover - the defect this test exists for
            pytest.fail("a locked file made restore() raise instead of reporting the failure")
        finally:
            os.close(handle)

        assert any(f.startswith("FAILED") for f in fixed), (
            f"the locked file was not reported as a failed removal: {fixed}")
        assert problems, "the failed removal did not surface as a problem"

    def test_known_content_survives_a_partial_restore(self, tmp_path):
        """The recorded file must still be intact even when an unrelated path cannot be removed."""
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"original")
        snap = FsSnapshot(root)

        probe_dir = root / "probe"
        probe_dir.mkdir()
        locked = probe_dir / "locked.txt"
        locked.write_text("held open", encoding="utf-8")

        handle = os.open(str(locked), os.O_RDONLY)
        try:
            (root / "keep.json").write_bytes(b"tampered")
            snap.restore_and_verify()
        finally:
            os.close(handle)
            import shutil
            shutil.rmtree(probe_dir, ignore_errors=True)

        assert (root / "keep.json").read_bytes() == b"original", (
            "a failure on one path must not prevent restoring another")

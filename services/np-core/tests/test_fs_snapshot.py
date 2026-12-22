"""Unit tests for FsSnapshot, in isolated tmp_path directories.

These target the specific defect: a directory that existed before the run and was deleted DURING it was never
recreated, because `rglob("*")` no longer returned it after deletion. An empty subdirectory vanished
permanently while the harness reported "restored".
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.validation.fs_snapshot import FsSnapshot  # noqa: E402


class TestFileRestoration:

    def test_modified_file_restores_original_bytes(self, tmp_path):
        f = tmp_path / "artifact.json"
        f.write_bytes(b'{"v": 1}')
        snap = FsSnapshot(f)
        f.write_bytes(b'{"v": 2}')
        snap.restore()
        assert f.read_bytes() == b'{"v": 1}'

    def test_deleted_file_is_recreated(self, tmp_path):
        f = tmp_path / "artifact.json"
        f.write_bytes(b"original")
        snap = FsSnapshot(f)
        f.unlink()
        snap.restore()
        assert f.exists() and f.read_bytes() == b"original"

    def test_created_file_beside_a_snapshot_is_removed_when_the_directory_is_snapshotted(self,
                                                                                        tmp_path):
        """Directory snapshots clean up probe output. This is how both provers use it."""
        f = tmp_path / "artifact.json"
        f.write_bytes(b"original")
        snap = FsSnapshot(tmp_path)
        (tmp_path / "new_file.txt").write_text("probe output", encoding="utf-8")
        snap.restore()
        assert not (tmp_path / "new_file.txt").exists()
        assert f.read_bytes() == b"original"

    def test_a_file_snapshot_does_not_touch_its_siblings(self, tmp_path):
        """A single-file snapshot manages that file only.

        Recording the parent directory was removed deliberately: comparing a flat name list against full
        relative paths made nested paths look unexpected and recursively deleted real data directories.
        Siblings are therefore out of scope for a single-file snapshot, and that is stated rather than
        silently attempted.
        """
        f = tmp_path / "artifact.json"
        f.write_bytes(b"original")
        sibling = tmp_path / "not_mine.txt"
        sibling.write_text("must survive", encoding="utf-8")

        snap = FsSnapshot(f)
        f.write_bytes(b"tampered")
        snap.restore()

        assert f.read_bytes() == b"original"
        assert sibling.exists(), "a file snapshot must not delete a sibling it never recorded"
        assert sibling.read_text(encoding="utf-8") == "must survive"


class TestDirectoryRestoration:

    def test_deleted_empty_subdirectory_is_recreated(self, tmp_path):
        """The defect: an empty directory deleted mid-run must come back."""
        root = tmp_path / "qualification"
        empty = root / "per_candidate"
        empty.mkdir(parents=True)
        (root / "keep.json").write_bytes(b"data")

        snap = FsSnapshot(root)
        assert empty.exists()

        empty.rmdir()
        assert not empty.exists()

        snap.restore()
        assert empty.exists(), "the empty directory was not recreated"
        assert empty.is_dir()
        assert (root / "keep.json").read_bytes() == b"data"

    def test_deleted_nonempty_directory_is_fully_restored(self, tmp_path):
        root = tmp_path / "root"
        sub = root / "a" / "b"
        sub.mkdir(parents=True)
        (sub / "deep.json").write_bytes(b"deep")

        snap = FsSnapshot(root)
        import shutil
        shutil.rmtree(root / "a")
        assert not (root / "a").exists()

        snap.restore()
        assert (root / "a" / "b" / "deep.json").read_bytes() == b"deep"

    def test_created_subdirectory_is_removed(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        (root / "keep.json").write_bytes(b"x")
        snap = FsSnapshot(root)

        created = root / "created" / "nested"
        created.mkdir(parents=True)
        (created / "junk.txt").write_text("junk", encoding="utf-8")

        snap.restore()
        assert not (root / "created").exists()

    def test_nested_hierarchy_is_identical(self, tmp_path):
        root = tmp_path / "root"
        (root / "x" / "y" / "z").mkdir(parents=True)
        (root / "x" / "one.json").write_bytes(b"1")
        (root / "x" / "y" / "two.json").write_bytes(b"2")
        (root / "empty_inside").mkdir()

        before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
        snap = FsSnapshot(root)
        import shutil
        shutil.rmtree(root / "x")
        (root / "empty_inside").rmdir()

        snap.restore()
        after = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
        assert after == before, f"hierarchy differs:\n  before={before}\n  after={after}"
        assert (root / "x" / "y" / "two.json").read_bytes() == b"2"


class TestAbsentBefore:

    def test_root_that_did_not_exist_stays_absent(self, tmp_path):
        missing = tmp_path / "never_existed"
        snap = FsSnapshot(missing)
        missing.mkdir(parents=True)
        (missing / "created.json").write_bytes(b"probe")
        snap.restore()
        assert not missing.exists(), "an absent-before root was left behind"

    def test_absent_before_verify_reports_the_difference(self, tmp_path):
        missing = tmp_path / "never_existed"
        snap = FsSnapshot(missing)
        missing.mkdir()
        problems = snap.verify()
        assert problems, "verify() should report that an absent-before path exists"
        snap.restore()
        assert snap.verify() == []


class TestVerify:

    def test_clean_restore_verifies(self, tmp_path):
        root = tmp_path / "root"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "f.json").write_bytes(b"x")
        snap = FsSnapshot(root)

        (root / "sub" / "f.json").write_bytes(b"changed")
        (root / "extra").mkdir()

        snap.restore()
        assert snap.verify() == [], f"restore was incomplete: {snap.verify()}"

    def test_verify_detects_byte_difference(self, tmp_path):
        f = tmp_path / "f.json"
        f.write_bytes(b"original")
        snap = FsSnapshot(f)
        f.write_bytes(b"tampered")
        assert snap.verify(), "verify() missed a byte difference"

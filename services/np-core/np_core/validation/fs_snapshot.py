"""Filesystem snapshot/restore for proof harnesses.

WHAT THIS RESTORES

    * file existence and exact bytes;
    * directory existence and the FULL directory hierarchy, including EMPTY directories;
    * paths that did not exist before, which must not exist after.

WHAT IT DOES NOT RESTORE

    * file modes, ownership, timestamps, extended attributes;
    * symlinks (they are followed, not preserved as links);
    * anything outside the declared paths;
    * sibling files beside a single-file snapshot (only the declared paths are managed).

So the honest claim is "existence, bytes and directory structure", not "complete filesystem restoration".
A snapshot believed to restore more than it does is worse than one whose limits are written down.

WHY DIRECTORIES ARE RECORDED SEPARATELY

The earlier version stored a flat `rglob("*")` path list and restored by walking it, but it only recreated
FILES. A directory that existed before and was deleted during the run was no longer returned by `rglob`, so it
was never recreated: an empty subdirectory vanished permanently. Directories are now recorded as their own
category and recreated parents-first.
"""
from __future__ import annotations

import shutil
from pathlib import Path


class FsSnapshot:
    """Records existence, bytes and directory structure for a set of paths."""

    def __init__(self, *paths):
        self.paths = [Path(p) for p in paths]
        self.files: dict[Path, bytes] = {}
        self.dirs: dict[Path, list[str]] = {}      # root -> every descendant path (files and dirs)
        self.dir_set: dict[Path, set[Path]] = {}   # root -> directories only
        self.absent: list[Path] = []               # roots that did not exist
        self._take()

    def _take(self) -> None:
        for p in self.paths:
            if p.is_file():
                self.files[p] = p.read_bytes()
            elif p.is_dir():
                descendants = sorted(p.rglob("*"))
                self.dirs[p] = [str(q.relative_to(p)) for q in descendants]
                self.dir_set[p] = {q for q in descendants if q.is_dir()}
                for q in descendants:
                    if q.is_file():
                        self.files[q] = q.read_bytes()
            else:
                self.absent.append(p)

    def restore(self) -> list[str]:
        """Put everything back. Returns corrections; failed removals are appended as failures.

        A path that cannot be removed is recorded as "FAILED ..." rather than ignored: silently swallowing a
        removal error makes a failed restore look successful.
        """
        fixed: list[str] = []

        # 1. Recorded directories, parents before children. Empty ones are included.
        for root, dirs in self.dir_set.items():
            if not root.exists():
                root.mkdir(parents=True, exist_ok=True)
                fixed.append(f"recreated {root}")
            for d in sorted(dirs, key=lambda x: (len(x.parts), str(x))):
                if not d.exists():
                    d.mkdir(parents=True, exist_ok=True)
                    fixed.append(f"recreated dir {d}")

        # 2. Original file bytes; recreate files that were deleted.
        for p, data in self.files.items():
            if not p.exists() or p.read_bytes() != data:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                fixed.append(f"restored {p}")

        # 3. Remove entries created during the run (deepest first, so parents empty out).
        for root, recorded in self.dirs.items():
            if not root.exists():
                continue
            known = set(recorded)
            for q in sorted(root.rglob("*"), key=lambda x: -len(x.parts)):
                if str(q.relative_to(root)) in known:
                    continue
                if q.is_file():
                    try:
                        q.unlink()
                        fixed.append(f"removed {q}")
                    except OSError as exc:
                        fixed.append(f"FAILED to remove {q}: {exc}")
                elif q.is_dir():
                    try:
                        shutil.rmtree(q)
                        fixed.append(f"removed dir {q}")
                    except OSError as exc:
                        fixed.append(f"FAILED to remove {q}: {exc}")

        # 4. A root that did not exist before must not exist now.
        for p in self.absent:
            if p.exists():
                try:
                    if p.is_dir():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
                    fixed.append(f"removed absent-before {p}")
                except OSError as exc:
                    fixed.append(f"FAILED to remove absent-before {p}: {exc}")

        return fixed

    def restore_and_verify(self) -> tuple[list[str], list[str]]:
        """Restore, then confirm. Returns (corrections, remaining problems).

        Callers must fail when `problems` is non-empty; the point of verifying is to catch the case where
        restore reported success but the filesystem did not return to its recorded state.
        """
        fixed = self.restore()
        problems = self.verify()
        # A recorded removal failure is itself a problem, even if verify() happens to agree.
        problems += [f for f in fixed if f.startswith("FAILED")]
        return fixed, problems

    def verify(self) -> list[str]:
        """Compare current state with the snapshot. Returns a list of differences."""
        problems: list[str] = []

        for p, data in self.files.items():
            if not p.exists():
                problems.append(f"{p} is missing")
            elif p.read_bytes() != data:
                problems.append(f"{p} bytes differ")

        for root, recorded in self.dirs.items():
            if not root.exists():
                problems.append(f"directory {root} is missing")
                continue
            for rel in recorded:
                target = root / rel
                if target not in self.files and not target.exists():
                    problems.append(f"entry {target} is missing")
            for q in root.rglob("*"):
                if str(q.relative_to(root)) not in set(recorded):
                    problems.append(f"unexpected entry {q}")

        for p in self.absent:
            if p.exists():
                problems.append(f"{p} should be absent")

        return problems

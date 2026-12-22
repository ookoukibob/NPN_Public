"""Vendor the upstream reference tree and verify it against its pinned commit.

Two jobs, deliberately in one script because they share the ignore rules and must never
disagree about what "the upstream snapshot" means:

    python scripts/vendor_upstream.py manifest   # write data/upstream/vendored-snapshot.json
    python scripts/vendor_upstream.py verify     # check the tree matches that manifest

The manifest excludes directories that are *not* part of the upstream source: installed
dependencies, build output, and caches. Including them would make the snapshot 27 552
files / 408 MB of vendored binaries, pin a platform-specific `node_modules`, and bury the
~200 source files a reviewer actually needs to read.

`verify` is what makes the pin meaningful: it hashes every expected file, reports missing
and modified files, and reports unexpected additions inside the source scope.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"
MANIFEST = ROOT / "data" / "upstream" / "vendored-snapshot.json"

#: Kept in the snapshot. Everything else is generated or installed.
PINNED = {
    "repository": "https://github.com/ookoukibob/Neuropharmacology-Sandbox",
    "commit": "26d1925851b8b7b5e3399b120cabd4d439f7e590",
    "commit_date": "2026-10-25T13:17:45+08:00",
    "commit_subject": "Merge pull request #55: explicit BLQ observations",
}

#: Directory names excluded at any depth. These are installed, built, or cached.
EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    "dist",
    "build",
    "coverage",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".vite",
    "playwright-report",
    "test-results",
    ".turbo",
}

#: File patterns excluded.
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".log", ".tgz", ".zip")


def _included(path: Path) -> bool:
    rel = path.relative_to(UPSTREAM)
    if any(part in EXCLUDED_DIRS for part in rel.parts[:-1]):
        return False
    if path.name in EXCLUDED_DIRS:
        return False
    return not path.name.endswith(EXCLUDED_SUFFIXES)


def _iter_files() -> list[Path]:
    return sorted(p for p in UPSTREAM.rglob("*") if p.is_file() and _included(p))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest() -> int:
    if not UPSTREAM.is_dir():
        print(f"upstream/ not found at {UPSTREAM}", file=sys.stderr)
        return 1
    rows = []
    for path in _iter_files():
        rows.append(
            {
                "path": path.relative_to(UPSTREAM).as_posix(),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    payload = {
        **PINNED,
        "note": (
            "Source-only snapshot. Installed dependencies (node_modules), build output "
            "(dist), and caches are excluded: they are platform-specific and are not part "
            "of the upstream commit's source tree."
        ),
        "excluded_dirs": sorted(EXCLUDED_DIRS),
        "file_count": len(rows),
        "total_bytes": sum(r["bytes"] for r in rows),
        "files": rows,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"manifest: {len(rows)} files, {payload['total_bytes']:,} bytes -> {MANIFEST}")
    return 0


def verify() -> int:
    if not MANIFEST.exists():
        print(f"manifest missing: {MANIFEST}\nrun: python scripts/vendor_upstream.py manifest", file=sys.stderr)
        return 1
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {row["path"]: row for row in payload["files"]}

    missing: list[str] = []
    modified: list[str] = []
    for rel, row in expected.items():
        path = UPSTREAM / rel
        if not path.is_file():
            missing.append(rel)
            continue
        if path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
            modified.append(rel)

    present = {p.relative_to(UPSTREAM).as_posix() for p in _iter_files()}
    added = sorted(present - set(expected))

    print(f"pinned commit : {payload['commit']}")
    print(f"expected files: {len(expected)}")
    print(f"missing       : {len(missing)}")
    print(f"modified      : {len(modified)}")
    print(f"unexpected    : {len(added)}")
    for label, items in (("missing", missing), ("modified", modified), ("unexpected", added)):
        for item in items[:20]:
            print(f"  {label}: {item}")
        if len(items) > 20:
            print(f"  ... and {len(items) - 20} more {label}")

    ok = not (missing or modified or added)
    print("\nUPSTREAM INTACT" if ok else "\nUPSTREAM DIVERGED FROM PIN")
    return 0 if ok else 2


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if action == "manifest":
        raise SystemExit(write_manifest())
    elif action == "verify":
        raise SystemExit(verify())
    else:
        print(f"unknown action: {action}", file=sys.stderr)
        raise SystemExit(1)

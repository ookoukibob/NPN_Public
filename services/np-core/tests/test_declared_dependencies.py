"""Declared dependencies must cover what the code imports.

The CI run exposed this: `psycopg` was used across the PostgreSQL layer and installed by hand into the local
venv, but never declared in pyproject.toml. A new environment following the documented setup would fail on
import — the exact reproducibility defect this phase exists to catch, found by a real CI run rather than by
reading the file.

This test walks the imports of the shipped package and checks every third-party top-level module appears in
the declared dependencies.
"""
from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PYPROJECT = ROOT / "services" / "np-core" / "pyproject.toml"
PKG = ROOT / "services" / "np-core" / "np_core"

#: Import name -> distribution name, where they differ.
IMPORT_TO_DIST = {
    "sklearn": "scikit-learn",
    "rdkit": "rdkit",
    "yaml": "pyyaml",
    "psycopg": "psycopg",
    "joblib": "joblib",
}

#: Standard library modules need no declaration. Anything not here and not declared is a gap.
STDLIB = set(sys.stdlib_module_names)


def _declared() -> set[str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    names = set()
    for d in deps:
        import re
        m = re.match(r"([A-Za-z0-9_.\-]+)", d)
        if m:
            names.add(m.group(1).lower().replace("_", "-"))
    return names


def _top_level_imports(root: Path) -> set[str]:
    out = set()
    for p in root.rglob("*.py"):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    out.add(a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    out.add(node.module.split(".")[0])
    return out


class TestDeclaredDependenciesCoverImports:

    def test_every_third_party_import_is_declared(self):
        declared = _declared()
        imports = _top_level_imports(PKG)

        third_party = {
            m for m in imports
            if m not in STDLIB and m != "np_core" and not m.startswith("_")
        }
        missing = []
        for mod in sorted(third_party):
            dist = IMPORT_TO_DIST.get(mod, mod).lower().replace("_", "-")
            if dist in declared:
                continue
            # A submodule of a declared package (e.g. `np_core`) is fine.
            if any(mod.startswith(d.replace("-", "_")) for d in declared):
                continue
            missing.append(f"{mod} (expected distribution {dist!r})")

        assert not missing, (
            "these modules are imported but not declared in pyproject dependencies, so a clean "
            "environment following the setup instructions would fail:\n  " + "\n  ".join(missing))

    def test_psycopg_is_declared(self):
        """The specific gap CI found: the PostgreSQL driver."""
        assert "psycopg" in _declared(), (
            "psycopg is imported by the PostgreSQL layer and must be a declared dependency")

    def test_declared_dependencies_are_pinned_to_a_floor(self):
        """A dependency without a version floor cannot be reproduced."""
        import re

        data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
        unpinned = [d for d in data["project"]["dependencies"]
                    if not re.search(r"[><=~]", d)]
        assert not unpinned, f"dependencies without a version constraint: {unpinned}"

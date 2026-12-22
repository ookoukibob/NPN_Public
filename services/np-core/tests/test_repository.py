"""Repository-level reproducibility guards.

These tests do not test pharmacology. They test whether the project can be *reproduced by
someone else*, which is the precondition for every scientific claim in it.

Each one exists because the corresponding defect was real in the previous cycle:

* `np_core` was importable only when pytest ran from `services/np-core`. Run from the
  repository root — which is where a reviewer starts — all nine test modules failed to
  collect with `ModuleNotFoundError: No module named 'np_core'`. The package had never
  been installed; the entire suite depended on the working directory.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


class TestPackageInstallable:
    def test_np_core_imports_independently_of_cwd(self, tmp_path):
        """The package must be importable from anywhere, not just its source directory."""
        result = subprocess.run(
            [sys.executable, "-c", "import np_core; print(np_core.__version__)"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, (
            "np_core is not importable outside its source tree. Install it with "
            f"`uv pip install -e services/np-core`. stderr: {result.stderr[-500:]}"
        )
        assert result.stdout.strip()

    def test_declared_python_version_allows_the_running_interpreter(self):
        """pyproject requires 3.11–3.12; a 3.13+ environment would be unsupported."""
        text = (ROOT / "services" / "np-core" / "pyproject.toml").read_text(encoding="utf-8")
        assert 'requires-python = ">=3.11,<3.13"' in text
        assert sys.version_info[:2] >= (3, 11)


class TestUpstreamPin:
    def test_upstream_manifest_declares_the_pinned_commit(self):
        manifest = json.loads(
            (ROOT / "data" / "upstream" / "vendored-snapshot.json").read_text(encoding="utf-8")
        )
        assert manifest["commit"] == "26d1925851b8b7b5e3399b120cabd4d439f7e590"
        assert manifest["repository"].endswith("Neuropharmacology-Sandbox")
        assert manifest["file_count"] > 300
        paths = {f["path"] for f in manifest["files"]}
        # The files a reviewer actually needs in order to read the upstream rules.
        for required in (
            "README.md",
            "LICENSE",
            "src/domain/provenance/provenance.ts",
            "src/domain/pharmacology/scientific-value.ts",
            "src/engine/types.ts",
            "docs/domain-model.md",
            "docs/provenance.md",
        ):
            assert required in paths, f"upstream snapshot missing {required}"

    def test_upstream_license_is_preserved_verbatim(self):
        license_text = (ROOT / "upstream" / "LICENSE").read_text(encoding="utf-8")
        assert "PolyForm Noncommercial License 1.0.0" in license_text

    @pytest.mark.skipif(
        not (ROOT / "upstream" / "package.json").exists(), reason="upstream not vendored"
    )
    def test_upstream_has_no_project_specific_files(self):
        """Development must not leak into the read-only reference tree."""
        forbidden = [
            "services",
            "apps",
            "np_core",
            "UPSTREAM.md",
        ]
        for name in forbidden:
            assert not (ROOT / "upstream" / name).exists(), (
                f"upstream/{name} exists: the reference tree must not receive new development"
            )


class TestDataArtifacts:
    def test_dataset_manifest_is_present_and_hashed(self):
        path = ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json"
        if not path.exists():
            pytest.skip("dataset not built in this checkout")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert len(manifest["activity_sha256"]) == 64
        assert manifest["n_rows"] == 92363
        assert "CC BY-SA 3.0" in manifest["source_license"]

    def test_registry_ids_are_machine_derived_markers_present(self):
        path = ROOT / "data" / "targets" / "cns_targets.json"
        if not path.exists():
            pytest.skip("registry not built in this checkout")
        registry = json.loads(path.read_text(encoding="utf-8"))
        assert registry["target_count"] == len(registry["targets"])
        assert registry["identifier_sources"], "registry must name where identifiers came from"
        for target in registry["targets"][:25]:
            assert target["provenance"]["identity"] in ("uniprot", "unresolved")


class TestGitignoreHygiene:
    def test_heavy_artifacts_are_not_committable(self):
        """.gitignore must keep weights, caches and the store out of the repository."""
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("data/models/", "data/cache/", "data/np_core.sqlite", "node_modules/", ".venv/"):
            assert pattern in text, f".gitignore must ignore {pattern}"

    def test_external_source_data_is_not_committable(self):
        """BindingDB grants no redistribution right; the claim must match the repo.

        `docs/validation/external-validation-protocol.md` states that only derived
        aggregates are committed. The converted parquet is 22 107 rows of BindingDB SMILES
        and Ki values — source data in another container, not an aggregate — so it has to be
        ignored too. Without this test the licence claim and the tracked files can drift
        apart silently, which is the one kind of drift a licence notice cannot survive.
        """
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("data/external/", "data/datasets/external_*.parquet"):
            assert pattern in text, f".gitignore must ignore {pattern}"

    def test_external_aggregates_are_tracked_not_ignored(self):
        """The manifest and the benchmark JSON *are* committed — that is what makes the
        result checkable without redistributing the source."""
        import subprocess as sp

        if not (ROOT / ".git").exists():
            pytest.skip("not a git checkout")
        for rel in (
            "data/datasets/external_pdsp_ki.manifest.json",
            "data/benchmarks/external_validation.json",
            "data/benchmarks/external_overlap_audit.json",
        ):
            result = sp.run(
                ["git", "check-ignore", "-q", rel], cwd=ROOT, capture_output=True
            )
            assert result.returncode != 0, f"{rel} is ignored but must be committed"

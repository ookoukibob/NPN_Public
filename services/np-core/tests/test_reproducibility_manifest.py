"""Reproducibility manifests must describe the experiment they claim to describe.

These exist because of a concrete defect caught while writing them: the DRD2 manifest labelled its dataset
`structure_disjoint` while the served configuration is `scaffold_disjoint`, because it read the top-level
`split` block of evaluation.json (the reference protocol) instead of the scaffold block. A manifest that
mislabels its own split is worse than none — it certifies the wrong experiment.

The tests read the manifest files when present and the generator's logic unconditionally.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

MANIFESTS = ROOT / "data" / "experiments" / "phase-03.8" / "manifests"
INDEX = ROOT / "docs" / "validation" / "reproducibility-index.json"
GEN = ROOT / "scripts" / "write_repro_manifests.py"
EVAL = ROOT / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression" / "evaluation.json"


def _require_manifests():
    if not MANIFESTS.exists() or not any(MANIFESTS.glob("*.repro.json")):
        pytest.skip("reproducibility manifests not generated in this checkout")


class TestManifestIndexIsCommitted:

    def test_index_exists_and_lists_manifests(self):
        assert INDEX.exists(), (
            "the manifest index must be committed so a reader can see which experiments have a record")
        idx = json.loads(INDEX.read_text(encoding="utf-8"))
        assert idx["manifests"], "the index lists no manifests"
        assert idx["generated_by"].endswith("write_repro_manifests.py")

    def test_index_does_not_embed_dataset_binaries(self):
        """The index is a pointer, not a copy: no hashes of large data are inlined as values."""
        idx = json.loads(INDEX.read_text(encoding="utf-8"))
        assert set(idx) >= {"manifests", "note", "generated_by", "manifest_version"}
        assert all(isinstance(m, str) for m in idx["manifests"])


class TestDrd2ManifestDescribesTheServedConfiguration:
    """The defect that motivated this file: split label vs served split."""

    def test_manifest_split_matches_the_serving_split(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        assert m["dataset"]["split_kind"] == m["serving_split"], (
            f"the manifest describes a {m['dataset']['split_kind']} dataset but serves "
            f"{m['serving_split']} — a reader would reproduce the wrong experiment")

    def test_manifest_rows_match_the_serving_block_of_the_evaluation(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        if not EVAL.exists():
            pytest.skip("evaluation.json absent")
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
        serving_rows = ev["evaluation_scaffold_disjoint"]["split"]["rows"]
        assert m["dataset"]["rows"] == serving_rows, (
            f"manifest rows {m['dataset']['rows']} disagree with the serving split {serving_rows}")

    def test_manifest_folds_sum_to_the_eligible_population(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        total = sum(m["dataset"]["rows"].values())
        assert total == m["dataset"]["eligible_population"], (
            f"folds sum to {total} but the population is {m['dataset']['eligible_population']}")

    def test_reference_evaluation_is_kept_but_labelled(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        ref = m["dataset"].get("reference_evaluation")
        assert ref is not None, "the reference evaluation should be recorded, not dropped"
        assert ref["kind"] != m["dataset"]["split_kind"]
        assert "not the served" in ref["note"]


class TestManifestProvenance:

    def test_every_manifest_names_a_commit_and_a_snapshot(self):
        _require_manifests()
        for p in sorted(MANIFESTS.glob("*.repro.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            assert m["git"]["commit"], f"{p.name} has no commit"
            assert m["snapshot_id"], f"{p.name} has no snapshot id"
            assert m["manifest_version"] == "npn-repro-1.0.0"

    def test_cohort_manifests_record_a_dataset_hash(self):
        _require_manifests()
        for p in sorted(MANIFESTS.glob("*.repro.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            if m["kind"] != "frozen_benchmark":
                continue
            h = m["dataset"]["dataset_sha256"]
            assert h and len(h) == 64, f"{p.name}: dataset hash missing or malformed"

    def test_artifact_is_marked_uncommitted(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        assert m["artifact"]["committed_to_git"] is False, (
            "the generated artifact must not be recorded as committed")
        assert m["artifact"]["regenerate_with"].endswith(".py")

    def test_environment_block_is_complete(self):
        _require_manifests()
        m = json.loads((MANIFESTS / "drd2_ki_regression.repro.json").read_text(encoding="utf-8"))
        for key in ("python", "rdkit", "numpy", "pandas", "scikit_learn", "postgresql",
                    "schema_version", "node"):
            assert key in m["environment"], f"environment block omits {key}"


class TestGeneratorReadsTheServingBlock:

    def test_generator_uses_the_scaffold_block_not_the_toplevel_split(self):
        """Source-level guard for the defect: the DRD2 rows must come from the scaffold block.

        The file has TWO `"dataset": {` blocks — one for the frozen cohorts, one for DRD2. Slicing from the
        first match examines the wrong one, so this locates the DRD2 block by the serving-split marker that
        precedes it.
        """
        src = GEN.read_text(encoding="utf-8")
        serving_idx = src.find('"serving_split": "scaffold_disjoint"')
        assert serving_idx > 0, "no serving_split marker in the generator"
        # Walk back to the DRD2 dataset block: the nearest '"dataset": {' before the serving marker.
        block_start = src.rfind('"dataset": {', 0, serving_idx)
        assert block_start > 0
        block = src[block_start:src.find('"sql": {', block_start)]
        assert "evaluation_scaffold_disjoint" in block, (
            f"the DRD2 dataset block does not read the serving split; it will mislabel the manifest.\n"
            f"block begins: {block[:120]!r}")

    def test_manifest_row_uses_eligible_rows_key(self):
        """The cohort manifests previously read a non-existent `dataset_rows` key and produced None."""
        src = GEN.read_text(encoding="utf-8")
        assert 'get("eligible_rows")' in src, (
            "the generator reads a key the benchmark manifest does not carry")

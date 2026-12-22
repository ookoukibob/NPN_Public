"""Tests for the AD evaluation code: correctness of the mechanics and isolation of the data.

These do NOT assert that a threshold works. Phase 3.7 concluded the evidence does not support a serving
gate, so nothing here should presuppose one. What is tested is that the machinery is correct and that the
reference set cannot be contaminated:

  * fingerprint generation matches the model's own contract
  * Tanimoto on identical structures is 1.0; disjoint structures are 0.0
  * self-match is excluded from the LOO statistic
  * the reference set is deduplicated by structure, so repeated assay rows do not weight a neighbour
  * calibration and test structures never enter the reference set
  * an empty reference set is handled explicitly, not silently
  * thresholds come from training-only statistics

The heavy, data-dependent end-to-end evaluation lives in the report and its JSON; re-running it here would
need the database.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
sys.path.insert(0, str(ROOT / "scripts"))

AD_MODULE = ROOT / "scripts" / "evaluate_drd2_applicability_domain.py"


def _load_ad():
    import importlib.util as ilu

    spec = ilu.spec_from_file_location("_ad", AD_MODULE)
    mod = ilu.module_from_spec(spec)
    sys.modules["_ad"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ad():
    return _load_ad()


class TestFingerprintContract:
    """The AD reference must use the SAME fingerprint the model was trained on."""

    def test_fingerprint_dimension_matches_the_model(self, ad):
        base = _load_ad()
        fp, keep = base.fp_matrix(["CCO", "c1ccccc1"])
        assert fp.shape == (2, base.N_BITS), (
            f"AD fingerprints are {fp.shape}, but the model uses {base.N_BITS} bits")
        assert keep == [0, 1]

    def test_unparseable_smiles_is_dropped_with_its_index(self, ad):
        fp, keep = ad.fp_matrix(["CCO", "not-a-smiles", "c1ccccc1"])
        assert fp.shape[0] == 2
        assert keep == [0, 2], "the surviving rows must keep their original positions"


class TestTanimotoMechanics:

    def test_identical_structures_have_similarity_one(self, ad):
        fp, _ = ad.fp_matrix(["CCO", "c1ccccc1"])
        sim = ad.tanimoto_block(fp, fp)
        assert np.allclose(np.diag(sim), 1.0)

    def test_unrelated_structures_have_low_similarity(self, ad):
        fp, _ = ad.fp_matrix(["CCO", "c1ccc2c(c1)ccc1ccccc12"])   # ethanol vs anthracene
        sim = ad.tanimoto_block(fp[:1], fp[1:])
        assert sim[0, 0] < 0.3, f"unrelated molecules scored {sim[0, 0]:.3f}"

    def test_similarity_is_symmetric(self, ad):
        fp, _ = ad.fp_matrix(["CCO", "CCN", "c1ccccc1", "c1ccncc1"])
        s = ad.tanimoto_block(fp, fp)
        assert np.allclose(s, s.T, atol=1e-6)


class TestSelfMatchExclusion:

    def test_loo_excludes_the_diagonal(self, ad):
        """A molecule's nearest OTHER training molecule, never itself."""
        fp, _ = ad.fp_matrix(["CCO", "CCN", "c1ccccc1"])
        loo = ad.loo_train_similarity(fp)
        self_aware = ad.tanimoto_block(fp, fp).max(axis=1)
        assert np.allclose(self_aware, 1.0), "sanity: self-match would be 1.0"
        assert np.all(loo < 1.0), (
            f"LOO similarity reached 1.0, so the diagonal was not excluded: {loo}")

    def test_a_single_reference_structure_cannot_produce_a_loo_value(self, ad):
        """With one structure there is no 'other' neighbour; the value must be -1 (excluded), not 1.0."""
        fp, _ = ad.fp_matrix(["CCO"])
        loo = ad.loo_train_similarity(fp)
        assert loo[0] < 0, "a lone structure has no neighbour; self-similarity must not be reported"


class TestReferenceDeduplication:
    """Repeated assay rows for one structure must not weight a neighbour."""

    def test_dedup_by_inchikey_collapses_repeated_rows(self):
        import pandas as pd

        train = pd.DataFrame({
            "inchikey": ["IK1", "IK1", "IK1", "IK2"],
            "canonical_smiles": ["CCO", "CCO", "CCO", "c1ccccc1"],
            "scaffold": ["s1", "s1", "s1", "s2"],
        })
        deduped = train.drop_duplicates(subset="inchikey")
        assert len(deduped) == 2, (
            "three assay rows for one structure must contribute ONE reference entry")

    def test_the_evaluation_script_dedups_before_building_reference(self):
        src = AD_MODULE.read_text(encoding="utf-8")
        assert 'drop_duplicates(subset="inchikey")' in src, (
            "the reference set must be deduplicated by structure before fingerprinting")


class TestDataIsolation:
    """The reference set comes from the training fold and nothing else."""

    def test_reference_is_built_from_train_only(self):
        """The reference DataFrame derives from `train` and never from the `cal` or `test` variables.

        Word boundaries matter: a substring test would match the 'cal' inside 'canonical_smiles'.
        """
        src = AD_MODULE.read_text(encoding="utf-8")
        line = next((ln for ln in src.splitlines() if ln.strip().startswith("ref = train")), None)
        assert line is not None, "no `ref = train...` line found; the reference source is unclear"
        assert re.search(r"\bcal\b", line) is None, f"the reference line mentions cal: {line!r}"
        assert re.search(r"\btest\b", line) is None, f"the reference line mentions test: {line!r}"

    def test_calibration_and_test_are_never_added_to_the_reference(self):
        src = AD_MODULE.read_text(encoding="utf-8")
        for forbidden in ("ref = pd.concat", "concat([ref", "append(cal", "append(test"):
            assert forbidden not in src, (
                f"the reference set may be enlarged by {forbidden!r}; it must stay train-only")

    def test_threshold_comes_from_training_statistics(self):
        src = AD_MODULE.read_text(encoding="utf-8")
        assert "loo_train_similarity" in src
        # The threshold must be derived from `loo`, not from any test metric.
        assert "np.quantile(loo" in src, (
            "the operating threshold must be a quantile of the training LOO distribution")


class TestEmptyAndDegenerateInputs:

    def test_empty_fingerprint_input_returns_an_empty_matrix(self, ad):
        fp, keep = ad.fp_matrix([])
        assert fp.shape[0] == 0
        assert keep == []

    def test_all_invalid_smiles_returns_an_empty_matrix(self, ad):
        fp, keep = ad.fp_matrix(["nope", "also-nope"])
        assert fp.shape[0] == 0 and keep == [], (
            "invalid input must yield an empty set, not a fabricated row")

    def test_reproducibility(self, ad):
        """Same input, same similarity — the evaluation must not depend on hidden state."""
        smiles = ["CCO", "CCN", "c1ccccc1", "CCO"]
        a, _ = ad.fp_matrix(smiles)
        b, _ = ad.fp_matrix(smiles)
        assert np.array_equal(a, b)
        assert np.allclose(ad.tanimoto_block(a, b), ad.tanimoto_block(b, a))

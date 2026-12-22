"""Phase 1 leakage-audit regression tests.

Each test encodes a defect that was found by auditing the previous cycle's benchmark, with
the measurement that exposed it. They are written to fail loudly if any of them returns:
a benchmark that leaks is worse than no benchmark, because it produces a number that looks
like evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.bench.negatives import _target_seed, build_all_negatives, build_negatives
from np_core.bench.strict_splits import (
    audit_strict_split,
    both_cold_strict,
    target_cold_clean,
)
from np_core.bench.structure_audit import (
    audit_homologous_targets,
    audit_publications,
    audit_structures,
    audit_target_families,
)


@pytest.fixture(scope="module")
def corpus() -> pd.DataFrame:
    """A small corpus with real property columns, as the schemes require."""
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame(
        {
            "compound_key": [f"C{i:03d}" for i in range(n)],
            "canonical_smiles": ["CCO"] * n,
            "mol_weight": rng.normal(320, 40, n),
            "clogp": rng.normal(2.5, 1.0, n),
            "tpsa": np.abs(rng.normal(60, 20, n)),
        }
    )


class TestNegativeSamplingIntegrity:
    def test_confirmed_actives_are_never_used_as_decoys_anywhere(self, corpus):
        """A compound active at target B must not be a negative at target A.

        Measured on the v5 benchmark: **30.4 % of negative rows** used a compound that was a
        confirmed active at another target, and 2 436 compounds carried both labels. That
        is both a scientific error (unmeasured ≠ inactive) and a benchmark leak.
        """
        positives = pd.DataFrame(
            {
                "target_id": ["T1"] * 5 + ["T2"] * 5,
                "compound_key": [f"C{i:03d}" for i in range(10)],
                "label": [1] * 10,
                "source": ["observed"] * 10,
            }
        )
        sets = build_all_negatives(
            positives_df=positives, corpus=corpus, schemes=("property_matched",), ratio=1.0, seed=0
        )
        labelled = set(positives["compound_key"])
        for negset in sets:
            chosen = set(negset.pairs["compound_key"])
            assert not (chosen & labelled), (
                f"{negset.target_id} used globally labelled compound(s) as decoys: "
                f"{sorted(chosen & labelled)}"
            )
            assert negset.params["excluded_globally_labeled"] > 0

    def test_disabling_the_exclusion_reproduces_the_old_behaviour(self, corpus):
        """The exclusion must be switchable, so its effect is measurable rather than magic."""
        positives = pd.DataFrame(
            {
                "target_id": ["T1"] * 5 + ["T2"] * 5,
                "compound_key": [f"C{i:03d}" for i in range(10)],
                "label": [1] * 10,
                "source": ["observed"] * 10,
            }
        )
        sets = build_all_negatives(
            positives_df=positives,
            corpus=corpus,
            schemes=("uniform",),
            ratio=1.0,
            seed=0,
            exclude_all_positives=False,
        )
        chosen = set().union(*(set(s.pairs["compound_key"]) for s in sets))
        assert chosen & set(positives["compound_key"]), (
            "with the exclusion disabled, cross-target actives must be drawable again"
        )

    def test_each_target_draws_its_own_decoys(self, corpus):
        """Every target received the same decoy compounds, because the same seed was reused.

        Measured on a minimal repro before the fix: T1 and T2 both drew
        `['C11','C18','C20','C28','C29']`. A benchmark where every target shares one decoy
        set lets a model learn one decoy set instead of 40 decision problems.
        """
        positives = pd.DataFrame(
            {
                "target_id": ["T1"] * 5 + ["T2"] * 5,
                "compound_key": [f"C{i:03d}" for i in range(10)],
                "label": [1] * 10,
                "source": ["observed"] * 10,
            }
        )
        sets = {
            s.target_id: set(s.pairs["compound_key"])
            for s in build_all_negatives(
                positives_df=positives, corpus=corpus,
                schemes=("property_matched",), ratio=1.0, seed=0,
            )
        }
        assert sets["T1"] != sets["T2"], "targets must not share an identical decoy set"
        # And the derived seeds must differ, not merely the sampled rows.
        assert _target_seed(0, "T1") != _target_seed(0, "T2")

    def test_target_seed_is_deterministic(self):
        assert _target_seed(7, "TGT_HTR2A_HUMAN") == _target_seed(7, "TGT_HTR2A_HUMAN")
        assert _target_seed(7, "TGT_HTR2A_HUMAN") != _target_seed(7, "TGT_DRD2_HUMAN")
        assert _target_seed(7, "X") != _target_seed(8, "X")

    def test_pool_exhaustion_is_reported_not_hidden(self):
        """When global exclusion empties the pool, the negative set says so."""
        tiny = pd.DataFrame(
            {
                "compound_key": ["A", "B", "C"],
                "canonical_smiles": ["CCO"] * 3,
                "mol_weight": [300.0] * 3,
                "clogp": [2.0] * 3,
                "tpsa": [60.0] * 3,
            }
        )
        positives = pd.DataFrame(
            {"target_id": ["T1"] * 2, "compound_key": ["A", "B"], "label": [1, 1],
             "source": ["observed"] * 2}
        )
        ns = build_negatives(
            target_id="T1", positives=positives, corpus=tiny,
            scheme="uniform", ratio=1.0, seed=0, globally_labeled={"A", "B", "C"},
        )
        assert len(ns.pairs) == 0
        assert any("no candidate compounds remain" in n for n in ns.notes)


class TestStructureAudit:
    def test_exact_duplicate_across_folds_is_detected(self):
        df = pd.DataFrame(
            {
                "canonical_smiles": ["CCO", "CCO", "c1ccccc1", "CC(=O)O"],
                "target_id": ["T1", "T2", "T1", "T2"],
            }
        )
        audit = audit_structures(df, train_idx=np.array([0, 2]), test_idx=np.array([1, 3]),
                                 split_kind="test")
        assert audit.leaks.get("exact_inchikey")
        assert audit.leaks["exact_inchikey"][0].n_test_rows == 1
        assert "same molecule is on both sides" in " ".join(audit.notes)

    def test_stereoisomers_are_detected_by_skeleton(self):
        df = pd.DataFrame(
            {
                "canonical_smiles": ["C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O", "c1ccccc1"],
                "target_id": ["T1", "T2", "T1"],
            }
        )
        audit = audit_structures(df, train_idx=np.array([0, 2]), test_idx=np.array([1]),
                                 split_kind="test")
        assert audit.leaks.get("skeleton_key"), "enantiomers share an InChIKey skeleton"
        assert not audit.leaks.get("exact_inchikey")

    def test_salt_form_is_detected_as_desalted_identity(self):
        df = pd.DataFrame(
            {
                "canonical_smiles": ["CN1C2CCC1CC(C2)OC(=O)c1ccccc1",
                                     "CN1C2CCC1CC(C2)OC(=O)c1ccccc1.Cl"],
                "target_id": ["T1", "T2"],
            }
        )
        audit = audit_structures(df, train_idx=np.array([0]), test_idx=np.array([1]),
                                 split_kind="test")
        # The dataset stores salt-stripped parents, so both should already agree exactly here.
        assert audit.leaks.get("exact_inchikey") or audit.leaks.get("desalted_smiles")

    def test_clean_split_has_no_findings(self):
        df = pd.DataFrame(
            {
                "canonical_smiles": ["CCO", "c1ccccc1", "CC(=O)O", "CCCCCCCC"],
                "target_id": ["T1", "T2", "T3", "T4"],
            }
        )
        audit = audit_structures(df, train_idx=np.array([0, 1]), test_idx=np.array([2, 3]),
                                 split_kind="test")
        assert audit.worst is None


class TestPublicationAndTargetLeakage:
    def test_shared_publication_is_reported(self):
        df = pd.DataFrame(
            {
                "replication_group": ["DOC1", "DOC1", "DOC2"],
                "target_id": ["T1", "T2", "T1"],
            }
        )
        leaks = audit_publications(df, train_idx=np.array([0, 2]), test_idx=np.array([1]))
        assert [x.replication_group for x in leaks] == ["DOC1"]

    def test_missing_publication_is_not_treated_as_a_leak(self):
        df = pd.DataFrame({"replication_group": [None, np.nan], "target_id": ["T1", "T2"]})
        assert audit_publications(df, train_idx=np.array([0]), test_idx=np.array([1])) == []

    def test_shared_target_is_measured_for_the_caller_to_judge(self):
        """The function measures; it does not decide severity — that depends on the split."""
        df = pd.DataFrame(
            {"target_id": ["T1", "T1", "T2"], "target_family": ["gpcr"] * 3}
        )
        shared = audit_target_families(df, train_idx=np.array([0, 2]), test_idx=np.array([1]))
        assert len(shared) == 1 and shared[0].target_id == "T1"

    def test_homology_control_reports_within_family_interpolation(self):
        df = pd.DataFrame(
            {
                "target_id": ["A", "B", "C"],
                "target_family": ["gpcr", "gpcr", "ion_channel"],
                "target_subfamily": ["serotonin", "serotonin", "nav"],
            }
        )
        out = audit_homologous_targets(df, train_idx=np.array([0]), test_idx=np.array([1, 2]))
        assert out["available"] is True
        assert out["n_unseen_test_targets"] == 2
        # B shares a subfamily with A; C does not.
        assert out["n_unseen_sharing_a_subfamily_with_train"] == 1


class TestStrictSplits:
    def test_target_cold_clean_removes_cross_fold_compounds(self):
        """A target-only split leaks compounds on multi-target data: 935 shared, 350 active."""
        rows = []
        for target in ("T1", "T2", "T3", "T4", "T5"):
            for i in range(10):
                rows.append(
                    {
                        "target_id": target,
                        "compound_key": f"C{i:02d}",  # deliberately shared across targets
                        "canonical_smiles": f"{'C' * (i + 1)}O",
                        "label": 1,
                    }
                )
        df = pd.DataFrame(rows)
        split = target_cold_clean(df, seed=1, min_test_rows=1)
        findings = audit_strict_split(df, split)
        fatal = [f for f in findings if f["severity"] == "fatal"]
        assert not fatal, fatal
        assert split.removed_test_rows > 0, (
            "every test compound also appears in training, so rows must be removed"
        )

    def test_both_cold_strict_has_no_union_padding(self):
        rows = []
        for t in range(6):
            for c in range(20):
                rows.append(
                    {
                        "target_id": f"T{t}",
                        "compound_key": f"C{c:02d}",
                        "canonical_smiles": f"{'C' * (c + 1)}O",
                        "label": 1,
                    }
                )
        df = pd.DataFrame(rows)
        split = both_cold_strict(df, seed=2, min_test_rows=1)
        findings = audit_strict_split(df, split)
        assert not [f for f in findings if f["severity"] == "fatal"], findings

    def test_small_intersection_is_reported_not_padded(self):
        rows = []
        for t in range(10):
            for c in range(10):
                rows.append(
                    {
                        "target_id": f"T{t}",
                        "compound_key": f"C{c:02d}",
                        "canonical_smiles": f"{'C' * (c + 1)}O",
                        "label": 1,
                    }
                )
        df = pd.DataFrame(rows)
        split = both_cold_strict(df, seed=3, min_test_rows=10_000)
        assert any("low-power" in n for n in split.notes), (
            "a genuinely small test fold must be declared low-power, not padded to look big"
        )

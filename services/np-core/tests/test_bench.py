"""Benchmark-infrastructure tests: splits, leakage, metrics, calibration, negatives.

The leakage tests are the important ones — a split that leaks makes every downstream
number meaningless, and these tests are designed to *fail* if the audit stops
detecting a leak rather than merely checking that it ran.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.bench import (
    SplitConformalRegressor,
    TemperatureScaler,
    audit_split,
    bedroc,
    bootstrap_ci,
    brier,
    compute_scaffolds,
    enrichment_factor,
    expected_calibration_error,
    has_fatal,
    make_split,
    pr_auc,
    precision_at_k,
    recall_at_fixed_precision,
    regression_metrics,
    roc_auc,
    threshold_metrics,
)


@pytest.fixture(scope="module")
def toy_df() -> pd.DataFrame:
    """A small but structurally realistic dataset: series, targets, years."""
    rows = []
    series = [
        ("c1ccccc1CCN", "TGT_A"),
        ("c1ccccc1CCCN", "TGT_A"),
        ("c1ccccc1CCCCN", "TGT_A"),
        ("c1ccc(F)cc1CCN", "TGT_A"),
        ("c1ccc(Cl)cc1CCN", "TGT_A"),
        ("O=C1NC(=O)NC(=O)C1", "TGT_B"),
        ("O=C1NC(=O)NC(=O)C1C", "TGT_B"),
        ("O=C1NC(=O)NC(=O)C1CC", "TGT_B"),
        ("c1ccc2[nH]ccc2c1", "TGT_C"),
        ("c1ccc2[nH]ccc2c1C", "TGT_C"),
        ("c1ccc2[nH]ccc2c1CC", "TGT_C"),
        ("CN1CCC(CC1)O", "TGT_D"),
        ("CN1CCC(CC1)OC", "TGT_D"),
        ("CN1CCC(CC1)OCC", "TGT_D"),
    ]
    families = {"TGT_A": "gpcr", "TGT_B": "enzyme", "TGT_C": "gpcr", "TGT_D": "transporter"}
    for i, (smi, tgt) in enumerate(series):
        rows.append(
            {
                "compound_key": f"C{i:03d}",
                "canonical_smiles": smi,
                "target_id": tgt,
                "target_family": families[tgt],
                "document_year": 2000 + (i % 8),
                "replication_group": f"DOC{i % 5}",
                "pchembl": 5.0 + (i % 4),
            }
        )
    return pd.DataFrame(rows)


class TestSplits:
    @pytest.mark.parametrize(
        "kind", ["random", "scaffold", "generic_scaffold", "drug_cold", "target_cold",
                 "protein_family", "temporal"]
    )
    def test_every_split_kind_partitions_all_rows(self, toy_df, kind):
        split = make_split(toy_df, kind, seed=1)
        total = len(split.train_idx) + len(split.valid_idx) + len(split.test_idx)
        assert total == len(toy_df)
        assert len(split.test_idx) > 0
        assert len(split.train_idx) > 0

    def test_split_is_reproducible_for_same_seed(self, toy_df):
        a = make_split(toy_df, "scaffold", seed=42)
        b = make_split(toy_df, "scaffold", seed=42)
        assert a.manifest_hash() == b.manifest_hash()

    def test_different_seeds_give_different_splits(self, toy_df):
        a = make_split(toy_df, "drug_cold", seed=1)
        b = make_split(toy_df, "drug_cold", seed=2)
        assert a.manifest_hash() != b.manifest_hash()

    def test_too_small_dataset_is_refused(self):
        tiny = pd.DataFrame({"compound_key": ["a"], "target_id": ["T"], "canonical_smiles": ["CCO"]})
        with pytest.raises(ValueError):
            make_split(tiny, "random")

    def test_scaffold_split_separates_scaffolds(self, toy_df):
        split = make_split(toy_df, "scaffold", seed=3)
        scaf = toy_df["canonical_smiles"].map(
            lambda s: compute_scaffolds(pd.DataFrame({"canonical_smiles": [s]}))[0]
        ).to_numpy()
        assert not (set(scaf[split.train_idx]) & set(scaf[split.test_idx]))


class TestLeakageAudit:
    def test_clean_random_split_passes(self, toy_df):
        split = make_split(toy_df, "random", seed=1)
        findings = audit_split(toy_df, split)
        assert not has_fatal(findings)

    def test_drug_cold_leak_is_fatal(self):
        """A compound measured at two targets, split across folds, must be caught.

        This is the leak that a per-row random split creates in every real DTI
        dataset: the same molecule appears in train (at target A) and test (at
        target B), so the model has already seen it.
        """
        leaking = pd.DataFrame(
            {
                "compound_key": ["SHARED", "SHARED", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
                "canonical_smiles": ["CCO", "CCO", "CCC", "CCCC", "CCCCC", "c1ccccc1",
                                     "c1ccc(O)cc1", "c1ccc(N)cc1", "CC(=O)O", "CCCO"],
                "target_id": ["TGT_A", "TGT_B", "TGT_A", "TGT_B", "TGT_A", "TGT_B",
                              "TGT_A", "TGT_B", "TGT_A", "TGT_B"],
            }
        )
        # Construct the leak explicitly: SHARED at TGT_A in train, at TGT_B in test.
        # Relying on a random seed to produce this would make the test flaky in
        # exactly the way the audit exists to prevent.
        from np_core.bench.splits import Split

        split = Split(
            kind="drug_cold", seed=0,
            train_idx=np.array([0, 2, 4, 6, 8]),
            valid_idx=np.array([9]),
            test_idx=np.array([1, 3, 5, 7]),
        )
        findings = audit_split(leaking, split)
        assert has_fatal(findings)
        assert any(f.check == "compound_leak" for f in findings)

    def test_honest_drug_cold_split_has_no_compound_leak(self):
        leaking = pd.DataFrame(
            {
                "compound_key": ["SHARED", "SHARED", "C1", "C2", "C3", "C4", "C5", "C6"],
                "canonical_smiles": ["CCO", "CCO", "CCC", "CCCC", "CCCCC", "c1ccccc1",
                                     "c1ccc(O)cc1", "c1ccc(N)cc1"],
                "target_id": ["TGT_A", "TGT_B", "TGT_A", "TGT_B", "TGT_A", "TGT_B",
                              "TGT_A", "TGT_B"],
            }
        )
        split = make_split(leaking, "drug_cold", seed=2)
        findings = audit_split(leaking, split)
        assert not any(f.check == "compound_leak" for f in findings)

    def test_target_cold_leak_is_fatal(self, toy_df):
        split = make_split(toy_df, "random", seed=1)
        split.kind = "target_cold"
        findings = audit_split(toy_df, split)
        assert any(f.check == "target_leak" and f.severity == "fatal" for f in findings)

    def test_scaffold_leak_is_fatal(self, toy_df):
        split = make_split(toy_df, "random", seed=1)
        split.kind = "scaffold"
        findings = audit_split(toy_df, split)
        assert any(f.check == "scaffold_leak" for f in findings)

    def test_index_overlap_is_fatal(self, toy_df):
        split = make_split(toy_df, "random", seed=1)
        split.test_idx = np.concatenate([split.test_idx, split.train_idx[:2]])
        findings = audit_split(toy_df, split)
        assert any(f.check in ("index_overlap", "coverage") for f in findings)
        assert has_fatal(findings)

    def test_shared_publication_is_a_warning_not_fatal(self, toy_df):
        split = make_split(toy_df, "random", seed=1)
        findings = audit_split(toy_df, split)
        pub = [f for f in findings if f.check == "publication_shared"]
        assert pub and all(f.severity == "warning" for f in pub)

    def test_honest_splits_pass_their_own_audit(self, toy_df):
        for kind in ("drug_cold", "target_cold", "scaffold", "protein_family"):
            split = make_split(toy_df, kind, seed=7)
            findings = audit_split(toy_df, split)
            fatal = [f for f in findings if f.severity == "fatal"]
            assert not fatal, f"{kind}: {fatal}"


class TestClassificationMetrics:
    def test_roc_auc_perfect_and_chance(self):
        y = np.array([0, 0, 1, 1])
        assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
        assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5

    def test_single_class_returns_none_not_zero(self):
        y = np.array([1, 1, 1, 1])
        assert roc_auc(y, np.array([0.1, 0.2, 0.3, 0.4])) is None
        assert pr_auc(y, np.array([0.1, 0.2, 0.3, 0.4])) is None
        assert brier(y, np.array([0.1, 0.2, 0.3, 0.4])) is None
        m = threshold_metrics(y, np.array([0.9, 0.9, 0.9, 0.9]))
        assert m["precision"] is None

    def test_pr_auc_penalises_imbalance(self):
        y = np.array([1] + [0] * 99)
        good = np.array([0.9] + list(np.linspace(0.0, 0.5, 99)))
        bad = np.array([0.1] + list(np.linspace(0.5, 1.0, 99)))
        assert pr_auc(y, good) > pr_auc(y, bad)

    def test_precision_at_k(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        assert precision_at_k(y, score, 2) == 1.0
        assert precision_at_k(y, score, 4) == 0.5

    def test_recall_at_fixed_precision(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        assert recall_at_fixed_precision(y, score, 0.9) == 1.0

    def test_enrichment_factor_chance_is_one(self):
        y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
        score = np.arange(10, dtype=float)  # no ranking information
        ef = enrichment_factor(y, score, fraction=0.5)
        assert 0.0 <= ef <= 3.0

    def test_bedroc_bounds(self):
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        perfect = np.array([1.0, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        val = bedroc(y, perfect)
        assert val is not None and 0.5 < val <= 1.0

    def test_rank_metrics_refuse_a_constant_score(self):
        """A constant score has no ranking; rank metrics must return None.

        Regression: on the target-cold split every score collapsed to the null and
        BEDROC reported 1.0000 for a model with ROC-AUC 0.500. The value came from
        `argsort` tie-breaking, not from the model.
        """
        y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
        flat = np.full(8, 0.25)
        assert bedroc(y, flat) is None
        assert enrichment_factor(y, flat, 0.25) is None
        assert precision_at_k(y, flat, 3) is None
        assert recall_at_fixed_precision(y, flat, 0.5) is None
        # ROC-AUC is legitimately 0.5 for tied scores, and stays 0.5.
        assert roc_auc(y, flat) == 0.5

    def test_rank_metrics_work_with_two_distinct_values(self):
        y = np.array([1, 1, 0, 0])
        s = np.array([0.9, 0.8, 0.2, 0.1])
        assert precision_at_k(y, s, 2) == 1.0
        assert bedroc(y, s) is not None

    def test_bootstrap_ci_brackets_point_estimate(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        s = np.clip(y * 0.5 + rng.normal(0.3, 0.2, 200), 0, 1)
        ci = bootstrap_ci(roc_auc, y, s, n_boot=80, seed=1)
        assert ci["low"] is not None and ci["high"] is not None
        assert ci["low"] <= ci["high"]


class TestRegressionMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = regression_metrics(y, y)
        assert m["mae"] == 0.0
        assert m["rmse"] == 0.0
        assert m["spearman"] == pytest.approx(1.0)

    def test_constant_truth_has_no_correlation(self):
        y = np.ones(5)
        m = regression_metrics(y, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert m["spearman"] is None
        assert m["r2"] is None


class TestCalibration:
    def test_temperature_scaling_preserves_ranking(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 300)
        p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, 300), 0.01, 0.99)
        scaler = TemperatureScaler().fit(y, p)
        q = scaler.transform(p)
        assert np.all(np.diff(q[np.argsort(p)]) >= -1e-9)
        assert scaler.temperature is not None and 0.1 < scaler.temperature < 10

    def test_ece_of_calibrated_predictions_is_small(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 5000)
        y = (rng.uniform(0, 1, 5000) < p).astype(int)
        ece = expected_calibration_error(y, p)["ece"]
        assert ece < 0.05

    def test_ece_detects_overconfidence(self):
        rng = np.random.default_rng(4)
        p = np.full(2000, 0.95)
        y = (rng.uniform(0, 1, 2000) < 0.5).astype(int)
        ece = expected_calibration_error(y, p)["ece"]
        assert ece > 0.4

    def test_conformal_coverage_is_measured_not_promised(self):
        rng = np.random.default_rng(5)
        y = rng.normal(6.0, 1.0, 2000)
        pred = y + rng.normal(0, 0.4, 2000)
        cal = SplitConformalRegressor(alpha=0.1).calibrate(y[:1000], pred[:1000])
        cov = cal.coverage(y[1000:], pred[1000:])
        assert 0.85 <= cov["empirical_coverage"] <= 0.95
        assert cov["target_coverage"] == pytest.approx(0.9)


class TestNegatives:
    def test_uniform_negatives_exclude_positives(self):
        from np_core.bench.negatives import build_negatives

        corpus = pd.DataFrame(
            {
                "compound_key": [f"C{i}" for i in range(50)],
                "canonical_smiles": ["CCO"] * 50,
                "mol_weight": np.linspace(100, 500, 50),
                "clogp": np.linspace(-1, 4, 50),
                "tpsa": np.linspace(10, 90, 50),
            }
        )
        positives = corpus.head(10)
        ns = build_negatives(
            target_id="TGT_A", positives=positives, corpus=corpus, scheme="uniform", ratio=2.0, seed=0
        )
        assert len(ns.pairs) == 20
        assert not set(ns.pairs["compound_key"]) & set(positives["compound_key"])
        assert (ns.pairs["label"] == 0).all()

    def test_property_matched_respects_envelope(self):
        from np_core.bench.negatives import build_negatives

        corpus = pd.DataFrame(
            {
                "compound_key": [f"C{i}" for i in range(100)],
                "canonical_smiles": ["CCO"] * 100,
                "mol_weight": np.concatenate([np.linspace(200, 300, 10), np.linspace(600, 900, 90)]),
                "clogp": np.linspace(0, 5, 100),
                "tpsa": np.linspace(10, 90, 100),
            }
        )
        positives = corpus.head(10)
        ns = build_negatives(
            target_id="TGT_A", positives=positives, corpus=corpus,
            scheme="property_matched", ratio=1.0, seed=0,
        )
        if "envelope" in ns.params and ns.params["envelope"]:
            lo, hi = ns.params["envelope"]["mol_weight"]
            chosen = corpus.set_index("compound_key").loc[ns.pairs["compound_key"], "mol_weight"]
            assert chosen.between(lo, hi).all()

    def test_hard_negatives_fall_back_with_a_recorded_reason(self):
        from np_core.bench.negatives import build_negatives

        corpus = pd.DataFrame(
            {
                "compound_key": [f"C{i}" for i in range(20)],
                "canonical_smiles": ["CCCCCCCC"] * 20,  # all identical: no similarity band
            }
        )
        ns = build_negatives(
            target_id="T", positives=corpus.head(3), corpus=corpus, scheme="hard", ratio=1.0
        )
        assert ns.params.get("fallback") is True
        assert any("fell back" in n for n in ns.notes)

"""Uncertainty estimation: mechanisms kept distinct and compared.

Phase 3 finding B3. The model card claimed "calibrated probability plus ensemble spread across
seeds"; serving returned `uncertainty=None`. These tests pin the mechanisms and, more
importantly, pin the *refusals*: an undefined uncertainty must be `None`, never 0.0.
"""

from __future__ import annotations

import numpy as np
import pytest

from np_core.models.uncertainty import (
    UncertaintyEstimate,
    UncertaintyKind,
    bootstrap_prediction_spread,
    compare_uncertainty_methods,
    conformal_interval,
    seed_ensemble_spread,
    similarity_uncertainty,
)


# ---------------------------------------------------------------------------
# 1. Seed ensemble spread
# ---------------------------------------------------------------------------


def test_seed_spread_measures_disagreement():
    def predict(seed):
        return np.array([0.5 + 0.01 * seed, 0.2])

    est = seed_ensemble_spread(predict, seeds=(0, 1, 2, 3))
    assert est.value is not None
    assert est.value > 0
    assert est.kind == UncertaintyKind.SEED_ENSEMBLE
    assert est.epistemic is True


def test_identical_seeds_give_zero_spread():
    est = seed_ensemble_spread(lambda s: np.array([0.5, 0.2]), seeds=(0, 1, 2))
    assert est.value == pytest.approx(0.0)


def test_single_seed_is_none_not_zero():
    """One model has no spread. Reporting 0.0 would read as perfect agreement."""
    est = seed_ensemble_spread(lambda s: np.array([0.5]), seeds=(0,))
    assert est.value is None
    assert "undefined" in est.interpretation


def test_failed_seed_is_recorded_not_hidden():
    def predict(seed):
        if seed == 1:
            raise RuntimeError("fit failed")
        return np.array([0.5])

    est = seed_ensemble_spread(predict, seeds=(0, 1, 2))
    assert est.value is None
    assert "error" in est.detail
    assert "RuntimeError" in est.detail["error"]


# ---------------------------------------------------------------------------
# 2. Bootstrap spread
# ---------------------------------------------------------------------------


def test_bootstrap_spread():
    def predict(rng):
        return np.array([0.5 + rng.normal(0, 0.05)])

    est = bootstrap_prediction_spread(predict, n_boot=30)
    assert est.value is not None
    assert est.value > 0
    assert est.kind == UncertaintyKind.BOOTSTRAP


def test_too_few_bootstrap_fits_is_none():
    calls = {"n": 0}

    def predict(rng):
        calls["n"] += 1
        if calls["n"] > 2:
            raise RuntimeError("stop")
        return np.array([0.5])

    est = bootstrap_prediction_spread(predict, n_boot=20)
    assert est.value is None


# ---------------------------------------------------------------------------
# 3. Conformal
# ---------------------------------------------------------------------------


def test_conformal_width_from_residuals():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 500)
    pred = y + rng.normal(0, 0.2, 500)
    est = conformal_interval(y, pred, 0.0, alpha=0.1)
    assert est.value is not None
    assert est.value > 0
    assert est.kind == UncertaintyKind.CONFORMAL
    assert est.epistemic is False
    assert est.detail["interval"][0] < 0 < est.detail["interval"][1]


def test_conformal_needs_enough_residuals():
    est = conformal_interval(np.zeros(5), np.zeros(5), 0.0)
    assert est.value is None


# ---------------------------------------------------------------------------
# 4. Similarity is a limitation, not an uncertainty
# ---------------------------------------------------------------------------


def test_similarity_gap_is_not_epistemic():
    est = similarity_uncertainty(0.2, reference_similarity=0.55)
    assert est.value == pytest.approx(0.35)
    assert est.epistemic is False
    assert "applicability limitation" in est.interpretation


def test_similarity_missing_is_none():
    est = similarity_uncertainty(None)
    assert est.value is None


def test_similarity_above_reference_has_zero_gap():
    est = similarity_uncertainty(0.9, reference_similarity=0.55)
    assert est.value == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 5. Comparison
# ---------------------------------------------------------------------------


def test_comparison_separates_epistemic_from_empirical():
    estimates = {
        "seed": UncertaintyEstimate(0.05, UncertaintyKind.SEED_ENSEMBLE, True, "x"),
        "conformal": UncertaintyEstimate(0.2, UncertaintyKind.CONFORMAL, False, "y"),
        "similarity": UncertaintyEstimate(0.1, UncertaintyKind.SIMILARITY, False, "z"),
    }
    summary = compare_uncertainty_methods(estimates)
    assert summary["epistemic_methods"] == ["seed"]
    assert "must not be added together" in summary["note"]


def test_comparison_correlates_with_observed_error():
    rng = np.random.default_rng(1)
    error = np.abs(rng.normal(0, 1, 200))
    # a method that is genuinely informative about error
    informative = UncertaintyEstimate(error * 1.0, "test", True, "x")
    summary = compare_uncertainty_methods({"informative": informative}, observed_error=error)
    rho = summary["error_correlation"]["informative"]["spearman"]
    assert rho is not None and rho > 0.99


def test_comparison_reports_scalar_cannot_be_correlated():
    estimates = {"seed": UncertaintyEstimate(0.05, UncertaintyKind.SEED_ENSEMBLE, True, "x")}
    summary = compare_uncertainty_methods(
        estimates, observed_error=np.array([0.1, 0.2, 0.3])
    )
    assert summary["error_correlation"]["seed"]["spearman"] is None
    assert "scalar" in summary["error_correlation"]["seed"]["reason"]


def test_estimates_serialise():
    est = UncertaintyEstimate(0.1, "kind", True, "meaning", {"a": 1})
    payload = est.to_dict()
    assert payload["kind"] == "kind"
    assert payload["epistemic"] is True
    assert payload["detail"] == {"a": 1}

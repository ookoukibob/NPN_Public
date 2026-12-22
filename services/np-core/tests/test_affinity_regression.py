"""Affinity regression: training, evaluation, conformal coverage, registry and API contract.

Each test names the defect it prevents. The regression pilot is easy to fake — return a plausible pKi and a
±0.5 band — so what is checked here is that the numbers come from data, that the interval's coverage was
measured rather than assumed, and that an unsupported target produces absence rather than a value.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.models.affinity import (  # noqa: E402
    AffinityRegressor,
    TargetRegressor,
)
from np_core.models.base import ModelCard, Prediction  # noqa: E402
from np_core.models.uncertainty import conformal_interval  # noqa: E402

EVAL = ROOT / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression" / "evaluation.json"
ARTIFACT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"


def _require_artifact():
    if not ARTIFACT.exists():
        pytest.skip("regression artifact not trained in this checkout")


@pytest.fixture(scope="module")
def evaluation() -> dict:
    """The measured evaluation report, or a SKIP when it was never generated here.

    A skip - not an error. `assert EVAL.exists()` inside a fixture raises a setup ERROR, which in CI errored
    every dependent test; the workflow then swallowed the non-zero exit and the run went green.

    ONLY absence skips. A report that exists but cannot be parsed, or that lacks a required key, is a defect
    and must fail: that is why there is no try/except around the parse.
    """
    if not EVAL.exists():
        pytest.skip(
            f"{EVAL.relative_to(ROOT)} is not present in this checkout, so the checks that compare the "
            f"report against the model cannot run: fold conservation, metric-to-test-fold agreement, and "
            f"coverage-denominator correspondence. Generate it with "
            f"scripts/train_drd2_affinity_regressor.py, or run in an environment that has it."
        )
    # Parsed WITHOUT a guard on purpose: malformed JSON here is a defect, not a missing resource.
    return json.loads(EVAL.read_text(encoding="utf-8"))


class TestEvaluationReportIsHonest:

    def test_reports_both_split_kinds(self, evaluation):
        """One split kind alone would let an interpolation result stand as a generalisation result."""
        assert "evaluation_structure_disjoint" in evaluation
        assert "evaluation_scaffold_disjoint" in evaluation

    def test_scaffold_disjoint_is_weaker_than_structure_disjoint(self, evaluation):
        """If recognising a chemotype were as good as extrapolating to a new one, the split choice
        would be cosmetic. It is not, and the gap must be visible."""
        s = evaluation["evaluation_structure_disjoint"]["model"]["r2"]
        sc = evaluation["evaluation_scaffold_disjoint"]["model"]["r2"]
        assert sc < s, f"scaffold-disjoint R2 {sc} is not below structure-disjoint {s}"

    def test_every_metric_has_its_population(self, evaluation):
        """Each reported n must equal the test fold it was computed on."""
        sd = evaluation["evaluation_structure_disjoint"]
        assert sd["model"]["n"] > 100
        # The structure split's row counts live once, at the top level.
        assert evaluation["split"]["rows"]["test"] == sd["model"]["n"]

        sc = evaluation["evaluation_scaffold_disjoint"]
        assert sc["model"]["n"] > 100
        assert sc["split"]["rows"]["test"] == sc["model"]["n"], (
            "the scaffold block's metric n disagrees with its own test count")

    def test_baseline_is_compared_on_the_same_rows(self, evaluation):
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            block = evaluation[key]
            assert block["baseline"]["n"] == block["model"]["n"], (
                f"{key}: baseline and model were scored on different rows")

    def test_model_beats_the_median_baseline(self, evaluation):
        """A model that cannot beat a constant is not a model worth serving."""
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            block = evaluation[key]
            assert block["model"]["mae"] < block["baseline"]["mae"], (
                f"{key}: model MAE {block['model']['mae']} does not beat baseline "
                f"{block['baseline']['mae']}")

    def test_no_classification_metrics_are_reported(self, evaluation):
        """ROC-AUC on a regression task would be a category error.

        Checks the metric KEYS, not every occurrence of the word: the caveat paragraph legitimately
        says the external set "says nothing about regression accuracy".
        """
        metric_keys = set()
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            metric_keys.update(evaluation[key]["model"])
            metric_keys.update(evaluation[key]["baseline"])
        for wrong in ("roc_auc", "pr_auc", "accuracy", "brier", "bedroc"):
            assert wrong not in metric_keys, (
                f"a classification metric {wrong!r} is reported for a regression task")
        # And the regression metrics that must be there.
        for required in ("mae", "rmse", "r2", "spearman"):
            assert required in metric_keys, f"the regression report omits {required}"


class TestConformalCoverage:

    def test_coverage_is_measured_not_assumed(self, evaluation):
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            cov = evaluation[key]["coverage"]
            assert cov["observed_test_coverage"] is not None, (
                f"{key}: observed coverage is absent, so the interval is an unverified claim")
            assert 0.0 <= cov["observed_test_coverage"] <= 1.0

    def test_nominal_and_observed_are_reported_separately(self, evaluation):
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            cov = evaluation[key]["coverage"]
            assert "nominal_coverage" in cov and "observed_test_coverage" in cov
            assert cov["nominal_coverage"] == pytest.approx(0.90)

    def test_observed_coverage_is_not_assumed_to_equal_nominal(self, evaluation):
        """The whole point of measuring: they differ, and the report must not round it away."""
        cov = evaluation["evaluation_scaffold_disjoint"]["coverage"]
        assert abs(cov["observed_test_coverage"] - cov["nominal_coverage"]) > 0.005, (
            "observed coverage is within 0.5pp of nominal on new chemotypes, which would be a "
            "coincidence worth double-checking rather than assuming")

    def test_coverage_denominators_match_their_folds(self, evaluation):
        """coverage.calibration_n and .test_n must describe the folds they name.

        The previous line here was `calibration_n != test_n or True`, which was always true. Population
        correspondence is the property that actually matters: a coverage figure computed on one fold but
        labelled with another fold's size is exactly the class of defect this suite exists to catch.
        """
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            block = evaluation[key]
            rows = block["split"]["rows"]
            assert block["coverage"]["calibration_n"] > 0
            assert block["coverage"]["test_n"] > 0
            assert block["coverage"]["calibration_n"] == rows["calibration"], (
                f"{key}: coverage says {block['coverage']['calibration_n']} calibration rows, but the "
                f"calibration fold has {rows['calibration']}")
            assert block["coverage"]["test_n"] == rows["test"], (
                f"{key}: coverage says {block['coverage']['test_n']} test rows, but the test fold has "
                f"{rows['test']}")

    def test_interval_units_are_stated(self, evaluation):
        for key in ("evaluation_structure_disjoint", "evaluation_scaffold_disjoint"):
            assert "pKi" in evaluation[key]["coverage"]["units"]

    def test_too_few_calibration_residuals_yields_no_interval(self):
        """The abstention path: a width cannot be invented from 3 residuals."""
        est = conformal_interval(np.array([0.1, 0.2, 0.3]),
                                 np.zeros(3), 5.0, alpha=0.1)
        assert est.value is None, "a conformal width was produced from too few residuals"
        assert "too few" in est.interpretation

    def test_width_grows_with_alpha_confidence(self):
        """A 90% interval must be narrower than a 99% one; otherwise the quantile is wrong."""
        y = np.linspace(0, 10, 200)
        pred = np.full(200, 5.0)
        w90 = conformal_interval(y, pred, 5.0, alpha=0.10).value
        w99 = conformal_interval(y, pred, 5.0, alpha=0.01).value
        assert w90 is not None and w99 is not None
        assert w90 < w99, f"90% width {w90} is not below 99% width {w99}"


class TestServedAdapter:

    def test_supported_targets_is_exactly_one(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        assert reg.supported_targets() == ["TGT_DRD2_HUMAN"]
        assert reg.is_available()[0] is True

    def test_unsupported_target_returns_absence_not_a_number(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        preds = reg.predict("CCO", ["TGT_KCNH2_HUMAN"])
        p = preds[0]
        assert p.available is False
        assert p.score is None, "an unsupported target received a numeric score"
        assert p.score_kind is None or p.score_kind == "regression"
        assert "not fitted" in (p.notes or "")

    def test_supported_target_returns_pki_and_interval(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        smiles = "Clc1ccc(cc1)C(=O)CCCN1CCC(O)(CC1)c1ccc(Cl)cc1"
        p = reg.predict(smiles, ["TGT_DRD2_HUMAN"])[0]
        assert p.available is True
        assert p.score is not None
        # pKi for a DRD2 ligand must be in a physically sane range, not an arbitrary float.
        assert 2.0 < p.score < 12.0, f"pKi {p.score} is outside any plausible affinity range"
        interval = p.domain_detail["prediction_interval"]
        assert interval is not None and len(interval) == 2
        assert interval[0] < p.score < interval[1], "the point estimate is outside its own interval"
        assert p.uncertainty is not None and p.uncertainty > 0

    def test_interval_half_width_matches_uncertainty(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        p = reg.predict("CCO", ["TGT_DRD2_HUMAN"])[0]
        lo, hi = p.domain_detail["prediction_interval"]
        assert p.uncertainty == pytest.approx((hi - lo) / 2, rel=1e-9)

    def test_coverage_travels_with_the_interval(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        p = reg.predict("CCO", ["TGT_DRD2_HUMAN"])[0]
        cov = p.domain_detail["coverage"]
        assert cov["available"] is True
        assert cov["observed_test_coverage"] is not None
        assert cov["nominal_coverage"] == pytest.approx(0.9)

    def test_unparseable_structure_abstains(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        p = reg.predict("not-a-smiles!!!", ["TGT_DRD2_HUMAN"])[0]
        assert p.available is False and p.score is None

    def test_card_declares_the_regression_task(self):
        card = AffinityRegressor.card
        assert isinstance(card, ModelCard)
        assert card.task == "affinity_regression"
        assert "DRD2" in card.computes
        assert "not" in card.does_not_compute.lower()
        assert any("scaffold" in lim.lower() for lim in card.known_limitations), (
            "the card must record that scaffold-disjoint performance is materially lower")

    def test_artifact_hash_is_recorded(self):
        _require_artifact()
        reg = AffinityRegressor.load(ARTIFACT)
        assert reg.artifact_sha256 and len(reg.artifact_sha256) == 64
        import hashlib
        assert reg.artifact_sha256 == hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()


class TestApiIntegration:

    def test_runtime_registers_the_regressor(self):
        _require_artifact()
        from np_core.api import runtime as rt_mod

        rt_mod.RUNTIME = rt_mod.Runtime()
        rt = rt_mod.get_runtime()
        assert "drd2_ki_regressor" in rt.models
        assert rt.model_status["drd2_ki_regressor"]["loaded"] is True

    def test_missing_artifact_is_reported_not_silent(self, monkeypatch):
        from np_core.api import runtime as rt_mod

        monkeypatch.setattr(rt_mod, "MODELS_DIR", Path("/nonexistent-models-dir"))
        rt = rt_mod.Runtime()
        rt._load_models()
        status = rt.model_status["drd2_ki_regressor"]
        assert status["loaded"] is False
        assert status["reason"]

    def test_public_serialisation_releases_score_and_interval(self):
        _require_artifact()
        from np_core.models import policy

        reg = AffinityRegressor.load(ARTIFACT)
        p = reg.predict("Clc1ccc(cc1)C(=O)CCCN1CCC(O)(CC1)c1ccc(Cl)cc1",
                        ["TGT_DRD2_HUMAN"])[0]
        doc = policy.serialize(p)
        assert doc["score_kind"] == "regression"
        assert doc["score"] is not None
        dd = doc["domain_detail"]
        assert dd["endpoint"] == "ki"
        assert dd["units"] == "pKi"
        assert dd["prediction_interval"] is not None
        assert dd["coverage"]["observed_test_coverage"] is not None
        assert doc["diagnostics_status"] == "complete", (
            "the regression block was quarantined: its fields are not declared in the schema")

    def test_unsupported_target_serialises_as_abstention(self):
        _require_artifact()
        from np_core.models import policy

        reg = AffinityRegressor.load(ARTIFACT)
        p = reg.predict("CCO", ["TGT_KCNH2_HUMAN"])[0]
        doc = policy.serialize(p)
        assert doc["score"] is None
        assert doc["available"] is False
        assert doc["abstention"]["abstained"] is True
        assert doc["abstention"]["reason"] == "unsupported_target"

    def test_classification_models_still_load(self):
        """The regression adapter must not disturb the existing models."""
        _require_artifact()
        from np_core.api import runtime as rt_mod

        rt_mod.RUNTIME = rt_mod.Runtime()
        rt = rt_mod.get_runtime()
        for model_id in ("sea_lite", "boosted_target_clf"):
            assert model_id in rt.model_status
            assert "loaded" in rt.model_status[model_id]

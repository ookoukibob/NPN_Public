"""Population conservation for both splits, and serving/coverage coherence.

These exist because of two concrete defects:

1. The report's scaffold row read 7,939 / 1,761 / 1,719 = 11,419 against an 11,358 population. The first
   two numbers were copied from the FROZEN phase-03.4 audit (7,939/1,761/1,658) and the third from a
   different run. Two experiments stitched into one row; conservation never checked.

2. The served estimator and its calibration residuals came from the structure-disjoint fit, while the API
   reported the scaffold-disjoint coverage beside it. The interval and the coverage described different
   experiments.

Neither defect is detectable by "the field exists and is non-empty". Both need arithmetic and identity
checks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

EVAL = ROOT / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression" / "evaluation.json"
ARTIFACT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"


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


def _require_artifact():
    if not ARTIFACT.exists():
        pytest.skip("regression artifact not trained in this checkout")


class TestPopulationConservation:
    """Each split must partition the SAME eligible population, exactly."""

    def test_the_report_states_the_eligible_population(self, evaluation):
        assert "eligible_population" in evaluation, (
            "without an explicit population, a fold sum cannot be checked against anything")
        assert evaluation["eligible_population"] > 0

    @pytest.mark.parametrize("block", ["evaluation_structure_disjoint",
                                       "evaluation_scaffold_disjoint"])
    def test_folds_sum_to_the_eligible_population(self, evaluation, block):
        rows = evaluation[block]["split"]["rows"]
        total = rows["train"] + rows["calibration"] + rows["test"]
        assert total == evaluation["eligible_population"], (
            f"{block}: {rows['train']} + {rows['calibration']} + {rows['test']} = {total}, "
            f"but the eligible population is {evaluation['eligible_population']}. "
            f"A fold sum that misses the population means records were lost or double-counted.")

    def test_both_splits_partition_the_same_population(self, evaluation):
        """The two splits describe one cohort; their totals must agree."""
        a = evaluation["evaluation_structure_disjoint"]["split"]["rows"]
        b = evaluation["evaluation_scaffold_disjoint"]["split"]["rows"]
        assert sum(a.values()) == sum(b.values()), (
            f"the two splits cover different populations: {sum(a.values())} vs {sum(b.values())}")

    @pytest.mark.parametrize("block", ["evaluation_structure_disjoint",
                                       "evaluation_scaffold_disjoint"])
    def test_no_fold_is_empty(self, evaluation, block):
        rows = evaluation[block]["split"]["rows"]
        for fold in ("train", "calibration", "test"):
            assert rows[fold] > 0, f"{block}: fold {fold!r} is empty"

    @pytest.mark.parametrize("block", ["evaluation_structure_disjoint",
                                       "evaluation_scaffold_disjoint"])
    def test_metric_n_equals_the_test_fold(self, evaluation, block):
        b = evaluation[block]
        assert b["model"]["n"] == b["split"]["rows"]["test"], (
            f"{block}: the metric reports n={b['model']['n']} but the test fold has "
            f"{b['split']['rows']['test']} rows")

    @pytest.mark.parametrize("block", ["evaluation_structure_disjoint",
                                       "evaluation_scaffold_disjoint"])
    def test_calibration_n_equals_the_calibration_fold(self, evaluation, block):
        b = evaluation[block]
        assert b["coverage"]["calibration_n"] == b["split"]["rows"]["calibration"], (
            f"{block}: coverage says {b['coverage']['calibration_n']} calibration rows but the "
            f"fold has {b['split']['rows']['calibration']}")

    def test_the_report_does_not_quote_the_frozen_audit_numbers(self, evaluation):
        """7,939 / 1,761 came from the phase-03.4 audit and do not belong to this run.

        Its test fold was 1,658; the value in this report is 1,719, so the row was a mix of two
        experiments. The genuine scaffold split of 11,358 records is 7,841 / 1,798 / 1,719.
        """
        rows = evaluation["evaluation_scaffold_disjoint"]["split"]["rows"]
        assert (rows["train"], rows["calibration"]) != (7939, 1761), (
            "the scaffold row carries the phase-03.4 audit's train/validation counts; those describe a "
            "different split of the same cohort and must not be quoted as this run's result")


class TestServingIsOneConfiguration:
    """The served estimator, its residuals and its coverage must come from the same experiment."""

    def test_serving_split_is_declared(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        assert tm.serving_split in ("scaffold_disjoint", "structure_disjoint")

    def test_calibration_residuals_match_the_declared_count(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        assert tm.calibration_residuals.size == tm.calibration_n, (
            f"{tm.calibration_residuals.size} residuals against a stated calibration_n of "
            f"{tm.calibration_n}: the interval was built from a different fold than it claims")

    def test_coverage_is_stored_for_the_serving_split_only(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        assert tm.serving_split in tm.measured_coverage, (
            "the served model has no coverage for its own split; the API would have to borrow another "
            "configuration's figure")
        assert set(tm.measured_coverage) == {tm.serving_split}, (
            f"coverage is stored for {sorted(tm.measured_coverage)} but only "
            f"{tm.serving_split!r} is served; a second key is the ambiguity that caused the mismatch")

    def test_served_metrics_belong_to_the_serving_split(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        assert tm.serving_split in tm.metrics, (
            "the card quotes metrics that do not exist for the served split")

    def test_api_coverage_equals_the_serving_coverage(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        reg = AffinityRegressor.load(ARTIFACT)
        tm = reg.models["TGT_DRD2_HUMAN"]
        p = reg.predict("CCO", ["TGT_DRD2_HUMAN"])[0]
        cov = p.domain_detail["coverage"]
        assert cov["observed_test_coverage"] == tm.measured_coverage[tm.serving_split]
        assert cov["serving_split"] == tm.serving_split
        assert cov["test_n"] == tm.test_n

    def test_interval_is_reproducible_from_the_stored_residuals(self):
        """The decisive check: recompute the width from the artifact's own residuals."""
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor
        from np_core.models.uncertainty import conformal_interval

        reg = AffinityRegressor.load(ARTIFACT)
        tm = reg.models["TGT_DRD2_HUMAN"]
        est = conformal_interval(tm.calibration_residuals,
                                 np.zeros_like(tm.calibration_residuals),
                                 0.0, alpha=tm.alpha)
        p = reg.predict("CCO", ["TGT_DRD2_HUMAN"])[0]
        assert est.value is not None
        assert abs(p.uncertainty - est.value) < 1e-12, (
            "the served interval is not the one these residuals produce: estimator and residuals "
            "come from different fits")

    def test_artifact_population_matches_the_report(self, evaluation):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        total = tm.train_n + tm.calibration_n + tm.test_n
        assert total == evaluation["eligible_population"], (
            f"the artifact's folds sum to {total} but the report says "
            f"{evaluation['eligible_population']}")

    def test_unsupported_target_still_abstains(self):
        _require_artifact()
        from np_core.models import policy
        from np_core.models.affinity import AffinityRegressor

        p = AffinityRegressor.load(ARTIFACT).predict("CCO", ["TGT_KCNH2_HUMAN"])[0]
        assert p.available is False and p.score is None
        doc = policy.serialize(p)
        assert doc["abstention"]["reason"] == "unsupported_target"

    def test_projection_stays_complete(self):
        _require_artifact()
        from np_core.api import schemas
        from np_core.models.affinity import AffinityRegressor

        reg = AffinityRegressor.load(ARTIFACT)
        out = schemas.sanitize_model_card(reg.describe(), target_ids=("TGT_DRD2_HUMAN",))
        assert out["projection_status"] == "complete", out.get("omitted_fields")

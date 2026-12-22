"""The public ModelCard must not claim a calibration split the served model does not use.

THE DEFECT THIS GUARDS

The card said:

    calibration_method = "split-conformal on a structure-disjoint calibration fold"

while the served estimator, residuals and test fold are all scaffold-disjoint. The card is what a reader
takes at face value, so this published a provenance that was simply false — and it had already drifted once
when the serving configuration changed.

`known_limitations` carried the same error from the other direction: "internal structure-disjoint evaluation
only", which both mislabels the served split and understates that two evaluations exist.

These tests load the real artifact and read the real `describe()` output. They do not grep source text:
a string assertion on the file would pass even if the emitted card differed from the written one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

ARTIFACT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"


def _require_artifact():
    if not ARTIFACT.exists():
        pytest.skip("regression artifact not trained in this checkout")


@pytest.fixture(scope="module")
def described() -> dict:
    _require_artifact()
    from np_core.models.affinity import AffinityRegressor

    return AffinityRegressor.load(ARTIFACT).describe()


class TestCardDoesNotMisleadAboutCalibration:

    def test_card_does_not_name_a_calibration_split(self, described):
        """The card must stay split-agnostic; the served block names the split.

        A hardcoded split name in the card can drift again the moment serving changes — it did once.
        """
        method = described["card"]["calibration_method"].lower()
        assert "structure-disjoint" not in method, (
            "the card still claims a structure-disjoint calibration fold, but the served model and its "
            "residuals are scaffold-disjoint")
        assert "scaffold-disjoint" not in method, (
            "the card hardcodes a split name; which split is in force belongs in "
            "served.calibration.calibration_partition, which reads the model's own serving_split")

    def test_card_still_explains_what_conformal_means(self, described):
        """Split-agnostic is not the same as vague: the mechanism must remain described."""
        method = described["card"]["calibration_method"].lower()
        assert "conformal" in method
        assert "residual" in method
        assert "coverage" in method
        assert "served.calibration.calibration_partition" in method, (
            "the card should tell a reader where the actual split is reported")

    def test_served_partition_matches_the_models_serving_split(self, described):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        partition = described["served"]["calibration"]["calibration_partition"]
        assert tm.serving_split in partition, (
            f"served.calibration_partition={partition!r} does not name the actual serving split "
            f"{tm.serving_split!r}")

    def test_card_and_served_block_do_not_contradict_each_other(self, described):
        """The card must not assert a split the served block denies."""
        card_method = described["card"]["calibration_method"].lower()
        partition = described["served"]["calibration"]["calibration_partition"].lower()
        if "structure-disjoint" in card_method:
            assert "structure" in partition, (
                "card claims structure-disjoint calibration while the served block reports "
                f"{partition!r}")
        # Converse: whatever the partition names, the card must not name the other one.
        if "scaffold" in partition:
            assert "structure-disjoint" not in card_method


class TestLimitationsDescribeTheRealEvaluationScope:

    def test_limitations_do_not_say_structure_disjoint_is_the_only_evaluation(self, described):
        limitations = " ".join(described["card"]["known_limitations"]).lower()
        assert "internal structure-disjoint evaluation only" not in limitations, (
            "the card still says the evaluation is structure-disjoint only; two evaluations exist and "
            "scaffold-disjoint is the serving configuration")

    def test_limitations_name_both_evaluations(self, described):
        limitations = " ".join(described["card"]["known_limitations"]).lower()
        assert "structure-disjoint" in limitations
        assert "scaffold-disjoint" in limitations, (
            "the serving split must be named in the limitations, not only the reference evaluation")

    def test_limitations_identify_the_serving_split(self, described):
        limitations = " ".join(described["card"]["known_limitations"]).lower()
        assert "serving configuration" in limitations or "served" in limitations, (
            "the card should say which split is actually served, not merely list both")

    def test_the_external_validation_gap_is_still_recorded(self, described):
        """Narrowing the wording must not drop the honest limitation."""
        limitations = " ".join(described["card"]["known_limitations"]).lower()
        assert "external" in limitations, (
            "the absence of external regression validation must stay stated")
        assert "classification" in limitations, (
            "the card must record WHY the external set cannot validate regression")


class TestProjectionPreservesTheCorrectedProvenance:

    def test_sanitised_card_is_complete(self, described):
        from np_core.api import schemas

        out = schemas.sanitize_model_card(described, target_ids=("TGT_DRD2_HUMAN",))
        assert out["projection_status"] == "complete", out.get("omitted_fields")

    def test_sanitised_card_keeps_the_split_agnostic_calibration_method(self, described):
        from np_core.api import schemas

        out = schemas.sanitize_model_card(described, target_ids=("TGT_DRD2_HUMAN",))
        method = out["card"]["calibration_method"].lower()
        assert "structure-disjoint" not in method, (
            "the projection reintroduced a structure-disjoint calibration claim")

    def test_sanitised_card_keeps_the_serving_partition(self, described):
        from np_core.api import schemas

        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        out = schemas.sanitize_model_card(described, target_ids=("TGT_DRD2_HUMAN",))
        partition = out["served"]["calibration"]["calibration_partition"]
        tm = AffinityRegressor.load(ARTIFACT).models["TGT_DRD2_HUMAN"]
        assert tm.serving_split in partition


class TestServingSplitChangeWouldNotSilentlyKeepTheOldClaim:
    """If serving were switched, the public metadata must follow it rather than keep a fixed claim."""

    def test_swapping_serving_split_changes_the_reported_partition(self, monkeypatch):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        reg = AffinityRegressor.load(ARTIFACT)
        tm = reg.models["TGT_DRD2_HUMAN"]

        original = tm.serving_split
        try:
            tm.serving_split = "structure_disjoint"
            partition = reg.describe()["served"]["calibration"]["calibration_partition"]
            assert "structure_disjoint" in partition, (
                "the served block kept the old split after serving was changed: it is not reading "
                "serving_split")
        finally:
            tm.serving_split = original

    def test_card_method_stays_split_agnostic_under_both_settings(self):
        """The card must not need editing when serving changes - that is why it names no split."""
        from np_core.models.affinity import AffinityRegressor

        method = AffinityRegressor.card.calibration_method.lower()
        assert "structure-disjoint" not in method
        assert "scaffold-disjoint" not in method

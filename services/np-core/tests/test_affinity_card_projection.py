"""Pin the card projection: it must stay `complete`, and the reason must not leak a path.

Two defects this phase cost real time and would have shipped silently:

1. `served` keys outside `SERVED_PUBLIC_FIELDS` were quarantined, so the whole block vanished and the card
   reported `partial`. Three attempts were needed because the boundary bites at three levels (top-level
   keys, nested `calibration` keys, and nested values that look like paths).
2. The unavailable-reason string contained `scripts/train_drd2_affinity_regressor.py`; the disclosure
   guard rejects a `/` in a public reason.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

ARTIFACT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"


def _require_artifact():
    if not ARTIFACT.exists():
        pytest.skip("regression artifact not trained in this checkout")


class TestModelCardProjectsComplete:

    def test_regression_card_is_complete_not_partial(self):
        _require_artifact()
        from np_core.api import schemas
        from np_core.models.affinity import AffinityRegressor

        reg = AffinityRegressor.load(ARTIFACT)
        out = schemas.sanitize_model_card(reg.describe(), target_ids=("TGT_DRD2_HUMAN",))
        assert out["projection_status"] == "complete", (
            f"the regression card is {out['projection_status']}; omitted={out.get('omitted_fields')}. "
            f"`served` has a fixed declared field set - an extra key quarantines the whole block")

    def test_served_block_publishes_a_basename_not_a_path(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        served = AffinityRegressor.load(ARTIFACT).describe()["served"]
        assert served["artifact"] is not None
        assert "/" not in served["artifact"] and "\\" not in served["artifact"], (
            "the artifact field carries a filesystem path; the release boundary quarantines those")

    def test_served_declares_its_scope(self):
        _require_artifact()
        from np_core.models.affinity import AffinityRegressor

        served = AffinityRegressor.load(ARTIFACT).describe()["served"]
        assert "DRD2" in served["status"]
        assert served["n_target_models"] == 1
        cal = served["calibration"]
        assert "conformal" in cal["calibration_method"]
        assert "MEASURED" in cal["calibration_validation_status"]


class TestUnavailableReasonIsSanitised:

    def test_missing_artifact_reason_has_no_path(self, monkeypatch):
        from np_core.api import runtime as rt_mod

        monkeypatch.setattr(rt_mod, "MODELS_DIR", Path("/nonexistent-dir"))
        rt = rt_mod.Runtime()
        rt._load_models()
        entry = rt.model_status["drd2_ki_regressor"]
        assert entry["loaded"] is False
        assert "/" not in entry["reason"] and "\\" not in entry["reason"], (
            f"the unavailable reason leaks a path: {entry['reason']!r}")

    def test_regressor_is_listed_among_models(self):
        _require_artifact()
        from np_core.api import runtime as rt_mod

        rt_mod.RUNTIME = rt_mod.Runtime()
        rt = rt_mod.get_runtime()
        assert "drd2_ki_regressor" in rt.ready()["models"]

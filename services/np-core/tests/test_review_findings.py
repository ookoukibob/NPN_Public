"""Regression tests for the P0/P1 findings of the Phase 3.1 independent engineering review.

Each test here corresponds to a defect that the reviewer **proved** and that the suite did not
catch. They are written so the defect, if reintroduced, fails a test rather than reaching a
user — which is the failure mode the review identified: every `execution_failure` test built
its `Prediction` by hand, so nothing exercised `serialize_failure` through the real path.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
from np_core.api.main import app
from np_core.models import policy
from np_core.models.base import Prediction
from np_core.models.policy import serialize


class _Boom:
    """An adapter that raises on predict — the F1 scenario."""

    card = type("C", (), {"model_id": "boom_model", "version": "0.0.1"})()

    def is_available(self):
        return True, ""

    def supported_targets(self):
        return ["TGT_HTR2A_HUMAN"]

    def predict(self, smiles, target_ids):
        raise RuntimeError("booster exploded")

    def describe(self):
        return {
            "card": {"model_id": "boom_model"},
            "available": True,
            "unavailable_reason": None,
            "supported_targets": [],
        }


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# F1 (P0) — serialize_failure must not raise, and must reach the routes
# ---------------------------------------------------------------------------


def test_serialize_failure_does_not_raise():
    """The defect: `Prediction` has no `execution_error` field.

    Passing it as a constructor keyword raised `TypeError` inside `_predictions_for`'s own
    `except` handler, so the guard against a broken adapter became the thing that took the
    request down.

    Phase 3.3.1 review closure: the public record no longer carries the raw exception message.
    It carries the exception class and a stable code; the message goes to the internal log.
    """
    record = policy.serialize_failure(model_id="m", error=RuntimeError("boom"))
    assert record["abstention"]["abstained"] is True
    assert record["abstention"]["reason"] == "execution_failure"
    assert record["available"] is False
    # The class is safe and useful; the message is not published.
    assert record["error_type"] == "RuntimeError"
    assert "boom" not in record["error"]
    assert record["error"] == "the model raised while computing this prediction"


def test_serialize_failure_accepts_a_string_error():
    record = policy.serialize_failure(model_id="m", error="something broke")
    assert record["abstention"]["reason"] == "execution_failure"


def test_adapter_crash_returns_200_not_500(client):
    """End-to-end: the failure must be a record in a 200 response, not a server error."""
    rt = api_main.get_runtime()
    rt.models["boom_model"] = _Boom()
    try:
        for route in ("/api/predict", "/api/profile"):
            r = client.post(
                route,
                json={
                    "structure": "c1ccc2[nH]ccc2c1",
                    "targets": ["TGT_HTR2A_HUMAN"],
                    "max_targets": 1,
                },
            )
            assert r.status_code == 200, f"{route} returned {r.status_code}: {r.text[:200]}"
        r = client.post(
            "/api/report",
            json={
                "structure": "c1ccc2[nH]ccc2c1",
                "targets": ["TGT_HTR2A_HUMAN"],
                "max_targets": 1,
            },
        )
        assert r.status_code == 200
    finally:
        rt.models.pop("boom_model", None)


def test_execution_failure_is_distinguishable_from_unsupported_target(client):
    """The distinction the policy exists to make, checked through the real route."""
    rt = api_main.get_runtime()
    rt.models["boom_model"] = _Boom()
    try:
        r = client.post(
            "/api/predict",
            json={
                "structure": "c1ccc2[nH]ccc2c1",
                "targets": ["TGT_HTR2A_HUMAN"],
                "max_targets": 1,
            },
        )
        used = r.json()["models_used"]
        boom = next((u for u in used if u["model_id"] == "boom_model"), None)
        assert boom is not None, "the failing adapter vanished from models_used"
        assert boom["abstention"]["reason"] == "execution_failure"
        assert boom["failure_kind"] == "adapter_exception"
        # and it is not reported as ordinary missing coverage
        assert boom["abstention"]["reason"] != "unsupported_target"
    finally:
        rt.models.pop("boom_model", None)


# ---------------------------------------------------------------------------
# F2 (P0) — the ensemble must not publish a function of a withheld score
# ---------------------------------------------------------------------------


def _withheld_prediction(model_id: str) -> Prediction:
    return Prediction(
        model_id=model_id,
        model_version="1",
        target_id="TGT_HTR2A_HUMAN",
        score=0.93,
        score_kind="probability",
        in_domain=False,
        domain_detail={
            "calibrated": True,
            "tier": "out_of_domain",
            "n_positives": 250,
            "thresholds": {
                "validation_status": "validated",
                "validation_protocol": "test",
                "validated_population": "test",
            },
        },
    )


def test_withheld_score_is_removed_by_the_policy():
    """Phase 3.2: the number is withheld from the normal response, retained in audit.

    The Phase 3.1 version asserted `payload["diagnostics"]["withheld_score"] == 0.93`, which
    required the value to be published — readable by any JSON client. The boundary now has two
    serialisations: `serialize` carries no withheld number anywhere, `serialize_audit` keeps it.
    """
    pred = _withheld_prediction("boosted_target_clf")
    payload = serialize(pred)
    assert payload["abstention"]["abstained"] is True
    assert payload["score"] is None
    assert "withheld_score" not in (payload.get("diagnostics") or {})

    audit = policy.serialize_audit(pred)
    assert audit["withheld_value"] == pytest.approx(0.93)
    assert audit["value_withheld"] is True


def test_ensemble_score_is_redacted_when_a_contributor_was_withheld():
    """The stacker is a published deterministic function, so its output leaks its inputs.

    An earlier version argued `ensemble_score` was "a separate quantity with its own
    abstention state" and left it published. With `coef` and the feature importances exposed
    by `/api/models`, one published `ensemble_score` recovers the withheld feature
    algebraically. Publishing a function of a withheld value publishes the value.
    """
    from np_core.models.ensemble import EnsembleContribution, EnsembleResult
    from np_core.profile.builder import TargetProfile

    ensemble = EnsembleResult(
        target_id="TGT_HTR2A_HUMAN",
        ensemble_score=0.112,
        score_kind="probability",
        uncertainty=None,
        contributions=[
            EnsembleContribution(
                model_id="boosted_target_clf",
                model_version="1",
                raw_score=0.93,
                raw_kind="probability",
                calibrated_score=0.93,
                calibrated=True,
                in_domain=False,
                weight=1.0,
                note=None,
            )
        ],
        context={},
        abstain=False,
        abstain_reason=None,
        meta_model_id="cns_ensemble",
        meta_model_version="1",
        feature_names=["m_boosted_target_clf_score", "spread"],
        feature_values={"m_boosted_target_clf_score": 0.93, "spread": 0.0},
    )


    profile = TargetProfile(
        target_id="TGT_HTR2A_HUMAN",
        gene_symbol="HTR2A",
        protein_name="5-hydroxytryptamine receptor 2A",
        family="gpcr",
        subfamily="serotonin",
        systems=["serotonergic"],
        predictions=[_withheld_prediction("boosted_target_clf")],
        ensemble=ensemble,
    )

    payload = profile.serialized_ensemble()
    assert payload is not None
    assert payload["ensemble_score"] is None, (
        "the ensemble published a deterministic function of a withheld base score"
    )
    assert "withheld_ensemble_score" not in payload, (
        "the normal response must not carry the withheld ensemble value under any key"
    )
    assert payload["ensemble_abstained_by_policy"] is True
    # ...but the audit view retains it, so the decision stays checkable
    audit = profile.serialized_ensemble_audit()
    assert audit["withheld_ensemble_score"] == pytest.approx(0.112)
    # the feature and contribution channels stay redacted too
    assert payload["feature_values"]["m_boosted_target_clf_score"] is None
    assert payload["contributions"][0]["raw_score"] is None


def test_ensemble_score_survives_when_nothing_was_withheld():
    """Redaction must be conditional, or it destroys the ensemble's legitimate output."""
    from np_core.models.ensemble import EnsembleContribution, EnsembleResult
    from np_core.profile.builder import TargetProfile

    presented = Prediction(
        model_id="boosted_target_clf",
        model_version="1",
        target_id="TGT_HTR2A_HUMAN",
        score=0.5,
        score_kind="probability",
        in_domain=True,
        domain_detail={"calibrated": True, "tier": "in_domain", "n_positives": 250},
    )
    ensemble = EnsembleResult(
        target_id="TGT_HTR2A_HUMAN",
        ensemble_score=0.42,
        score_kind="probability",
        uncertainty=None,
        contributions=[
            EnsembleContribution(
                model_id="boosted_target_clf",
                model_version="1",
                raw_score=0.5,
                raw_kind="probability",
                calibrated_score=0.5,
                calibrated=True,
                in_domain=True,
                weight=1.0,
                note=None,
            )
        ],
        context={},
        abstain=False,
        abstain_reason=None,
        meta_model_id="cns_ensemble",
        meta_model_version="1",
        feature_names=["m_boosted_target_clf_score", "spread"],
        feature_values={"m_boosted_target_clf_score": 0.93, "spread": 0.0},
    )


    profile = TargetProfile(
        target_id="TGT_HTR2A_HUMAN",
        gene_symbol="HTR2A",
        protein_name="5-hydroxytryptamine receptor 2A",
        family="gpcr",
        subfamily="serotonin",
        systems=["serotonergic"],
        predictions=[presented],
        ensemble=ensemble,
    )
    payload = profile.serialized_ensemble()
    assert payload["ensemble_score"] == pytest.approx(0.42)
    assert payload.get("withheld_ensemble_score") is None


# ---------------------------------------------------------------------------
# F7 (P1) — /api/reliability must report the artifact's status, not a literal
# ---------------------------------------------------------------------------


def test_reliability_reports_the_artifact_validation_status(client):
    body = client.get("/api/reliability").json()
    for model_id, status in body["applicability_domain"].items():
        if not status.get("attached"):
            continue
        assert status["validation_status"] in {
            "validated",
            "provisional",
            "unvalidated",
            "unknown",
        }, f"{model_id} reports a free-text status: {status['validation_status']!r}"
        # and it must agree with the thresholds block in the same payload
        assert status["validation_status"] == status["thresholds"]["validation_status"]


# ---------------------------------------------------------------------------
# F12 (P2) — `in_domain` must not be silently ignored by the policy
# ---------------------------------------------------------------------------


def test_policy_keys_on_tier_not_on_the_in_domain_boolean():
    """`in_domain` alone carries no decision — the tier does, and it carries the status.

    This is pinned because `sea_lite` can emit `in_domain=False` with **no** tier when no
    domain is attached. If the policy keyed on the boolean, that would abstain on an
    unvalidated signal; if it ignored both, the tier-less case would warn silently. The
    documented contract is: the tier and its validation status decide.
    """
    base = dict(
        model_id="m", model_version="1", target_id="T",
        score=0.5, score_kind="probability",
    )
    decisions = set()
    for in_domain in (True, False, None):
        d = policy.decide(
            Prediction(**base, in_domain=in_domain,
                       domain_detail={"calibrated": True})
        )
        decisions.add((d.abstained, d.reason))
    assert decisions == {(False, None)}, (
        "in_domain alone changed the decision; the tier must be what decides"
    )

"""Regression tests for the second batch of review findings (F8-F11).

Each pins a defect the independent engineering review proved and the suite did not catch.
"""

from __future__ import annotations

import pytest

import np_core.api.main as api_main
from np_core.models import policy
from np_core.models.base import Prediction


def _presented(**overrides):
    base = dict(
        model_id="m",
        model_version="1",
        target_id="TGT_HTR2A_HUMAN",
        score=0.5,
        score_kind="probability",
        in_domain=True,
        domain_detail={
            "calibrated": True,
            "tier": "in_domain",
            "n_positives": 250,
            "validation_metrics": {"ece_raw": 0.12},
            "signals": {"max_similarity": 0.71},
        },
        diagnostics={"nearest": {"sim": 0.9}},
    )
    base.update(overrides)
    return Prediction(**base)


# ---------------------------------------------------------------------------
# F10 — serialize must deep-copy, not shallow-copy
# ---------------------------------------------------------------------------


def test_serialize_does_not_let_callers_mutate_the_input():
    """A shallow copy meant nested dict mutation wrote through to the source Prediction."""
    pred = _presented()
    payload = policy.serialize(pred)

    payload["diagnostics"]["nearest"]["sim"] = 0.0
    payload["domain_detail"]["validation_metrics"]["ece_raw"] = 0.0

    assert pred.diagnostics["nearest"]["sim"] == pytest.approx(0.9), (
        "mutating the response mutated the source prediction's nested diagnostics"
    )
    assert pred.domain_detail["validation_metrics"]["ece_raw"] == pytest.approx(0.12)


def test_serialize_is_idempotent_for_a_withheld_prediction():
    pred = _presented(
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
    first = policy.serialize(pred)
    second = policy.serialize(pred)
    assert first["score"] is None and second["score"] is None
    # Phase 3.2: neither serialisation publishes the withheld number; idempotence is now
    # "the audit value is stable and the normal response stays clean", not "both repeat it".
    assert "withheld_score" not in first["diagnostics"]
    assert "withheld_score" not in second["diagnostics"]
    assert first["diagnostics"] is not second["diagnostics"]
    a1 = policy.serialize_audit(pred)
    a2 = policy.serialize_audit(pred)
    assert a1["withheld_value"] == a2["withheld_value"] == pytest.approx(0.5)
    # and the input is untouched
    assert pred.score == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# F11 — a presented prediction must not carry a stale withheld value
# ---------------------------------------------------------------------------


def test_presented_prediction_does_not_inherit_a_stale_withheld_score():
    pred = _presented(diagnostics={"nearest": {"sim": 0.9}, "withheld_score": 0.999})
    payload = policy.serialize(pred)
    assert payload["abstention"]["abstained"] is False
    assert payload["score"] == pytest.approx(0.5)
    assert "withheld_score" not in payload["diagnostics"], (
        "a stale withheld value survived on a presented prediction"
    )


# ---------------------------------------------------------------------------
# F9 — `_max_sim` must distinguish "not measured" from a measured zero
# ---------------------------------------------------------------------------


def test_max_sim_returns_none_when_nothing_was_measured():
    pred = _presented(domain_detail={"calibrated": True, "tier": "in_domain"})
    assert api_main._max_sim({"m": pred}) is None, (
        "no measurement must not be reported as 0.0"
    )


def test_max_sim_reads_the_nested_signals_key():
    """`boosted` writes the value under domain_detail['signals'], not at the top level."""
    pred = _presented()
    assert api_main._max_sim({"m": pred}) == pytest.approx(0.71)


def test_max_sim_preserves_a_genuine_zero():
    pred = _presented(
        domain_detail={"calibrated": True, "tier": "in_domain",
                       "signals": {"max_similarity": 0.0}}
    )
    value = api_main._max_sim({"m": pred})
    assert value == pytest.approx(0.0)
    assert value is not None, "a measured 0.0 must be distinguishable from None"


def test_max_sim_takes_the_maximum_across_models():
    a = _presented(domain_detail={"signals": {"max_similarity": 0.2}})
    b = _presented(domain_detail={"signals": {"max_similarity": 0.8}})
    assert api_main._max_sim({"a": a, "b": b}) == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# F8 — a transient adapter failure must be cleared by a later success
# ---------------------------------------------------------------------------


class _Flaky:
    """Fails once, then succeeds."""

    card = type("C", (), {"model_id": "flaky_model", "version": "1",
                          "task": "target_classification", "display_name": "flaky",
                          "computes": "x", "does_not_compute": "y"})()
    calls = 0

    def is_available(self):
        return True, ""

    def supported_targets(self):
        return ["TGT_HTR2A_HUMAN"]

    def predict(self, smiles, target_ids):
        type(self).calls += 1
        if type(self).calls == 1:
            raise RuntimeError("transient")
        return [
            _presented().to_dict() and Prediction(
                model_id="flaky_model", model_version="1",
                target_id=target_ids[0], score=0.4, score_kind="probability",
                in_domain=True, domain_detail={"calibrated": True, "tier": "in_domain"},
            )
        ]


def test_transient_failure_is_cleared_by_a_later_success():
    from fastapi.testclient import TestClient

    from np_core.api.main import app

    rt = api_main.get_runtime()
    _Flaky.calls = 0
    rt.models["flaky_model"] = _Flaky()
    try:
        with TestClient(app) as c:
            payload = {
                "structure": "c1ccc2[nH]ccc2c1",
                "targets": ["TGT_HTR2A_HUMAN"],
                "max_targets": 1,
            }
            c.post("/api/predict", json=payload)  # fails once
            assert rt.model_status.get("flaky_model", {}).get("loaded") is False
            c.post("/api/predict", json=payload)  # now succeeds
            assert "flaky_model" not in rt.model_status, (
                "a transient failure stayed sticky after a successful request; "
                "/api/health and /api/models would then disagree forever"
            )
    finally:
        rt.models.pop("flaky_model", None)
        rt.model_status.pop("flaky_model", None)

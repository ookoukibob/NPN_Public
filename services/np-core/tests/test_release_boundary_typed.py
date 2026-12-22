"""The typed public release boundary: a declared schema decides what is published.

The defect this replaces
------------------------
The old boundary was **field-name based with a reporting fallback**: `policy.serialize` removed a
withheld score from names on an allow-list (`PREDICTION_VALUE_FIELDS`, ``m_*_score``) and
`find_audit_channel_violations` merely *reported* a withheld value found in a field nobody had
listed. Measured on the pre-change code, the brief's own reproduction leaked::

    >>> serialize(p)["diagnostics"]
    {'my_score_v2': 0.4, 'experimental_ki_nM': 0.4}

The ten behaviours below are about the new rule: a public record is constructed from a declared
type (`np_core.api.schemas`), undeclared fields are quarantined at every depth, an unknown
*optional* field marks the record ``diagnostics_status: "partial"`` without suppressing it, and
an unverifiable *core* record is refused through the structured abstention mechanism. Route
tests drive a real `TestClient(app)`, because the routes are where the old design failed one
call site at a time.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from np_core.api import schemas
from np_core.api.main import app
from np_core.api.runtime import get_runtime
from np_core.models import policy
from np_core.models.base import ModelAdapter, ModelCard, Prediction

SENTINEL = 0.9876543
PUBLISHED = 0.24680
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
TARGET_WITHHELD = "TGT_HTR2B_HUMAN"
TARGET_PUBLISHED = "TGT_HTR2C_HUMAN"
THRESHOLDS = {"validation_status": "validated", "validation_protocol": "t",
              "validated_population": "t", "source": "scripts/calibrate_applicability.py"}


def prediction(target_id: str, *, score: float = SENTINEL, calibrated: bool = False,
               model_id: str = "typed_probe") -> Prediction:
    return Prediction(
        model_id=model_id, model_version="typed-1", target_id=target_id, score=score,
        score_kind="probability", available=True, in_domain=True,
        domain_detail={"n_positives": 250, "calibrated": calibrated, "tier": "in_domain",
                       "thresholds": dict(THRESHOLDS)},
    )


class TypedBoundaryAdapter(ModelAdapter):
    """A real adapter whose answers are scripted, so both release states are reachable."""

    card = ModelCard(
        model_id="typed_probe", version="typed-1", task="target_classification",
        display_name="typed release-boundary probe", family=None,
        computes="one withheld and one published prediction", does_not_compute="anything else",
        feature_set_version="test", training_dataset_id=None, training_n_rows=None,
        training_n_targets=None, calibration_method=None, uncertainty_method=None,
        applicability_method="canned", hardware="cpu", dependencies=(), license="test",
        citation=None,
    )
    script: dict[str, Prediction] = {}

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        out = []
        for tid in target_ids:
            if tid in type(self).script:
                out.append(type(self).script[tid])
            elif tid == TARGET_WITHHELD:
                out.append(prediction(tid))
            elif tid == TARGET_PUBLISHED:
                out.append(prediction(tid, score=PUBLISHED, calibrated=True))
            else:
                out.append(Prediction(model_id=self.card.model_id, model_version="typed-1",
                                      target_id=tid, score=None, score_kind="probability",
                                      available=False, in_domain=None,
                                      domain_detail={"reason": "target not covered"}))
        return out


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def isolated_sinks(tmp_path, monkeypatch):
    monkeypatch.setenv("NP_CORE_AUDIT_DIR", str(tmp_path / "audit"))
    TypedBoundaryAdapter.script = {}
    yield
    TypedBoundaryAdapter.script = {}


@pytest.fixture()
def scripted() -> Iterator[TypedBoundaryAdapter]:
    rt = get_runtime()
    saved = (dict(rt.models), dict(rt.model_status), rt.ensemble)
    adapter = TypedBoundaryAdapter()
    rt.models = {adapter.card.model_id: adapter}
    rt.model_status = {adapter.card.model_id: {"loaded": True}}
    rt.ensemble = None  # the ensemble block is covered by test_release_boundary.py
    try:
        yield adapter
    finally:
        rt.models, rt.model_status, rt.ensemble = saved


def nodes(value: Any) -> list[dict[str, Any]]:
    """Every released prediction record anywhere in a response tree."""
    if isinstance(value, dict):
        here = [value] if "abstention" in value and "release_boundary" in value else []
        return here + [hit for child in value.values() for hit in nodes(child)]
    if isinstance(value, list):
        return [hit for child in value for hit in nodes(child)]
    return []


def assert_absent(node: Any, where: str) -> None:
    text = node if isinstance(node, str) else json.dumps(node, default=str)
    assert repr(SENTINEL) not in text and f"{SENTINEL:.3f}" not in text, (
        f"{where} carries the withheld value"
    )


def predict(client, target: str, prediction_or_none=None) -> dict[str, Any]:
    if prediction_or_none is not None:
        TypedBoundaryAdapter.script = {target: prediction_or_none}
    response = client.post("/api/predict", json={"structure": CAFFEINE, "targets": [target]})
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------
# 1-3. Quarantine reaches the root, a nested object, and an element of a list
# ---------------------------------------------------------------------------


def _root_extra(pred):
    setattr(pred, "my_score_v2", SENTINEL)
    return "prediction.my_score_v2"


def _nested_extra(pred):
    pred.diagnostics = {"nearest": {"sim": 0.42, "my_score_v2": SENTINEL}}
    return "diagnostics.nearest.my_score_v2"


def _list_element_extra(pred):
    pred.diagnostics = {"per_fold": [{"fold": "0", "auc": 0.71, "my_score_v2": SENTINEL}]}
    return "diagnostics.per_fold[0].my_score_v2"


@pytest.mark.parametrize("inject", [_root_extra, _nested_extra, _list_element_extra])
def test_undeclared_field_is_quarantined_at_every_depth(inject):
    pred = prediction(TARGET_WITHHELD)
    expected_path = inject(pred)
    payload = policy.serialize(pred)

    assert "my_score_v2" not in json.dumps(payload), "an undeclared field was published"
    assert_absent(payload, "quarantined field")
    assert payload["diagnostics_status"] == schemas.DIAGNOSTICS_PARTIAL
    paths = {record.field_path for record in policy.quarantine_records(pred)}
    assert expected_path in paths, paths
    # Declared fields around the quarantined one still released intact.
    assert payload["score"] is None and payload["value_withheld"] is True
    # Declared *adapter* measurements are NOT released while the prediction is withheld — the
    # adapter is the component whose output the policy refused (a Phase 3.3 review finding).
    if inject is not _root_extra:
        assert payload["diagnostics"].get("nearest", {}).get("sim") is None


# ---------------------------------------------------------------------------
# 4. The brief's reproduction, driven through the real route
# ---------------------------------------------------------------------------


def test_my_score_v2_cannot_leak_through_the_predict_route(client, scripted):
    pred = prediction(TARGET_WITHHELD)
    # A different value for the measurement, so the sentinel scan can cover the whole response.
    pred.diagnostics = {"my_score_v2": SENTINEL, "experimental_ki_nM": 0.41}
    body = predict(client, TARGET_WITHHELD, pred)

    assert_absent(body, "/api/predict")
    node = nodes(body)[0]
    # The undeclared score is gone; the declared adapter measurement is *also* withheld, because
    # the record itself is withheld. A number an adapter reports about a prediction the policy
    # refused is not evidence — see the F1 finding in the Phase 3.3 review.
    assert node["diagnostics"] == {"experimental_ki_nM": None}
    assert node["diagnostics_status"] == "partial"
    assert node["score"] is None and node["value_withheld"] is True


# ---------------------------------------------------------------------------
# 5-6. Adapter measurements follow the record; identity always survives
# ---------------------------------------------------------------------------


def test_adapter_measurement_is_withheld_with_the_record_it_describes(client, scripted):
    """A declared measurement is released with its record — and withheld with it.

    The earlier version of this test asserted the opposite: that
    ``diagnostics.experimental_ki_nM`` is published even when the prediction is withheld, *because*
    it equalled the score. A Phase 3.3 review showed that is a leak, not a safeguard: the field is
    written by the adapter, which is the component whose output the policy just refused. Measured
    then: a withheld ``0.8765…`` reappeared at ``diagnostics.experimental_ki_nM`` and
    ``diagnostics.measured_value`` while the same record reported ``value_withheld: true``.

    Genuine experimental measurements are served from the evidence store in `/api/profile` and do
    not flow through this path, so they are unaffected by this rule.
    """
    pred = prediction(TARGET_WITHHELD)  # withheld probability == SENTINEL
    pred.diagnostics = {"experimental_ki_nM": SENTINEL, "measured_value": SENTINEL}
    node = nodes(predict(client, TARGET_WITHHELD, pred))[0]
    assert node["score"] is None
    assert node["diagnostics"]["experimental_ki_nM"] is None, (
        "an adapter-supplied number was published for a withheld record"
    )
    assert node["diagnostics"]["measured_value"] is None
    assert node["diagnostics_status"] == "partial"


def test_a_presented_record_releases_its_declared_measurements():
    """The complement: when nothing was withheld, the declared diagnostic is published at value.

    Built through `policy.serialize` rather than a route so the presented/withheld state is
    controlled by the fixture instead of by whichever target the registry happens to cover.
    """
    from np_core.models.base import Prediction

    pred = Prediction(
        model_id="m", model_version="1.0.0", target_id="TGT_HTR2A_HUMAN",
        score=0.31, score_kind="probability", in_domain=True,
        domain_detail={"tier": "in_domain"},
        diagnostics={"experimental_ki_nM": 0.41, "nearest": {"sim": 0.42}},
    )
    node = policy.serialize(pred)
    assert node["score"] == 0.31
    assert node["value_withheld"] is False
    assert node["diagnostics"]["experimental_ki_nM"] == 0.41
    assert node["diagnostics"]["nearest"]["sim"] == 0.42
    assert node["diagnostics_status"] == "complete"


@pytest.mark.parametrize("score", [1.0, 0.0, SENTINEL])
def test_identity_fields_survive_per_the_declared_schema(score, client, scripted):
    node = nodes(predict(client, TARGET_WITHHELD, prediction(TARGET_WITHHELD, score=score)))[0]
    assert node["target_id"] == TARGET_WITHHELD
    assert node["model_version"] == "typed-1"
    assert node["policy_version"]
    assert node["score"] is None


# ---------------------------------------------------------------------------
# 7-8. The two failure modes
# ---------------------------------------------------------------------------


def test_malformed_core_prediction_is_refused_not_released(client, scripted):
    """Case 2 with an identity the serving layer *can* verify.

    Phase 3.3.1 added identity validation ahead of projection, so a prediction with a blank
    `model_id` is now omitted by the serving layer (covered by
    `test_an_adapter_reporting_a_foreign_identity_is_omitted`). Case 2 must still be reachable for
    a prediction that passes identity but has invalid *semantics* — a NaN score is the case here.
    """
    malformed = prediction(TARGET_WITHHELD, score=float("nan"))
    record = policy.serialize(malformed)
    assert record["abstention"]["abstained"] is True
    assert record["failure_kind"] == "core_semantics_invalid"
    assert record["available"] is False
    assert "score" not in record and "diagnostics" not in record
    assert_absent(record, "Case-2 refusal")

    body = predict(client, TARGET_WITHHELD, malformed)
    assert_absent(body, "/api/predict with a malformed core prediction")
    record = body["predictions"]["typed_probe"][0]
    assert record["failure_kind"] == "core_semantics_invalid"
    assert record["abstention"]["abstained"] is True


def test_a_blank_identity_still_fails_at_the_serialiser():
    """Belt and braces: the projection still refuses an unverifiable identity on its own."""
    malformed = prediction(TARGET_WITHHELD, model_id="")
    record = policy.serialize(malformed)
    assert record["failure_kind"] == "core_semantics_invalid"
    assert record["available"] is False


def test_unknown_optional_diagnostic_does_not_suppress_a_valid_prediction(client, scripted):
    pred = prediction(TARGET_PUBLISHED, score=PUBLISHED, calibrated=True)
    pred.diagnostics = {"my_score_v2": 0.4, "per_fold": [{"fold": "0", "auc": 0.6,
                                                          "unexpected": 1}]}
    node = nodes(predict(client, TARGET_PUBLISHED, pred))[0]
    assert node["score"] == pytest.approx(PUBLISHED), "one unlisted diagnostic failed the record"
    assert node["abstention"]["abstained"] is False
    assert node["diagnostics_status"] == "partial"
    assert node["diagnostics"] == {"per_fold": [{"fold": "0", "auc": 0.6}]}


# ---------------------------------------------------------------------------
# 9. Every prediction-bearing route enforces the same boundary
# ---------------------------------------------------------------------------


def test_every_prediction_bearing_route_enforces_one_boundary(client, scripted):
    routes = [(path, getattr(route, "methods", set())) for route in app.routes
              if (path := getattr(route, "path", None)) and path.startswith("/api")]
    assert len(routes) >= 8, f"only discovered {len(routes)} routes"

    observed: set[str] = set()
    for path, methods in routes:
        if "POST" not in methods or "{" in path:
            continue
        response = client.post(path, json={"structure": CAFFEINE, "max_targets": 4,
                                           "targets": [TARGET_WITHHELD, TARGET_PUBLISHED]})
        assert response.status_code < 500, f"POST {path} -> {response.status_code}"
        if "application/json" not in response.headers.get("content-type", ""):
            assert_absent(response.text, f"POST {path}")  # /api/report is a kept artefact
            continue
        body = response.json()
        found = nodes(body)
        if found:
            observed.add(path)
        for node in found:
            assert node["release_boundary"]["schema_version"] == schemas.PUBLIC_SCHEMA_VERSION, (
                f"POST {path} released a prediction outside the declared schema"
            )
            assert node["diagnostics_status"] in ("complete", "partial")
            assert_absent(node, f"POST {path} prediction")
        if not found:
            # A route with no prediction must not carry an abstention block either: that would
            # be a prediction channel with an untyped envelope.
            assert "abstention" not in json.dumps(body), (
                f"POST {path} carries an abstention block but no declared prediction"
            )

    assert {"/api/predict", "/api/profile"} <= observed, (
        f"the boundary audit did not exercise the prediction routes: {observed}"
    )


# ---------------------------------------------------------------------------
# 10. Error and fallback serialisers cannot bypass the boundary
# ---------------------------------------------------------------------------


def test_error_and_fallback_serialisers_cannot_bypass_the_boundary(client, scripted):
    failure = policy.serialize_failure(model_id="broken", error=RuntimeError("exploded"),
                                       model_version="typed-1")
    assert failure["available"] is False and failure["failure_kind"] == "adapter_exception"
    assert "score" not in failure and "diagnostics" not in failure
    assert failure["abstention"]["abstained"] is True
    assert policy.find_audit_channel_violations(failure, None) == []

    error = schemas.build_error_document("TARGET_NOT_FOUND", "no target matches 'x'",
                                         {"unresolved": ["x"], "sneaky": SENTINEL})
    assert error["error"]["detail"] == {"unresolved": ["x"]}, (
        "an undeclared error detail was published"
    )
    assert_absent(error, "error envelope")
    missing = client.get("/api/targets/NOT_A_REAL_TARGET_KEY").json()
    assert missing["error"]["code"] == "TARGET_NOT_FOUND"
    assert "abstention" not in json.dumps(missing)

    class Exploding(TypedBoundaryAdapter):
        def predict(self, smiles, target_ids):
            raise RuntimeError(f"boom {SENTINEL}")

    rt = get_runtime()
    rt.models = {"exploding": Exploding()}
    try:
        body = predict(client, TARGET_WITHHELD)
    finally:
        rt.models = {"typed_probe": TypedBoundaryAdapter()}
    record = body["models_used"][0]
    assert record["failure_kind"] == "adapter_exception"
    assert "score" not in record and "diagnostics" not in record
    assert policy.find_audit_channel_violations(body, None) == []

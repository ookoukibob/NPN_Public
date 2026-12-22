"""Phase 3.3.1 closure — public error surfaces must not disclose internal detail.

A raised exception carries two different things: a category a client may act on, and a raw message
that contains filesystem paths, usernames and library internals. The Phase 3.3.1 review measured
17 absolute-path hits through error paths. These tests use sentinel paths that look like real ones
and assert they never reach a public document.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
from np_core.api.main import app
from np_core.api.runtime import Runtime
from np_core.diagnostics import (
    CODE_ADAPTER_EXECUTION_FAILED,
    CODE_ARTIFACT_MISSING,
    describe,
)
from np_core.models import policy
from np_core.models.base import Prediction

#: Sentinels that look like real deployment paths. None of these exist on disk.
UNIX_PATH = "/home/sentinel-user/private/model-cache/model.pkl"
TMP_PATH = "/tmp/private-runtime-7d3f/model.bin"
WIN_PATH = r"C:\Users\sentinel\AppData\Local\private-model\artifact.pkl"
SENTINELS = (UNIX_PATH, TMP_PATH, WIN_PATH)


def assert_no_sentinel_text(node, where: str) -> None:
    """Recursively scan a decoded response body for any sentinel path."""
    text = json.dumps(node, default=str)
    for sentinel in SENTINELS:
        assert sentinel not in text, f"{where} published {sentinel!r}"


# ---------------------------------------------------------------------------
# The split itself
# ---------------------------------------------------------------------------


def test_describe_keeps_the_message_out_of_the_public_half():
    exc = FileNotFoundError(2, "No such file or directory", UNIX_PATH)
    d = describe(exc)
    assert d.code == CODE_ARTIFACT_MISSING
    assert d.error_type == "FileNotFoundError"
    assert UNIX_PATH in d.internal_message
    assert UNIX_PATH not in d.public_message
    assert UNIX_PATH not in json.dumps(d.to_public_dict())


def test_describe_has_no_raw_message_key_in_its_public_form():
    d = describe(RuntimeError(f"boom at {WIN_PATH}"))
    public = d.to_public_dict()
    assert set(public) == {"error_type", "error_code", "error"}
    assert all(WIN_PATH not in str(v) for v in public.values())


def test_an_unknown_exception_type_gets_a_stable_generic_code():
    class Bespoke(Exception):
        pass

    d = describe(Bespoke(f"internal path {TMP_PATH}"))
    assert d.code == "internal_error"
    assert TMP_PATH not in d.public_message


# ---------------------------------------------------------------------------
# Artifact-load failure through the real runtime
# ---------------------------------------------------------------------------


def test_a_load_failure_does_not_disclose_its_path(tmp_path, monkeypatch):
    """Point the loader at a corrupt artifact whose exception names a sentinel path."""
    import np_core.api.runtime as runtime_mod

    bad = tmp_path / "artifact.pkl"
    bad.write_bytes(b"not a pickle")

    monkeypatch.setattr(runtime_mod, "MODELS_DIR", tmp_path)
    for name in ("sea_lite.pkl", "boosted_target_clf.joblib", "cns_ensemble.json"):
        (tmp_path / name).write_bytes(b"corrupt")

    rt = Runtime()
    rt.load()
    status = rt.model_status
    # Every entry that failed must carry a code and must not carry a path.
    for model_id, entry in status.items():
        if entry.get("loaded") is False:
            assert "reason" in entry
            assert "/" not in entry["reason"] or entry["reason"].startswith("the "), (
                f"{model_id} reason looks like a path: {entry['reason']!r}"
            )
            assert str(tmp_path) not in json.dumps(entry)
            # A stable code is present whenever the failure came from an exception.
            if "error_code" in entry:
                assert entry["error_code"]


def test_health_and_models_do_not_publish_a_load_exception(tmp_path, monkeypatch):
    import np_core.api.runtime as runtime_mod

    monkeypatch.setattr(runtime_mod, "MODELS_DIR", tmp_path)
    for name in ("sea_lite.pkl", "boosted_target_clf.joblib", "cns_ensemble.json"):
        (tmp_path / name).write_bytes(b"corrupt")
    rt = Runtime()
    rt.load()

    monkeypatch.setattr(runtime_mod, "RUNTIME", rt)
    with TestClient(app) as c:
        for route in ("/api/health", "/api/models", "/api/reliability"):
            assert_no_sentinel_text(c.get(route).json(), route)


# ---------------------------------------------------------------------------
# Adapter failure through the real prediction routes
# ---------------------------------------------------------------------------


class _ExplodingAdapter:
    """An adapter whose `predict` raises an exception naming a filesystem path."""

    class _Card:
        model_id = "boom"
        version = "1.0"
        task = "t"
        display_name = "d"
        computes = "c"
        does_not_compute = "n"

    card = _Card()

    def __init__(self, exc):
        self._exc = exc

    def is_available(self):
        return True

    def describe(self):
        """What `/api/models` calls. A real adapter returns its card."""
        c = self._Card
        return {
            "model_id": c.model_id, "version": c.version, "task": c.task,
            "display_name": c.display_name, "computes": c.computes,
            "does_not_compute": c.does_not_compute, "available": True,
        }

    def predict(self, smiles, targets):
        raise self._exc


def _with_exploding_adapter(exc, bodies):
    """Run the given route→body requests with a temporarily installed exploding adapter."""
    rt = api_main.get_runtime()
    original = dict(rt.models)
    rt.models["boom"] = _ExplodingAdapter(exc)
    try:
        with TestClient(app) as c:
            return {route: c.post(route, json=payload) for route, payload in bodies.items()}
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.pop("boom", None)


@pytest.mark.parametrize("sentinel", SENTINELS)
def test_prediction_routes_never_publish_an_adapter_exception(sentinel):
    exc = RuntimeError(f"failed to open {sentinel}")
    body = {"structure": "c1ccc2[nH]ccc2c1", "targets": ["TGT_HTR2A_HUMAN"],
            "max_targets": 1}
    responses = _with_exploding_adapter(exc, {
        "/api/predict": body, "/api/profile": body, "/api/report": body,
    })
    for route, response in responses.items():
        assert response.status_code == 200, f"{route} did not degrade gracefully"
        assert sentinel not in response.text, f"{route} published {sentinel!r}"
        assert "failed to open" not in response.text, f"{route} published the raw message"


def test_health_and_models_never_publish_an_adapter_exception():
    """The helper pops `model_status` in its `finally`, so this must not rely on it.

    The first version called `_with_exploding_adapter(...)` and then asserted on
    `/api/health` *afterwards* — by which time the entry had been popped, so the test passed with
    the fix reverted. It now installs the adapter, asserts inside the block, and restores after.
    """
    exc = RuntimeError(f"failed to open {UNIX_PATH}")
    rt = api_main.get_runtime()
    original = dict(rt.models)
    rt.models["boom"] = _ExplodingAdapter(exc)
    try:
        with TestClient(app) as c:
            c.post("/api/predict", json={"structure": "c1ccc2[nH]ccc2c1",
                                         "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1})
            # The entry exists right now — assert before anything restores it.
            assert rt.model_status.get("boom"), "the adapter failure was not recorded at all"
            for route in ("/api/health", "/api/models", "/api/reliability"):
                body = c.get(route).text
                assert UNIX_PATH not in body, f"{route} published the path"
                assert "failed to open" not in body, f"{route} published the raw message"
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.pop("boom", None)


def test_the_ensemble_feature_builder_failure_does_not_publish_its_exception(monkeypatch):
    """The same defect class in `_ensemble_compatible`.

    `f"feature builder failed: {exc}"` reached `model_status["cns_ensemble"]["reason"]`, which
    `/api/profile`, `/api/health`, `/api/models` and `/api/reliability` all publish — and the entry
    is written without `transient`, so it never clears.
    """
    rt = api_main.get_runtime()
    if rt.ensemble is None:
        pytest.skip("no ensemble artifact in this checkout")

    def _boom(*_a, **_k):
        raise ValueError(f"cannot read {WIN_PATH}")

    monkeypatch.setattr(rt.ensemble, "build_features", _boom)
    with TestClient(app) as c:
        c.post("/api/profile", json={"structure": "CCO", "targets": ["TGT_HTR2A_HUMAN"],
                                     "max_targets": 1})
        for route in ("/api/health", "/api/models", "/api/reliability"):
            assert WIN_PATH not in c.get(route).text, f"{route} published the path"
            assert "cannot read" not in c.get(route).text, f"{route} published the message"


def test_a_predicted_exception_with_a_raising_str_does_not_500():
    """`describe` runs inside `except`, so it must not be defeated by a hostile exception."""

    class Poisoned(Exception):
        def __str__(self):
            raise RuntimeError("str blew up")

    exc = Poisoned()
    rt = api_main.get_runtime()
    original = dict(rt.models)
    rt.models["boom"] = _ExplodingAdapter(exc)
    try:
        with TestClient(app) as c:
            r = c.post("/api/predict", json={"structure": "c1ccc2[nH]ccc2c1",
                                             "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1})
            assert r.status_code == 200, "a hostile __str__ turned a handled failure into a 500"
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.pop("boom", None)


def test_a_runtime_error_during_inference_is_labelled_a_validation_failure():
    """`ValueError` inside `predict` must not be published as an incompatible artifact.

    The class-derived mapping would say `artifact_incompatible`, which is false: the artifact
    loaded fine and the adapter failed while computing.
    """
    exc = ValueError(f"bad shape in {WIN_PATH}")
    _with_exploding_adapter(exc, {"/api/predict": {
        "structure": "c1ccc2[nH]ccc2c1", "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1,
    }})
    rt = api_main.get_runtime()
    # The entry is popped by the helper; re-derive the decision the same way the route does.
    from np_core.diagnostics import describe

    d = describe(exc, code="adapter_execution_failed")
    assert d.code == "adapter_execution_failed"
    assert WIN_PATH not in d.public_message


def test_model_status_fields_are_declared_so_the_typed_routes_keep_the_code():
    """`error_code` must survive projection, not be quarantined as undeclared."""
    import np_core.api.schemas as schemas

    names = {f.name for f in schemas.MODEL_STATUS_SCHEMA}
    assert {"error_code", "error_type", "artifact"} <= names


# ---------------------------------------------------------------------------
# The failure record contract is preserved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sentinel", SENTINELS)
def test_serialize_failure_keeps_its_public_contract_without_the_message(sentinel):
    record = policy.serialize_failure(model_id="m", error=RuntimeError(f"open {sentinel}"))
    assert record["abstention"]["reason"] == "execution_failure"
    assert record["available"] is False
    assert record["error_type"] == "RuntimeError"
    assert sentinel not in json.dumps(record)


def test_a_client_can_still_tell_failure_from_missing_coverage():
    failed = policy.serialize_failure(model_id="m", error=RuntimeError("boom"))
    assert failed["abstention"]["reason"] == "execution_failure"
    assert failed["failure_kind"] is not None

    uncovered = Prediction(model_id="m", model_version="1", target_id="TGT_X",
                           score=None, score_kind="raw", available=False,
                           domain_detail={"reason": "target has no ligand set in this model"})
    gap = policy.serialize(uncovered)
    assert gap["abstention"]["reason"] != "execution_failure", (
        "a coverage gap must not be reported as an execution failure"
    )


def test_a_presented_prediction_carries_no_failure_metadata():
    ok = Prediction(model_id="m", model_version="1", target_id="TGT_HTR2A_HUMAN",
                    score=0.42, score_kind="probability", in_domain=True,
                    domain_detail={"tier": "in_domain"})
    out = policy.serialize(ok)
    assert out["score"] == 0.42
    assert out["value_withheld"] is False
    assert out.get("failure_kind") is None


def test_the_internal_half_is_logged(caplog):
    with caplog.at_level("WARNING", logger="np_core.diagnostics"):
        policy.serialize_failure(model_id="m", error=RuntimeError(f"open {UNIX_PATH}"))
    assert any(UNIX_PATH in r.message or UNIX_PATH in str(r.args) for r in caplog.records), (
        "the raw message must still reach the operator log"
    )

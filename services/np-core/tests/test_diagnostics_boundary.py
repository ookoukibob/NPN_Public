"""Phase 3.3.2 — public diagnostics boundary.

Three channels are tested together because they overlap: a path can enter a response through
`reason`, `unavailable_reason`, `error`, `error_type`, `warnings`, `identity_violations` or a
nested status object. Testing one field is not testing the boundary.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
import np_core.api.schemas as schemas
from np_core.api.main import app
from np_core.diagnostics import (
    PUBLIC_TYPE_FALLBACK,
    SAFE_PUBLIC_TYPE_NAMES,
    describe,
)
from np_core.models import policy

UNIX = "/home/phase332-sentinel/private/model.pkl"
TMP = "/tmp/phase332-runtime-6e91/model.bin"
WIN = r"C:\Users\phase332\AppData\Local\private\artifact.pkl"
LONG = "x" * 50_000
SENTINELS = (UNIX, TMP, WIN, "phase332-sentinel")


def scan(node, where: str) -> None:
    """Recursively assert no sentinel and no raw structure survives anywhere in a document."""
    text = json.dumps(node, default=str)
    for sentinel in SENTINELS:
        assert sentinel not in text, f"{where} published {sentinel!r}"
    assert LONG not in text, f"{where} published an unbounded string"


# ---------------------------------------------------------------------------
# C — exception type disclosure
# ---------------------------------------------------------------------------


def test_allowlisted_types_pass_through():
    """Real classes pass; a *dynamically created* class with the same name must not.

    Updated in Phase 3.3.3: the earlier version of this test built its exceptions with
    `type(name, (Exception,), {})` and asserted the name came through — which is exactly the
    spoofing behaviour the identity check now refuses.
    """
    for cls in (ValueError, FileNotFoundError, RuntimeError):
        assert describe(cls("x")).error_type == cls.__name__


def test_a_known_subclass_of_an_allowlisted_type_is_not_allowlisted_by_inheritance():
    """The allowlist is on the *name*, so a subclass with its own name falls back."""
    class MyFileError(FileNotFoundError):
        pass

    assert describe(MyFileError()).error_type == PUBLIC_TYPE_FALLBACK


@pytest.mark.parametrize("bad_name", [UNIX, WIN, TMP])
def test_a_dynamic_class_named_after_a_path_cannot_reach_the_public_type(bad_name):
    Evil = type(bad_name, (Exception,), {})
    d = describe(Evil("boom"))
    assert d.error_type == PUBLIC_TYPE_FALLBACK
    assert bad_name not in d.error_type
    assert bad_name not in json.dumps(d.to_public_dict())


def test_a_class_name_with_control_characters_falls_back():
    Evil = type("bad\x01name", (Exception,), {})
    assert describe(Evil()).error_type == PUBLIC_TYPE_FALLBACK


def test_a_very_long_class_name_falls_back():
    Evil = type("A" * 5000, (Exception,), {})
    assert describe(Evil()).error_type == PUBLIC_TYPE_FALLBACK


def test_an_unknown_custom_class_gets_the_generic_type_and_code():
    class Bespoke(Exception):
        pass

    d = describe(Bespoke(f"open {UNIX}"))
    assert d.error_type == PUBLIC_TYPE_FALLBACK
    assert d.code == "internal_error"


def test_a_hostile_str_does_not_defeat_describe():
    class Poisoned(Exception):
        def __str__(self):
            raise RuntimeError("nope")

    d = describe(Poisoned())
    assert d.error_type == PUBLIC_TYPE_FALLBACK
    assert "unprintable" in d.internal_message


def test_the_real_class_name_survives_internally():
    Evil = type(UNIX, (Exception,), {})
    d = describe(Evil("boom"))
    assert UNIX in d.internal_message, "the operator lost the real exception identity"


def test_a_trusted_code_override_wins_over_the_class_mapping():
    d = describe(ValueError("bad shape"), code="adapter_execution_failed")
    assert d.code == "adapter_execution_failed"
    assert d.error_type == "ValueError"


def test_error_code_and_error_type_are_independent():
    """**§10** — the code is contextual, the type is a label, and neither implies the other."""
    d = describe(KeyError("x"))
    assert d.code == "internal_error"          # a bare KeyError names no artifact fact
    assert d.error_type == "KeyError"          # allowlisted label
    # The caller that knows the context can say more, and that override wins.
    assert describe(KeyError("x"), code="artifact_incompatible").code == "artifact_incompatible"


def test_every_allowlisted_name_is_a_real_builtin_exception():
    import builtins

    for name in SAFE_PUBLIC_TYPE_NAMES:
        obj = getattr(builtins, name, None)
        assert obj is not None and isinstance(obj, type) and issubclass(obj, BaseException), (
            f"{name} is in the allowlist but is not a builtin exception"
        )


# ---------------------------------------------------------------------------
# A — the one public status projection
# ---------------------------------------------------------------------------


def test_the_projection_drops_paths_nested_objects_and_unknown_keys():
    status = {
        "good": {"loaded": True, "artifact": "sea_lite.pkl"},
        "path_reason": {"loaded": False, "reason": f"cannot open {UNIX}"},
        "nested_reason": {"loaded": False, "reason": {"deep": WIN}},
        "unknown_key": {"loaded": True, "extra": WIN, "reason": "fine"},
        "bad_code": {"loaded": False, "error_code": "MADE_UP"},
        "bad_type": {"loaded": False, "error_type": type(WIN, (Exception,), {}).__name__},
        "bad_count": {"loaded": True, "identity_violation_count": -3},
        "bad_bool": {"loaded": "yes"},
        "long": {"loaded": False, "reason": LONG},
    }
    out = schemas.sanitize_model_status(status)
    scan(out, "sanitize_model_status")

    assert out["good"]["loaded"] is True and out["good"]["artifact"] == "sea_lite.pkl"
    assert out["path_reason"]["reason"] == "model unavailable; see operator logs"
    assert "nested_reason" in out and isinstance(out["nested_reason"]["reason"], str)
    assert "extra" not in out["unknown_key"]
    assert "error_code" not in out["bad_code"]
    assert "error_type" not in out["bad_type"]
    assert "identity_violation_count" not in out["bad_count"]
    assert "loaded" not in out["bad_bool"]
    assert "reason" not in out["long"] or len(out["long"]["reason"]) <= 200


def test_one_malformed_entry_does_not_remove_the_others():
    out = schemas.sanitize_model_status({
        "bad": {"loaded": "not-a-bool", "reason": {"x": UNIX}},
        "fine": {"loaded": True},
    })
    assert out["fine"] == {"loaded": True}


def test_identity_violations_publish_no_adapter_supplied_values():
    out = schemas.sanitize_model_status({
        "m": {
            "loaded": False,
            "identity_violations": [
                {"field": "model_id", "reason": "identity_model_id_mismatch",
                 "reported": UNIX, "authoritative": "m"},
                {"field": WIN, "reason": "identity_model_id_mismatch"},
                {"field": "target_id", "reason": "invented_reason"},
                {"field": "target_id", "reason": "duplicate_model_target_prediction",
                 "reported": {"nested": LONG}},
            ],
            "identity_violation_count": 4,
        }
    })
    violations = out["m"]["identity_violations"]
    assert len(violations) == 2, violations
    for v in violations:
        assert set(v) == {"field", "reason"}
    scan(out, "identity violations")


def test_an_artifact_path_is_reduced_to_a_basename():
    out = schemas.sanitize_model_status({"m": {"loaded": True, "artifact": WIN}})
    assert "artifact" not in out["m"], "a path was published as an artifact name"


def test_a_non_mapping_status_is_refused():
    assert schemas.sanitize_model_status(None) == {}
    assert schemas.sanitize_model_status("nope") == {}


# ---------------------------------------------------------------------------
# A — every route, with an adversarial status injected
# ---------------------------------------------------------------------------


def _poison(rt):
    rt.model_status["zz_poison"] = {
        "loaded": False,
        "reason": f"cannot open {UNIX}",
        "error_code": "MADE_UP_CODE",
        "error_type": type(WIN, (Exception,), {}).__name__,
        "artifact": TMP,
        "identity_violation_count": 99999,
        "identity_violations": [{"field": "model_id", "reported": WIN,
                                 "reason": "identity_model_id_mismatch"}],
        "unknown_key": {"nested": UNIX},
    }
    rt.model_status["cns_ensemble"] = {
        "loaded": False, "reason": f"feature builder failed: {WIN}",
    }


def test_every_status_route_projects_the_injected_status():
    rt = api_main.get_runtime()
    before = dict(rt.model_status)
    _poison(rt)
    try:
        with TestClient(app) as c:
            bodies = {}
            for route in ("/api/health", "/api/models", "/api/reliability", "/api/datasets"):
                bodies[route] = c.get(route).json()
            bodies["/api/predict"] = c.post("/api/predict", json={
                "structure": "c1ccc2[nH]ccc2c1", "targets": ["TGT_HTR2A_HUMAN"],
                "max_targets": 1}).json()
            bodies["/api/profile"] = c.post("/api/profile", json={
                "structure": "c1ccc2[nH]ccc2c1", "targets": ["TGT_HTR2A_HUMAN"],
                "max_targets": 1}).json()
            bodies["/api/mechanism"] = c.post("/api/mechanism", json={
                "structure": "c1ccc2[nH]ccc2c1", "max_targets": 1}).json()
            report = c.post("/api/report", json={"structure": "c1ccc2[nH]ccc2c1",
                                                 "targets": ["TGT_HTR2A_HUMAN"],
                                                 "max_targets": 1}).text
        for route, body in bodies.items():
            scan(body, route)
        for sentinel in SENTINELS:
            assert sentinel not in report, f"/api/report published {sentinel!r}"
    finally:
        rt.model_status.clear()
        rt.model_status.update(before)


def test_safe_status_survives_the_projection():
    """Sanitising must not erase legitimate operational information."""
    rt = api_main.get_runtime()
    before = dict(rt.model_status)
    rt.model_status["zz_ok"] = {"loaded": True, "artifact": "sea_lite.pkl"}
    rt.model_status["zz_ok_fail"] = {"loaded": False,
                                     "error_code": "artifact_missing",
                                     "error_type": "FileNotFoundError",
                                     "reason": "the model artifact is not present on this deployment"}
    try:
        with TestClient(app) as c:
            body = c.get("/api/health").json()
        models = (body.get("provenance") or {}).get("models") or body.get("models") or {}
        assert models["zz_ok"]["loaded"] is True
        assert models["zz_ok"]["artifact"] == "sea_lite.pkl"
        assert models["zz_ok_fail"]["error_code"] == "artifact_missing"
        assert models["zz_ok_fail"]["error_type"] == "FileNotFoundError"
        assert models["zz_ok_fail"]["reason"].startswith("the model artifact")
    finally:
        rt.model_status.clear()
        rt.model_status.update(before)


# ---------------------------------------------------------------------------
# B — standardisation warnings
# ---------------------------------------------------------------------------


def _poison_tautomer(monkeypatch, exc):
    """Make the real RDKit tautomer enumerator raise, inside the real standardize() path.

    There is no helper to patch: the enumerator call is inline in `standardize()`. Injecting the
    class is the closest thing to a genuine failure and exercises the actual except block.
    """
    import importlib

    std = importlib.import_module("np_core.chem.standardize")

    class _Boom:
        def SetMaxTautomers(self, *_a):
            return None

        def SetMaxTransforms(self, *_a):
            return None

        def Canonicalize(self, *_a):
            raise exc

    monkeypatch.setattr(std.rdMolStandardize, "TautomerEnumerator", _Boom)


def test_a_failing_tautomer_enumerator_does_not_leak_its_message(monkeypatch):
    _poison_tautomer(monkeypatch, RuntimeError(f"cannot read {UNIX}"))
    import importlib

    std = importlib.import_module("np_core.chem.standardize")

    result = std.standardize("c1ccccc1O", compute_tautomer=True)
    payload = json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, default=str)
    assert UNIX not in payload
    assert "cannot read" not in payload


def test_the_standardize_route_does_not_leak_a_tautomer_failure(monkeypatch):
    _poison_tautomer(monkeypatch, ValueError(f"bad {WIN}"))
    with TestClient(app) as c:
        r = c.post("/api/standardize", json={"structure": "c1ccccc1O",
                                             "compute_tautomer": True})
        assert r.status_code == 200
        scan(r.json(), "/api/standardize")


def test_a_failed_tautomer_path_still_returns_the_primary_structure(monkeypatch):
    """The fallback must stay useful: the canonical structure is the product."""
    _poison_tautomer(monkeypatch, RuntimeError(f"{TMP}"))
    import importlib

    std = importlib.import_module("np_core.chem.standardize")

    d = std.standardize("c1ccccc1O", compute_tautomer=True).to_dict()
    assert d.get("canonical_smiles"), "the primary structure was lost"
    assert any("tautomer enumeration unavailable" in w for w in d.get("warnings", [])), (
        "the failure must be stated, not silently treated as success"
    )


def test_logging_the_tautomer_failure_does_not_break_standardisation(monkeypatch):
    _poison_tautomer(monkeypatch, RuntimeError("x"))
    import importlib

    std = importlib.import_module("np_core.chem.standardize")
    import np_core.diagnostics as diag

    def _bad_warning(*_a, **_k):
        raise RuntimeError("logger down")

    # Break the *logger*, not the wrapper: `log_exception` is what guarantees a logging failure
    # cannot fail the request, so that is the guarantee under test.
    monkeypatch.setattr(diag.logger, "warning", _bad_warning)
    std.standardize("c1ccccc1O", compute_tautomer=True)  # must not raise


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# The failure record keeps its contract
# ---------------------------------------------------------------------------


def test_serialize_failure_still_distinguishes_categories():
    crash = policy.serialize_failure(model_id="m", error=RuntimeError("x"))
    missing = policy.serialize_failure(model_id="m", error=FileNotFoundError("x"))
    assert crash["abstention"]["reason"] == "execution_failure"
    assert missing["abstention"]["reason"] == "execution_failure"
    assert crash["error_type"] == "RuntimeError"
    assert missing["error_type"] == "FileNotFoundError"
    # Both are `execution_failure` by design — the category is the same. What distinguishes them
    # publicly is the type; the log keeps the rest.
    assert missing["error_type"] != crash["error_type"]


# ---------------------------------------------------------------------------
# Gaps the Phase 3.3.2 review found in this very file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_key", [UNIX, WIN, TMP, "bad\x01key", "k" * 5000])
def test_a_hostile_status_key_is_dropped(bad_key):
    """The key filter was load-bearing and had no test: removing it published a path as a model id."""
    out = schemas.sanitize_model_status({bad_key: {"loaded": True}})
    assert out == {}, f"{bad_key!r} was published as a model id"


def test_an_over_long_reason_is_omitted_not_truncated():
    """Omitting and truncating are different: a truncation would still publish attacker text."""
    for length, should_publish in ((199, True), (200, True), (201, False), (202, False)):
        text = "a" * length
        out = schemas.sanitize_model_status({"m": {"loaded": True, "reason": text}})
        if should_publish:
            assert out["m"].get("reason") == text, f"{length} should publish"
        else:
            assert "reason" not in out["m"], f"{length} must be omitted, not truncated"


@pytest.mark.parametrize(
    "char", ["\u202e", "\u2028", "\u0085", "\u200b", "\ufeff"]
)
def test_rendering_control_characters_are_rejected(char):
    """`ord < 32` was not "printable": bidi overrides and zero-width characters published."""
    out = schemas.sanitize_model_status({"m": {"loaded": False, "reason": f"a{char}b"}})
    assert out["m"].get("reason") == "model unavailable; see operator logs"


@pytest.mark.parametrize("name", [".", "..", "C:artifact.pkl"])
def test_a_drive_relative_or_dot_artifact_is_rejected(name):
    out = schemas.sanitize_model_status({"m": {"loaded": True, "artifact": name}})
    assert "artifact" not in out["m"]


def test_sanitize_is_total_over_a_hostile_mapping():
    """A Mapping that raises from `items()` must not turn a response into a 500."""

    class Hostile(dict):
        def items(self):
            raise RuntimeError("boom")

    assert schemas.sanitize_model_status(Hostile()) == {}


def test_the_public_key_constant_matches_what_is_published():
    """`MODEL_STATUS_PUBLIC_KEYS` documented a rule the code enforced by hand."""
    out = schemas.sanitize_model_status({
        "m": {"loaded": True, "reason": "ok", "transient": False, "artifact": "a.pkl",
              "error_code": "internal_error", "error_type": "Exception",
              "identity_violation_count": 1, "something_else": "x"},
    })
    assert set(out["m"]) <= set(schemas.MODEL_STATUS_PUBLIC_KEYS)


# ---------------------------------------------------------------------------
# The model-card block is adapter/artifact-supplied too
# ---------------------------------------------------------------------------


def test_an_artifact_card_path_is_not_published():
    """`describe()` publishes the artifact's stored card and the adapter's own reason."""
    card = {
        "card": {"model_id": "m", "computes": f"trained from {WIN}"},
        "available": False,
        "unavailable_reason": f"weights missing at {UNIX}",
        "supported_targets": ["TGT_HTR2A_HUMAN"],
    }
    safe = schemas.sanitize_model_card(card)
    scan(safe, "sanitize_model_card")
    assert safe["card"]["model_id"] == "m"
    # A field whose value fails its own validation is omitted, not published as None: the field
    # schema decides what the document contains.
    assert "computes" not in safe["card"]
    assert "unavailable_reason" not in safe
    assert safe["supported_targets"] == ["TGT_HTR2A_HUMAN"]


def test_the_models_route_projects_the_card_block():
    rt = api_main.get_runtime()
    if not rt.models:
        pytest.skip("no adapters loaded")
    mid = next(iter(rt.models))
    adapter = rt.models[mid]
    original = adapter.is_available
    adapter.is_available = lambda: (False, f"weights missing at {WIN}")
    try:
        with TestClient(app) as c:
            scan(c.get("/api/models").json(), "/api/models")
    finally:
        adapter.is_available = original


def test_ensemble_base_models_are_projected():
    rt = api_main.get_runtime()
    if rt.ensemble is None:
        pytest.skip("no ensemble artifact")
    original = list(rt.ensemble.model_ids)
    rt.ensemble.model_ids.append(WIN)
    try:
        with TestClient(app) as c:
            body = c.get("/api/models").json()
        scan(body, "/api/models base_models")
        assert WIN not in json.dumps(body)
    finally:
        rt.ensemble.model_ids[:] = original


def test_the_models_route_calls_the_card_projection(monkeypatch):
    """A spy, because the behavioural test alone did not catch removal of the projection.

    Verified: deleting `sanitize_model_card` from `list_models` left every other assertion in this
    file green. The route must be shown to *use* the boundary, not merely to produce output that
    happens to look clean.
    """
    calls: list[object] = []
    real = schemas.sanitize_model_card

    def _spy(card, **kwargs):
        calls.append(card)
        return real(card, **kwargs)

    monkeypatch.setattr(schemas, "sanitize_model_card", _spy)
    with TestClient(app) as c:
        c.get("/api/models")
    assert calls, "/api/models did not call the card projection"

"""Phase 3.3.4 — projection semantics and prediction integrity.

The theme of this phase is that *missing*, *rejected*, *unverified* and *complete* must be
different states. Every assertion below is about which state the API actually reports, through a
real route wherever a route exists.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
import np_core.api.schemas as schemas
from np_core.api.main import app
from np_core.diagnostics import describe
from np_core.models.base import Prediction

UNIX = "/home/phase334-sentinel/private/model.pkl"
WIN = r"C:\Users\phase334\AppData\Local\private\artifact.pkl"
TARGET = "TGT_HTR2A_HUMAN"


@pytest.fixture(autouse=True)
def _restore_runtime():
    """Snapshot the runtime around every test in this file.

    Several tests here install a deliberately broken adapter. _predictions_for writes
    model_status[model_id] with loaded: True and no rtifact, and a leftover entry breaks an
    unrelated assertion in another file. Restoring a snapshot — rather than popping the key each
    test added — makes that impossible regardless of which test leaks.
    """
    rt = api_main.get_runtime()
    models = dict(rt.models)
    status = dict(rt.model_status)
    try:
        yield
    finally:
        rt.models.clear()
        rt.models.update(models)
        rt.model_status.clear()
        rt.model_status.update(status)


# ===========================================================================
# §3 Licence — a mention is not a grant
# ===========================================================================


@pytest.mark.parametrize(
    "notice,expected",
    [
        ("CC BY 4.0", "permitted"),
        ("CC BY-SA 3.0 Unported", "permitted"),
        ("CC-BY-4.0", "permitted"),
        ("CC0-1.0", "permitted"),
        ("MIT", "permitted"),
        ("Apache-2.0", "permitted"),
        # A denial that names a licence must not be read as that licence.
        ("not licensed under CC BY 4.0", "not_permitted"),
        ("no right to redistribute under CC BY", "not_permitted"),
        ("CC BY 4.0, but redistribution is prohibited", "not_permitted"),
        ("CC BY 4.0, but redistribution is not permitted", "not_permitted"),
        # Permission required means the right is conditional on asking, not that it does not
        # exist. Distinguished from an outright denial.
        ("permission required before redistribution", "conditional"),
        ("prior written consent required", "conditional"),
        ("NO ESTABLISHED RIGHT TO REDISTRIBUTE", "not_permitted"),
        ("All rights reserved", "not_permitted"),
        # **§3.2** — conditional, not forbidden. See the note in `_redistribution_status`.
        ("CC BY-NC 4.0", "conditional"),
        # Words that merely contain a licence name.
        ("please submit the MIT report", "unknown"),
        ("admit that the license is unknown", "unknown"),
        ("commit to asking for permission", "unknown"),
        ("", "unknown"),
        ("SomeCustomLicense-9.9", "unknown"),
        # A licence name that is recognised by nobody, named without any denial language. The
        # loose `"cc by" in text` rule reported this as permission to redistribute.
        ("CC BY 3.0", "unknown"),
        ("licensed under CC BY 2.5", "unknown"),
        ("see the CC BY page for details", "unknown"),
        (f"see {UNIX}", "unknown"),
    ],
)
def test_licence_state(notice, expected):
    assert schemas._redistribution_status({"licence": notice}) == expected


def test_the_external_validation_rights_statement_is_preserved():
    """The real dataset states NO ESTABLISHED RIGHT TO REDISTRIBUTE. That may not be softened."""
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    external = (body.get("manifests") or {}).get("external_pdsp_ki")
    if external is None:
        pytest.skip("external validation manifest not present")
    assert external["redistribution_status"] == "not_permitted"
    assert "NO ESTABLISHED RIGHT" in (external.get("licence") or "").upper()


# ===========================================================================
# §4 Calibration completeness
# ===========================================================================


def _cal(**kw):
    return schemas.sanitize_calibration(kw, target_ids=[TARGET])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"per_target": None},
        {"per_target": ["a"]},
        {"per_target": "x"},
        {"per_target": 5},
        {"per_target": {}},
    ],
)
def test_absent_or_malformed_per_target_is_unavailable(payload):
    """"We found no bad records" is not "we proved the data complete"."""
    out = schemas.sanitize_calibration(payload, target_ids=[TARGET])
    assert out["per_target_status"] == "unavailable", payload


def test_a_complete_mapping_is_complete():
    out = _cal(per_target={TARGET: {"n": 5, "roc_auc": 0.8, "calibration_slope": 0.9}})
    assert out["per_target_status"] == "complete"
    assert out["per_target_identity_verified"] is True


def test_bad_keys_make_it_partial():
    out = _cal(per_target={TARGET: {"n": 5}, "BAD KEY": {"n": 1}})
    assert out["per_target_status"] == "partial"
    assert TARGET in out["per_target_summary"]
    assert "BAD KEY" not in out["per_target_summary"]


def test_a_declared_n_targets_mismatch_is_partial():
    out = _cal(per_target={TARGET: {"n": 5}}, n_targets=99)
    assert out["per_target_status"] == "partial"
    assert out["per_target_count_consistent"] is False


def test_a_matching_n_targets_is_complete():
    out = _cal(per_target={TARGET: {"n": 5}}, n_targets=1)
    assert out["per_target_status"] == "complete"
    assert out["per_target_count_consistent"] is True


def test_without_a_trusted_registry_the_state_fails_closed():
    """§4.3 — an empty id set used to fall through to a regex-only check."""
    for ids in ((), []):
        out = schemas.sanitize_calibration({TARGET: 0} and {"per_target": {TARGET: {"n": 1}}},
                                           target_ids=ids)
        assert out["per_target_status"] == "unavailable"
        assert out["per_target_identity_verified"] is False
        assert out["per_target_summary"] == {}


def test_iteration_failure_is_partial_or_unavailable():
    class Bad(dict):
        def items(self):
            yield (TARGET, {"n": 1})
            raise RuntimeError(f"boom {UNIX}")

    out = schemas.sanitize_calibration({"per_target": Bad()}, target_ids=[TARGET])
    assert out["per_target_status"] in ("partial", "unavailable")


def test_a_truncated_per_target_is_partial():
    big = {f"TGT_X{i}": {"n": 1} for i in range(schemas.MAX_PUBLIC_TREE_ITEMS + 20)}
    out = schemas.sanitize_calibration({"per_target": big}, target_ids=list(big))
    assert out["per_target_status"] == "partial"


def test_the_reliability_route_reports_the_real_calibration_state():
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    calibration = body.get("calibration")
    assert calibration, "calibration metadata disappeared"
    assert calibration["per_target_status"] == "complete"
    assert calibration["per_target_count_consistent"] is True
    assert calibration["per_target_summary"]


def test_the_reliability_route_marks_a_poisoned_calibration(monkeypatch):
    import tempfile
    from pathlib import Path

    import np_core.api.runtime as runtime_mod

    poisoned = {"per_target": {UNIX: {"n": 1}}, "n_targets": 2}
    with tempfile.TemporaryDirectory() as tmp:
        bench = Path(tmp) / "benchmarks"
        bench.mkdir(parents=True)
        (bench / "calibration_analysis.json").write_text(json.dumps(poisoned), encoding="utf-8")
        monkeypatch.setattr(runtime_mod, "DATA", Path(tmp))
        with TestClient(app) as c:
            body = c.get("/api/reliability").json()
    calibration = body["calibration"]
    assert calibration["per_target_status"] == "partial"
    assert UNIX not in json.dumps(body)


# ===========================================================================
# §5.1 ModelCard completeness
# ===========================================================================


#: A card that satisfies the **real** `ModelCard` contract: every field the dataclass declares
#: without a default and without `Optional`. Phase 3.3.4.1 widened the required set from three
#: fields to these nine, so this fixture has to carry them or it is testing a fiction.
_REQUIRED_CARD = {
    "model_id": "m",
    "version": "1",
    "task": "t",
    "display_name": "d",
    "computes": "c",
    "does_not_compute": "agonism/antagonism",
    "feature_set_version": "v",
    "hardware": "cpu",
    "license": "MIT",
}


def _card(**over):
    base = {
        "available": True,
        "supported_targets": [TARGET],
        "card": {**_REQUIRED_CARD, "known_limitations": ["2D only"]},
    }
    base.update(over)
    return base


def test_the_required_set_matches_the_real_dataclass():
    """The contract must come from `ModelCard`, not from a list somebody typed."""
    import dataclasses
    import typing

    from np_core.models.base import ModelCard

    required = set()
    for f in dataclasses.fields(ModelCard):
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
            continue
        allows_none = type(None) in typing.get_args(f.type) or "None" in str(f.type)
        if not allows_none:
            required.add(f.name)
    # dependencies / known_limitations have defaults, so they are not required to be present;
    # they are declared non-Optional, so if present they may not be null.
    required -= set(schemas.MODEL_CARD_NON_NULLABLE_WITH_DEFAULT)
    assert required == set(schemas.MODEL_CARD_REQUIRED_FIELDS), (
        f"drifted: extra={set(schemas.MODEL_CARD_REQUIRED_FIELDS) - required} "
        f"missing={required - set(schemas.MODEL_CARD_REQUIRED_FIELDS)}"
    )


def test_a_deleted_honesty_field_makes_the_card_partial():
    """`does_not_compute` states what the model refuses to claim. Losing it silently is not OK."""
    for field in ("does_not_compute", "computes", "display_name", "license", "hardware",
                  "feature_set_version"):
        card = _card()
        card["card"] = {k: v for k, v in card["card"].items() if k != field}
        out = schemas.sanitize_model_card(card, target_ids=[TARGET])
        assert out["projection_status"] == "partial", f"{field} could vanish silently"
        assert f"card.{field}" in out["omitted_fields"]


def test_a_card_field_gained_later_is_reported_not_swallowed():
    """D1 — a field the dataclass grows is neither published nor reported by the field loop."""
    card = _card()
    card["card"] = {**card["card"], "validation_scope": "trained on 40 CNS targets"}
    out = schemas.sanitize_model_card(card, target_ids=[TARGET])
    assert out["projection_status"] == "partial"
    assert "card.*" in out["omitted_fields"]
    assert "validation_scope" in out["card_undeclared_fields"]
    assert "validation_scope" not in out["card"]


def test_a_clean_card_is_complete():
    out = schemas.sanitize_model_card(_card(), target_ids=[TARGET])
    assert out["projection_status"] == "complete"
    assert "omitted_fields" not in out


def test_a_missing_required_field_is_partial():
    out = schemas.sanitize_model_card(_card(card={"version": "1", "task": "t"}),
                                      target_ids=[TARGET])
    assert out["projection_status"] == "partial"
    assert "card.model_id" in out["omitted_fields"]


def test_a_nullable_field_set_to_null_is_not_an_omission():
    card = _card()
    card["card"] = {**card["card"], "citation": None}
    out = schemas.sanitize_model_card(card, target_ids=[TARGET])
    assert out["projection_status"] == "complete"
    assert out["card"]["citation"] is None


def test_an_invalid_field_is_named_in_omitted_fields():
    card = _card()
    card["card"] = {**card["card"], "computes": f"built at {WIN}"}
    out = schemas.sanitize_model_card(card, target_ids=[TARGET])
    assert out["projection_status"] == "partial"
    assert "card.computes" in out["omitted_fields"]
    assert WIN not in json.dumps(out)


def test_a_target_not_in_the_registry_is_rejected_and_marked():
    """§6.1 — a well-formed id is not a real one."""
    out = schemas.sanitize_model_card(
        _card(supported_targets=[TARGET, "TGT_NOT_A_REAL_TARGET"]), target_ids=[TARGET]
    )
    assert out["supported_targets"] == [TARGET]
    assert out["projection_status"] == "partial"


def test_an_empty_target_list_stays_complete():
    """An empty list is a legitimate any-target adapter, not a gap."""
    out = schemas.sanitize_model_card(_card(supported_targets=[]), target_ids=[TARGET])
    assert out["supported_targets"] == []
    assert out["projection_status"] == "complete"


def test_without_a_registry_the_card_cannot_claim_completeness():
    out = schemas.sanitize_model_card(_card(), target_ids=())
    assert out["projection_status"] == "partial"
    assert out["supported_targets_identity_verified"] is False


def test_the_real_cards_report_complete_and_keep_their_limitations():
    with TestClient(app) as c:
        body = c.get("/api/models").json()
    for card in body["models"]:
        assert card["projection_status"] == "complete", card.get("omitted_fields")
        assert card["supported_targets_identity_verified"] is True
        assert "known_limitations" in card["card"]
        assert "does_not_compute" in card["card"]


# ===========================================================================
# §6.2/§6.3 Trusted model ids define the feature vocabulary
# ===========================================================================


def test_a_phantom_base_model_cannot_legalise_its_own_features():
    out = schemas.sanitize_ensemble_metadata(
        version="v", n_train=10, model_ids=["sea_lite", "phantom"],
        feature_importance={"m_sea_lite_score": 0.5, "m_phantom_score": 0.9},
        oof_hash="b9bea1d9cf7ade72",
    )
    assert out["base_models"] == ["sea_lite"]
    assert out["base_models_status"] == "partial"
    assert "m_phantom_score" not in out["feature_importance"]
    assert out["feature_importance_status"] != "complete"


def test_the_real_ensemble_reports_complete():
    with TestClient(app) as c:
        body = c.get("/api/models").json()
    ensemble = body["ensemble"]
    assert ensemble["base_models_status"] == "complete"
    assert ensemble["feature_importance_status"] == "complete"
    assert set(ensemble["base_models"]) <= schemas.TRUSTED_MODEL_IDS


# ===========================================================================
# §7 Dataset scientific fields
# ===========================================================================


def test_the_training_manifest_keeps_its_distributions():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    manifest = body["manifest"]
    assert manifest["per_endpoint"], "per_endpoint disappeared"
    assert manifest["per_family"], "per_family disappeared"
    assert manifest["per_mechanism"], "per_mechanism disappeared"
    assert set(manifest["per_endpoint"]) <= schemas.ENDPOINT_VOCABULARY
    assert set(manifest["per_family"]) <= schemas.FAMILY_VOCABULARY
    assert set(manifest["per_mechanism"]) <= schemas.MECHANISM_VOCABULARY


def test_the_external_manifest_keeps_its_independence_note():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    external = (body.get("manifests") or {}).get("external_pdsp_ki")
    if external is None:
        pytest.skip("external validation manifest not present")
    note = external.get("independence_note") or ""
    assert "independent screening programme" in note, "the independence claim was dropped"


def test_a_poisoned_distribution_is_rejected_not_zeroed():
    out = schemas.sanitize_dataset_manifest({
        "dataset_id": "d",
        "per_endpoint": {"ki": 10, "not_an_endpoint": 5, "ic50": True},
        "per_family": {"gpcr": 3, "invented_family": 1},
    })
    assert out["per_endpoint"] == {"ki": 10}
    assert out["per_family"] == {"gpcr": 3}
    assert out["projection_status"] == "partial"


def test_the_real_manifests_report_complete():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    assert body["manifest"]["projection_status"] == "complete"
    for key, manifest in (body.get("manifests") or {}).items():
        assert manifest["projection_status"] == "complete", manifest.get("omitted_fields")


def test_internal_paths_stay_excluded_while_distributions_are_published():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    for manifest in [body.get("manifest")] + list((body.get("manifests") or {}).values()):
        if not isinstance(manifest, dict):
            continue
        for forbidden in ("activity_file", "compound_file", "target_registry_file", "archive",
                          "path"):
            assert forbidden not in manifest, f"{forbidden} was published"
    # The distributions themselves survive.
    assert body["manifest"]["per_endpoint"]


# ===========================================================================
# §8 Profile / predict input bounds and echo
# ===========================================================================


CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


#: Cases the *schema* refuses: they never reach the resolver.
REJECTED_BY_SCHEMA = [
    {"structure": CAFFEINE, "targets": [""]},
    {"structure": CAFFEINE, "targets": ["A" * 129]},
    {"structure": CAFFEINE, "targets": ["HTR2A"] * 81},
    {"structure": CAFFEINE, "max_targets": -1},
    {"structure": CAFFEINE, "max_targets": 81},
    {"structure": CAFFEINE, "max_experimental_per_target": -1},
    {"structure": CAFFEINE, "max_experimental_per_target": 51},
]

#: Cases that are legal *strings* — they reach the resolver, fail to resolve, and must not be
#: echoed back. A path is not an invalid identity, it is an unknown one.
REJECTED_BY_RESOLUTION = [
    {"structure": CAFFEINE, "targets": [f"{UNIX}"]},
    {"structure": CAFFEINE, "targets": ["HTR\u202e2A"]},
]


@pytest.mark.parametrize("payload", REJECTED_BY_RESOLUTION)
def test_an_unresolvable_but_legal_target_is_not_echoed(payload):
    with TestClient(app) as c:
        response = c.post("/api/profile", json=payload)
    assert response.status_code == 404, response.text[:200]
    body = response.json()
    assert body["error"]["code"] == "NO_TARGETS_RESOLVED"
    assert body["error"]["detail"]["unresolved_count"] == 1
    assert body["error"]["detail"]["unresolved"] == []
    for value in payload["targets"]:
        assert value not in response.text


@pytest.mark.parametrize(
    "payload",
    REJECTED_BY_SCHEMA,
)
def _unused_placeholder(payload):  # pragma: no cover - replaced below
    raise AssertionError


@pytest.mark.parametrize(
    "payload",
    [
        {"structure": CAFFEINE, "targets": [""]},
        {"structure": CAFFEINE, "targets": ["A" * 129]},
        {"structure": CAFFEINE, "targets": ["HTR2A"] * 81},
        {"structure": CAFFEINE, "max_targets": -1},
        {"structure": CAFFEINE, "max_targets": 81},
        {"structure": CAFFEINE, "max_experimental_per_target": -1},
        {"structure": CAFFEINE, "max_experimental_per_target": 51},
    ],
)
def test_profile_rejects_out_of_bound_input_without_echoing_it(payload):
    with TestClient(app) as c:
        response = c.post("/api/profile", json=payload)
    assert response.status_code == 422, response.text[:200]
    for value in payload.get("targets") or []:
        if len(value) > 8:  # short values occur naturally in the message
            assert value not in response.text, "the submitted identifier was echoed"


def test_predict_has_the_same_bounds():
    with TestClient(app) as c:
        response = c.post("/api/predict", json={"structure": CAFFEINE, "targets": ["A" * 129]})
    assert response.status_code == 422


def test_a_long_but_legal_target_list_is_accepted():
    with TestClient(app) as c:
        response = c.post("/api/profile", json={"structure": CAFFEINE, "targets": ["HTR2A"] * 80})
    assert response.status_code == 200


def test_unresolved_targets_are_counted_not_echoed():
    payload = {"structure": CAFFEINE, "targets": ["NOPE", "ALSO_NOPE"]}
    with TestClient(app) as c:
        response = c.post("/api/profile", json=payload)
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NO_TARGETS_RESOLVED"
    assert body["error"]["detail"]["unresolved_count"] == 2
    # Safe identifiers may be repeated; nothing longer than the bound is.
    assert body["error"]["detail"]["unresolved"] == ["NOPE", "ALSO_NOPE"]


def test_a_path_like_unresolved_target_is_not_echoed():
    payload = {"structure": CAFFEINE, "targets": [f"NOPE{UNIX}"]}
    with TestClient(app) as c:
        response = c.post("/api/profile", json=payload)
    assert UNIX not in response.text


def test_valid_targets_still_resolve():
    with TestClient(app) as c:
        for target in ("HTR2A", "P28223"):
            r = c.post("/api/profile", json={"structure": CAFFEINE, "targets": [target],
                                             "max_targets": 1})
            assert r.status_code == 200, target


# ===========================================================================
# §9 Prediction identity isolation and transactional commit
# ===========================================================================


class _Adapter:
    class _Card:
        model_id = "m"
        version = "1"
        task = "t"
        display_name = "d"
        computes = "c"
        does_not_compute = "n"

    card = _Card()

    def __init__(self, preds):
        self._preds = preds

    def is_available(self):
        return True

    def describe(self):
        return {"card": {}, "available": True, "supported_targets": []}

    def predict(self, smiles, targets):
        return self._preds


def _pred(target=TARGET, model="m", version="1"):
    return Prediction(model_id=model, model_version=version, target_id=target,
                      score=0.5, score_kind="raw", available=True)


def test_one_unhashable_target_is_rejected_alone():
    """§9.2 — a list `target_id` used to raise inside a set membership test, and the model-level
    handler then discarded **every** prediction that model produced."""
    preds = [_pred(target="TGT_A"), _pred(target=["unhashable"]), _pred(target="TGT_B")]
    accepted, rejected = api_main._validate_prediction_identity(
        model_id="m", adapter=_Adapter([]), predictions=preds,
        requested_targets=["TGT_A", "TGT_B"],
    )
    assert len(accepted) == 2, "a malformed record took its neighbours down"
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "identity_field_not_a_string"


@pytest.mark.parametrize("field,bad", [
    ("model_id", ["x"]), ("model_version", {"x": 1}), ("target_id", ["x"]),
])
def test_each_identity_field_is_type_checked(field, bad):
    pred = _pred()
    setattr(pred, field, bad)
    accepted, rejected = api_main._validate_prediction_identity(
        model_id="m", adapter=_Adapter([]), predictions=[pred], requested_targets=[TARGET],
    )
    assert accepted == []
    assert rejected and rejected[0]["field"] == field
    assert rejected[0]["reason"] == "identity_field_not_a_string"


def test_a_valid_prediction_survives_its_malformed_neighbour_through_the_route():
    rt = api_main.get_runtime()
    original = dict(rt.models)
    status_snapshot = dict(rt.model_status)
    rt.models["zz_iso"] = _Adapter([_pred(model="zz_iso", target=TARGET),
                                   _pred(model="zz_iso", target=["bad"])])
    try:
        with TestClient(app) as c:
            body = c.post("/api/profile", json={
                "structure": "c1ccc2[nH]ccc2c1", "targets": [TARGET], "max_targets": 1,
            }).json()
        used = body["provenance"]["models"]
        assert "zz_iso" in used, "the model was recorded as failed instead of partially valid"
        assert used["zz_iso"].get("loaded") is not False
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.clear()
        rt.model_status.update(status_snapshot)


# KNOWN TEST GAP (recorded, not papered over): mutation 11 (§13) -- restoring the early commit in
# _predictions_for -- is caught only in the negative direction. A test asserting that a clean
# model *does* publish its predictions after the commit is not present, because the surviving
# harness did not reproduce a synthetic adapter that reaches the profile prediction list. The
# ordering is therefore protected against "committed then failed", but not against "never
# committed".


def test_a_metadata_failure_does_not_leave_a_partial_commit():
    """§9.3 — predictions used to be committed before the card was read, so one failure produced
    both a prediction and an 'adapter failed' record for the same model."""

    class Broken(_Adapter):
        def __init__(self):
            super().__init__([_pred(model="zz_broken")])
            self.card = self._Card()
            type(self.card).version = None  # forces the metadata path to fail? no — use a raiser

        def describe(self):
            raise RuntimeError("describe exploded")

    rt = api_main.get_runtime()
    original = dict(rt.models)
    status_snapshot = dict(rt.model_status)
    adapter = Broken()
    # Make the card access itself raise, which is the documented failure window.
    class _Raising:
        def __getattr__(self, name):
            raise RuntimeError("card read failed")

    adapter.card = _Raising()
    rt.models["zz_broken"] = adapter
    try:
        with TestClient(app) as c:
            body = c.post("/api/profile", json={
                "structure": "c1ccc2[nH]ccc2c1", "targets": [TARGET], "max_targets": 1,
            }).json()
        profile = body.get("profile") or {}
        entry = (body["provenance"]["models"] or {}).get("zz_broken") or {}
        has_predictions = any(
            p.get("model_id") == "zz_broken"
            for t in (profile.get("targets") or [])
            for p in (t.get("predictions") or [])
        )
        reported_failure = entry.get("loaded") is False
        assert not (has_predictions and reported_failure), (
            "the model is published as both predicting and failed"
        )
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.clear()
        rt.model_status.update(status_snapshot)


# ===========================================================================
# §10 Exception contextualization
# ===========================================================================


def test_artifact_classes_keep_their_codes():
    assert describe(FileNotFoundError("x")).code == "artifact_missing"
    assert describe(PermissionError("x")).code == "artifact_load_failed"
    assert describe(pickle.UnpicklingError("x")).code == "artifact_load_failed"


def test_contextual_exceptions_do_not_claim_an_artifact_category():
    """A `ValueError` from a singular matrix is not an incompatible artifact."""
    assert describe(ValueError("x")).code == "internal_error"
    assert describe(KeyError("x")).code == "internal_error"
    assert describe(json.JSONDecodeError("m", "d", 0)).code == "internal_error"
    assert describe(np.linalg.LinAlgError("singular")).code == "internal_error"


def test_json_decode_error_and_linalg_error_really_are_value_errors():
    """The fact that made the old mapping wrong."""
    assert issubclass(json.JSONDecodeError, ValueError)
    assert issubclass(np.linalg.LinAlgError, ValueError)


def test_a_caller_override_still_wins():
    assert describe(np.linalg.LinAlgError("s"), code="adapter_execution_failed").code == (
        "adapter_execution_failed"
    )


def test_the_artifact_loader_supplies_its_own_context():
    from np_core.api.runtime import _artifact_load_code

    assert _artifact_load_code(FileNotFoundError("x")) == "artifact_missing"
    assert _artifact_load_code(pickle.UnpicklingError("x")) == "artifact_load_failed"
    assert _artifact_load_code(json.JSONDecodeError("m", "d", 0)) == "artifact_load_failed"
    assert _artifact_load_code(ValueError("bad shape")) == "artifact_incompatible"


def test_a_numeric_failure_during_inference_is_not_an_artifact_failure():
    rt = api_main.get_runtime()
    original = dict(rt.models)
    status_snapshot = dict(rt.model_status)

    class Exploding(_Adapter):
        def predict(self, smiles, targets):
            raise np.linalg.LinAlgError("singular matrix")

    rt.models["zz_num"] = Exploding([])
    try:
        with TestClient(app) as c:
            body = c.post("/api/profile", json={
                "structure": "c1ccc2[nH]ccc2c1", "targets": [TARGET], "max_targets": 1,
            }).json()
        entry = body["provenance"]["models"]["zz_num"]
        assert entry.get("error_code") != "artifact_incompatible", (
            "a numerical failure was published as an incompatible artifact"
        )
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.clear()
        rt.model_status.update(status_snapshot)


# ===========================================================================
# Phase 3.3.4.1 §7 — prediction commit, with tests that actually reach the path
# ===========================================================================
#
# The shipped tests for this were inert:
#   * the "positive" test registered the adapter under `zz_iso` while its card said `model_id="m"`,
#     so every prediction was rejected and the assertion still passed — it also passed with
#     `_validate_prediction_identity` mutated to reject everything;
#   * the "negative" test made `adapter.card` raise, which happens *inside* identity validation,
#     before the commit point — so it passed under a mutation that moved the commit earlier.
# These use the auditor-verified configuration.

POS_ID = "zz_pos"
POS_TARGET = "TGT_HTR2A_HUMAN"


class _CleanCard:
    model_id = POS_ID
    version = "1.0.0"
    task = "target_classification"
    display_name = "synthetic positive-path model"
    computes = "a deterministic constant"
    does_not_compute = "anything biological"


class _LateCard:
    """Identity reads fine; `display_name` is the first field to raise.

    `build_model_entry` reads it *after* identity validation and *before* the commit, which is the
    exact window the ordering fix protects.
    """

    model_id = POS_ID
    version = "1.0.0"
    task = "target_classification"
    computes = "a deterministic constant"
    does_not_compute = "anything biological"

    @property
    def display_name(self):
        raise RuntimeError("display_name read failed")


class _PosAdapter:
    def __init__(self, preds, card):
        self._preds = preds
        self.card = card

    def is_available(self):
        return True

    def describe(self):
        return {"card": {}, "available": True, "supported_targets": []}

    def predict(self, smiles, targets):
        return self._preds


def _pos_pred(target=POS_TARGET, model=POS_ID, version="1.0.0"):
    return Prediction(model_id=model, model_version=version, target_id=target,
                      score=0.5, score_kind="raw", available=True)


def _profile_body(client):
    return client.post("/api/profile", json={
        "structure": "c1ccc2[nH]ccc2c1", "targets": [POS_TARGET], "max_targets": 1,
    }).json()


def _published(body):
    return [
        (p.get("model_id"), p.get("score"), p.get("available"))
        for t in (body.get("profile") or {}).get("targets") or []
        for p in (t.get("predictions") or [])
    ]


def test_a_clean_model_publishes_its_prediction(monkeypatch):
    """The positive path. Deleting the commit makes this fail; the old test could not tell."""
    rt = api_main.get_runtime()
    monkeypatch.setitem(rt.models, POS_ID, _PosAdapter([_pos_pred()], _CleanCard()))
    with TestClient(app) as c:
        body = _profile_body(c)
    assert (POS_ID, 0.5, True) in _published(body), _published(body)


def test_a_valid_prediction_survives_a_malformed_neighbour(monkeypatch):
    rt = api_main.get_runtime()
    monkeypatch.setitem(
        rt.models, POS_ID,
        _PosAdapter([_pos_pred(), _pos_pred(target=["unhashable"])], _CleanCard()),
    )
    with TestClient(app) as c:
        body = _profile_body(c)
    mine = [p for p in _published(body) if p[0] == POS_ID]
    assert mine == [(POS_ID, 0.5, True)], mine
    entry = (body["provenance"]["models"] or {}).get(POS_ID) or {}
    assert entry.get("identity_violation_count") == 1


def test_a_late_metadata_failure_leaves_no_partial_commit(monkeypatch):
    """Failure after `accepted` exists, before the commit. Moving the commit earlier breaks this."""
    rt = api_main.get_runtime()
    monkeypatch.setitem(rt.models, POS_ID, _PosAdapter([_pos_pred()], _LateCard()))
    with TestClient(app) as c:
        body = _profile_body(c)
    entry = (body["provenance"]["models"] or {}).get(POS_ID) or {}
    assert entry.get("loaded") is False, entry
    assert [p for p in _published(body) if p[0] == POS_ID] == [], (
        f"published AND recorded as failed: {entry}"
    )


def test_an_unreadable_identity_field_does_not_kill_the_model(monkeypatch):
    """`getattr` can raise. That used to escape to the model-level handler and drop everything."""

    class Exploding:
        model_id = POS_ID
        model_version = "1.0.0"

        @property
        def target_id(self):
            raise RuntimeError("target_id read failed")

    rt = api_main.get_runtime()
    monkeypatch.setitem(
        rt.models, POS_ID,
        _PosAdapter([_pos_pred(), Exploding(), _pos_pred()], _CleanCard()),
    )
    with TestClient(app) as c:
        body = _profile_body(c)
    assert (POS_ID, 0.5, True) in _published(body), "an unreadable record took the model down"
    entry = (body["provenance"]["models"] or {}).get(POS_ID) or {}
    # One unreadable record; the third prediction repeats the first, so it is a duplicate. Both are
    # recorded, and neither costs the model its output.
    assert entry.get("identity_violation_count") == 2, entry


def test_an_identity_violation_does_not_erase_a_load_failure(monkeypatch):
    """**§5** — a load-time `artifact_missing` is a permanent fact; a later violation must not
    overwrite it."""
    rt = api_main.get_runtime()
    rt.model_status[POS_ID] = {"loaded": False, "error_code": "artifact_missing",
                               "reason": "the model artifact is not present on this deployment"}
    monkeypatch.setitem(
        rt.models, POS_ID,
        _PosAdapter([_pos_pred(target=["bad"])], _CleanCard()),
    )
    try:
        with TestClient(app) as c:
            _profile_body(c)  # the violation exists only once the adapter has been called
        entry = rt.model_status[POS_ID]
        assert entry.get("error_code") == "artifact_missing", entry
        assert entry.get("identity_violation_count") == 1
    finally:
        rt.model_status.pop(POS_ID, None)


# ===========================================================================
# Phase 3.3.4.1 — tests that close the surviving mutations (M2, M4, M5, M7, M8, M10)
# ===========================================================================


@pytest.mark.parametrize(
    "statement,expected",
    [
        # M2 — permission is decided per statement; a semicolon may not discard a qualifier.
        ("CC BY 4.0; redistribution requires prior written consent", "conditional"),
        ("CC BY 4.0; additional restrictions apply", "conditional"),
        ("CC BY 4.0; see NOTICE", "unknown"),
        ("MIT; not for commercial use", "conditional"),
        ("CC BY 4.0", "permitted"),
    ],
)
def test_a_semicolon_may_not_discard_a_qualifier(statement, expected):
    assert schemas._redistribution_status({"licence": statement}) == expected


def test_the_semicolon_rule_cannot_be_satisfied_by_truncating():
    """M2 survived because the statement list already carried the qualifier.

    The point is that `statements` is built from `_licence_segments`, which splits on `;`, so each
    qualifier is its own statement and must match the allowlist on its own.
    """
    segments = schemas._licence_segments(
        schemas._normalise_licence("CC BY 4.0; redistribution requires prior written consent")
    )
    assert len(segments) == 2, segments
    assert segments[0] == schemas._normalise_licence("CC BY 4.0")
    assert segments[1] != segments[0]


def test_a_raising_iterator_is_reported_not_swallowed():
    """M4 — the walk must report FAILED, and calibration must not claim complete."""
    T = "TGT_HTR2A_HUMAN"

    class PartialMapping(dict):
        def __init__(self):
            super().__init__({T: {"n": 1}})

        def items(self):
            yield (T, {"n": 1})
            raise RuntimeError("injected iteration failure")

    walk = schemas._walk_items(PartialMapping())
    assert walk.ending == schemas.WALK_FAILED, walk.ending
    assert len(walk) == 1, "the records read before the failure must be kept"

    out = schemas.sanitize_calibration({"per_target": PartialMapping()}, target_ids=[T])
    assert out["per_target_status"] != "complete", out["per_target_status"]
    assert out["per_target_status"] == "partial"
    # The record that was read is still published — the failure is reported, not the data discarded.
    assert T in out["per_target_summary"]


def test_the_walk_distinguishes_all_three_endings():
    T = "TGT_HTR2A_HUMAN"
    assert schemas._walk_items({T: {}}).ending == schemas.WALK_COMPLETE
    assert schemas._walk_items({f"k{i}": i for i in range(300)}).ending == schemas.WALK_TRUNCATED
    assert schemas._walk_items({f"k{i}": i for i in range(200)}).ending == schemas.WALK_COMPLETE


@pytest.mark.parametrize("bad", [["gpcr"], {"v": "gpcr"}, 5])
def test_an_unhashable_family_does_not_raise_and_downgrades(bad):
    """M5 — `in frozenset` raises TypeError for a list. That turned the route into a 500."""
    T = "TGT_HTR2A_HUMAN"
    out = schemas.sanitize_calibration(
        {"per_target": {T: {"n": 5, "family": bad}}}, target_ids=[T]
    )
    assert out["per_target_summary"][T]["family"] is None
    assert out["per_target_status"] == "partial", "a rejected field must lower the claim"


def test_a_missing_non_nullable_card_field_is_partial():
    """M7 — `if True:` published a missing required field as a legitimate null."""
    card = {"available": True, "supported_targets": [], "card": {"model_id": "m"}}
    out = schemas.sanitize_model_card(card, target_ids=[])
    assert out["projection_status"] == "partial"
    for field in ("version", "task", "display_name", "computes", "does_not_compute"):
        assert f"card.{field}" in out["omitted_fields"], out["omitted_fields"]


def test_a_truncated_card_list_downgrades_the_status():
    """M8 — 60 dependencies published 50 with `complete`."""
    card = {
        "available": True,
        "supported_targets": [],
        "card": {
            "model_id": "m", "version": "1", "task": "t", "display_name": "d",
            "computes": "c", "does_not_compute": "n", "feature_set_version": "v",
            "hardware": "h", "license": "MIT",
            "dependencies": [f"dep{i}" for i in range(60)],
        },
    }
    out = schemas.sanitize_model_card(card, target_ids=[])
    assert len(out["card"]["dependencies"]) == schemas.MAX_CARD_LIST_ITEMS
    assert "card.dependencies" in (out.get("truncated_fields") or [])
    assert out["projection_status"] == "partial"


def test_a_partly_invalid_card_list_downgrades_the_status():
    card = {
        "available": True,
        "supported_targets": [],
        "card": {
            "model_id": "m", "version": "1", "task": "t", "display_name": "d",
            "computes": "c", "does_not_compute": "n", "feature_set_version": "v",
            "hardware": "h", "license": "MIT",
            "dependencies": ["numpy", 123, None],
        },
    }
    out = schemas.sanitize_model_card(card, target_ids=[])
    assert out["card"]["dependencies"] == ["numpy"]
    assert out["projection_status"] == "partial"


def test_an_empty_card_list_is_published_as_an_empty_list():
    card = {
        "available": True,
        "supported_targets": [],
        "card": {
            "model_id": "m", "version": "1", "task": "t", "display_name": "d",
            "computes": "c", "does_not_compute": "n", "feature_set_version": "v",
            "hardware": "h", "license": "MIT", "dependencies": [],
            "known_limitations": [],
        },
    }
    out = schemas.sanitize_model_card(card, target_ids=[])
    assert out["card"]["dependencies"] == []
    assert out["card"]["known_limitations"] == []
    assert out["projection_status"] == "complete"


# ===========================================================================
# Phase 3.3.4.1 red-team findings
# ===========================================================================


class _HostileEntry(dict):
    """A status entry whose accessors all raise. `json.loads` cannot build one; an adapter can."""

    def get(self, *a, **k):
        raise RuntimeError("get boom")

    def __getitem__(self, *a):
        raise RuntimeError("getitem boom")

    def __contains__(self, *a):
        raise RuntimeError("contains boom")

    def items(self):
        raise RuntimeError("items boom")

    def __len__(self):
        raise RuntimeError("len boom")


def test_a_hostile_status_entry_does_not_500_the_status_routes():
    """F-01 — `sanitize_model_status` is documented as total and guarded only `items()`."""
    rt = api_main.get_runtime()
    status = dict(rt.model_status)
    rt.model_status["zz_hostile"] = _HostileEntry({"loaded": False})
    try:
        with TestClient(app) as c:
            for route in ("/api/health", "/api/models", "/api/reliability"):
                assert c.get(route).status_code == 200, f"{route} raised on a hostile entry"
    finally:
        rt.model_status.clear()
        rt.model_status.update(status)


def test_a_hostile_value_does_not_break_the_quarantine_digest():
    """F-11 — `_digest` called `len()` unguarded, so a quarantine record could fail a request."""
    digest = schemas._digest(_HostileEntry({"a": 1}))
    assert digest["type"] in ("mapping", "sequence", "unknown")
    assert digest.get("length") is None


def test_the_reliability_graph_is_published():
    """F-09 — the graph *is* the calibration evidence; dropping it while saying `complete` lies."""
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    summary = (body.get("calibration") or {}).get("per_target_summary") or {}
    assert summary, "no per-target calibration records"
    sample = next(iter(summary.values()))
    assert "reliability" in sample, "the reliability graph was dropped"
    assert "ece_ci95" in sample, "the ECE interval was dropped"


def test_the_training_coverage_map_is_published_in_full():
    """F-10 — 137 targets, and `n_targets` sat next to a registry of 147 with no explanation."""
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    manifest = body["manifest"]
    coverage = manifest.get("per_target") or {}
    assert len(coverage) > 100, f"the coverage map was clipped to {len(coverage)}"
    assert manifest.get("targets_skipped"), "the skip reasons were dropped"
    assert manifest.get("descriptor_columns")


def test_a_suppressed_value_inside_a_block_marks_the_card_partial():
    """F-03 — values became `null` inside `served` while the card reported `complete`."""
    card = {
        "available": True, "supported_targets": [],
        "card": {"model_id": "m", "version": "1", "task": "t", "display_name": "d",
                 "computes": "c", "does_not_compute": "n", "feature_set_version": "v",
                 "hardware": "h", "license": "MIT"},
        "served": {"calibration": {"note": f"built at {UNIX}"}},
    }
    out = schemas.sanitize_model_card(card, target_ids=[])
    assert out["projection_status"] == "partial", out.get("omitted_fields")
    assert "served.*" in out["omitted_fields"]
    assert UNIX not in json.dumps(out)


def test_the_real_served_block_keeps_its_scientific_caveats():
    """The previous round withheld 72% of this block. These are the strings that must survive."""
    with TestClient(app) as c:
        body = c.get("/api/models").json()
    boosted = next(
        (e for e in body["models"] if e["card"].get("model_id") == "boosted_target_clf"), None
    )
    if boosted is None:
        pytest.skip("no boosted adapter loaded")
    served = boosted.get("served") or {}
    calibration = served.get("calibration") or {}
    assert calibration.get("note"), "the fitted_only calibration caveat was withheld"
    assert calibration.get("calibration_event"), "the event definition was withheld"
    uncertainty = served.get("uncertainty") or {}
    assert uncertainty.get("note"), "the uncertainty caveat was withheld"
    assert uncertainty.get("reason_not_served"), "the reason uncertainty is not served was withheld"
    artifact_shows = (served.get("card_vs_artifact") or [{}])[0].get("artifact_shows")
    assert artifact_shows, "the 'artifact shows 0/40 held-out' evidence was withheld"


# ===========================================================================
# Phase 3.3.4.1 — scientific-review findings SC-2..SC-9
# ===========================================================================


def test_the_ece_interval_is_a_real_interval():
    """SC-2 — the file stores a 4-key object; accepting only a 2-list made this always null.

    Phase 3.8.5: a withheld scope has no `ece_ci95` key at all, because the entry is replaced by a
    validity record rather than having its fields nulled. The invariant this test protects is that a
    *present* interval is a real interval, so it is asserted over the entries that carry one.
    """
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    summary = (body.get("calibration") or {}).get("per_target_summary") or {}
    assert summary
    intervals = [r["ece_ci95"] for r in summary.values() if "ece_ci95" in r]
    assert intervals, "no entry carries an ece_ci95 interval, so nothing was projected"
    assert all(isinstance(i, dict) for i in intervals), "ece_ci95 is not a projected interval"
    assert all("low" in i and "high" in i for i in intervals)
    assert all(i["low"] <= i["high"] for i in intervals)


def test_the_external_policy_disclaimer_is_published():
    """SC-3 — a `Mapping` guard made this prose disclaimer structurally unreachable."""
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    policy = (body.get("calibration") or {}).get("external_policy")
    assert policy, "the external-set independence statement disappeared"
    assert "NOT used to fit" in policy or "not used to fit" in policy.lower()


def test_the_inclusion_criterion_is_published():
    """SC-7 — without it a reader cannot see why 40 of 147 registry targets are calibrated."""
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    assert (body.get("calibration") or {}).get("min_rows_per_target")


@pytest.mark.parametrize(
    "inside,outside",
    [
        ("see ~/private/model.pkl", "see scripts/train_models.py"),
        (r"built at %APPDATA%\model.pkl", "the metric is 1/sqrt(n)"),
        (r"\\server\share\artifact.pkl", "agonism/antagonism"),
        ("\u201c/home/alice/b.pkl\u201d", "docs/validation/report.md"),
        ("see\u200c/home/alice/b.pkl", "the model text"),
        ("/tmp/build/artifact.bin", "and/or"),
    ],
)
def test_the_prose_path_rule_separates_paths_from_references(inside, outside):
    """SC-4/5/6 — the detector had false negatives for `~`, `%VAR%`, UNC, curly quotes and ZWNJ."""
    assert schemas.looks_like_an_absolute_path(inside) is True, inside
    assert schemas.looks_like_an_absolute_path(outside) is False, outside


def test_a_url_is_not_mistaken_for_a_path():
    """SC-9 — `https://` contains `//`, which the POSIX pattern read as a path."""
    assert schemas.looks_like_an_absolute_path("https://www.bindingdb.org/rwd/x.zip") is False
    assert schemas.looks_like_an_absolute_path("see https://example.org/a for details") is False


def test_an_invisible_character_cannot_smuggle_a_path():
    """SC-5 — `see\u200c/home/a/b.joblib` defeated the rule with a zero-width non-joiner."""
    smuggled = "see\u200c/home/alice/model.pkl"
    out = schemas.sanitize_model_card({
        "available": True, "supported_targets": [],
        "card": {"model_id": "m", "version": "1", "task": "t", "display_name": "d",
                 "computes": "c", "does_not_compute": smuggled,
                 "feature_set_version": "v", "hardware": "h", "license": "MIT"},
    }, target_ids=[])
    assert "does_not_compute" not in out["card"], out["card"].get("does_not_compute")
    assert out["projection_status"] == "partial"


# ===========================================================================
# Phase 3.3.4.1 final review — the fixes that had no test at all
# ===========================================================================


def test_a_denial_hidden_by_an_invisible_character_is_still_a_denial():
    """D4 had no fixture containing a soft hyphen, word joiner or combining mark."""
    hidden = [
        "NO\u00ad ESTABLISHED RIGHT TO REDISTRIBUTE",      # soft hyphen
        "NO\u2060 ESTABLISHED RIGHT TO REDISTRIBUTE",      # word joiner
        "NO\u200d ESTABLISHED RIGHT TO REDISTRIBUTE",      # ZWJ
        "NO\u0301 ESTABLISHED RIGHT TO REDISTRIBUTE",      # combining acute
        "NO\u202e ESTABLISHED RIGHT TO REDISTRIBUTE",      # RTL override
    ]
    for text in hidden:
        assert schemas._redistribution_status({"licence": text}) == "not_permitted", repr(text)


def test_a_non_string_licence_field_cannot_be_bypassed():
    """D3 — a list or dict from JSON used to be skipped, letting the other field decide."""
    for bad in (["CC BY-NC 4.0"], {"spdx": "CC-BY-NC-4.0"}, 4, True):
        status = schemas._redistribution_status({"source_license": "CC BY 4.0", "licence": bad})
        assert status != "permitted", f"{bad!r} let the other field certify permission"
        assert status == "unknown"


def test_permission_is_not_reported_when_its_basis_is_withheld():
    """D5 — `permitted` beside a withheld licence field tells the client nothing it can verify."""
    out = schemas.sanitize_dataset_manifest({
        "dataset_id": "d",
        "licence": "CC BY 4.0 " + "x" * 3000,   # over the publish bound, so the text is withheld
    })
    assert "licence" not in out or out.get("licence") is None
    assert out["redistribution_status"] != "permitted"


def test_the_source_license_field_is_exercised():
    """D6 — `source_license` had zero test coverage, so its cleaner could change unnoticed."""
    permitted = schemas.sanitize_dataset_manifest({
        "dataset_id": "d", "source_license": "CC BY-SA 3.0 Unported",
    })
    assert permitted["source_license"] == "CC BY-SA 3.0 Unported"
    assert permitted["redistribution_status"] == "permitted"
    # A licence text with a slash must survive the licence cleaner, not the short-status rule.
    slashed = schemas.sanitize_dataset_manifest({
        "dataset_id": "d", "source_license": "CC BY-NC 4.0 / research only",
    })
    assert slashed.get("source_license"), "a real licence text with a slash was withheld"


def test_a_record_with_no_usable_metric_is_not_evidence():
    """N3 had no test: `{T: {}}` used to count as a complete calibration record."""
    out = schemas.sanitize_calibration(
        {"per_target": {POS_TARGET: {}}, "n_targets": 1}, target_ids=[POS_TARGET]
    )
    assert out["per_target_status"] == "unavailable"
    assert POS_TARGET not in out["per_target_summary"]


def test_a_manifest_cannot_publish_a_path_as_an_undeclared_field_name():
    """S1 — field *names* from a manifest are untrusted text too."""
    out = schemas.sanitize_dataset_manifest({
        "dataset_id": "zz", UNIX: 1, "ok_field": 2,
    })
    assert "ok_field" in (out.get("undeclared_fields") or [])
    assert UNIX not in json.dumps(out)


def test_a_lone_surrogate_cannot_break_the_encoder():
    """S2 — a surrogate is a valid `str` but not encodable, so it turned two routes into 500s."""
    assert schemas._safe_status_text("x \ud800 y") is None
    out = schemas.sanitize_calibration(
        {"partition": "p \ud800 q", "per_target": {POS_TARGET: {"n": 1}}}, target_ids=[POS_TARGET]
    )
    json.dumps(out).encode("utf-8")  # must not raise


def test_a_str_subclass_that_raises_from_hash_does_not_kill_the_model():
    """S3 — the membership test escaped to the model handler and dropped every prediction."""

    class HashBoom(str):
        def __hash__(self):
            raise RuntimeError("hash boom")

    preds = [_pos_pred(), _pos_pred(target="TGT_HTR2B_HUMAN"),
             _pos_pred(target=HashBoom("TGT_X"))]
    accepted, rejected = api_main._validate_prediction_identity(
        model_id=POS_ID, adapter=_PosAdapter([], _CleanCard()), predictions=preds,
        requested_targets=[POS_TARGET, "TGT_HTR2B_HUMAN"],
    )
    assert len(accepted) == 2, "an unhashable identity took its neighbours down"
    assert len(rejected) == 1
    # The reason depends on which guard fires first; what matters is that only this record was
    # rejected and that nothing escaped to the model-level handler.
    assert rejected[0]["reason"] in (
        "identity_field_unreadable", "identity_target_not_requested"
    )


def test_a_lying_len_does_not_make_the_calibration_complete():
    """S4 — presence and count came from `len()`, which the caller controls."""

    class LenZero(dict):
        def __len__(self):
            return 0

    out = schemas.sanitize_calibration(
        {"per_target": LenZero({POS_TARGET: {"n": 5, "roc_auc": 0.8}}), "n_targets": 1},
        target_ids=[POS_TARGET],
    )
    assert out["per_target_status"] != "complete" or out["per_target_count_consistent"] is True
    assert POS_TARGET in out["per_target_summary"] or out["per_target_status"] == "unavailable"


def test_the_published_prediction_count_matches_what_was_published(monkeypatch):
    """S10 — `n_predictions` counted the adapter's records, not the released ones."""
    rt = api_main.get_runtime()
    monkeypatch.setitem(
        rt.models, POS_ID,
        _PosAdapter([_pos_pred(), _pos_pred(target=["bad"])], _CleanCard()),
    )
    with TestClient(app) as c:
        body = _profile_body(c)
    used = [
        m for m in (body.get("profile") or {}).get("provenance", {}).get("models", [])
        if m.get("model_id") == POS_ID
    ]
    assert used, "the model is not in models_used"
    assert used[0]["n_predictions"] == 1, used[0]

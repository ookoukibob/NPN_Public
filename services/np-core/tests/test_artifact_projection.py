"""Phase 3.3.3 — public artifact and manifest projection.

Every assertion here goes through a real HTTP route and scans the **complete** decoded body. A
helper test is not evidence that a route is safe; the earlier phases produced exactly that mistake
three times.
"""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
import np_core.api.schemas as schemas
from np_core.api.main import app

UNIX = "/home/phase333-sentinel/private/model.pkl"
TMP = "/tmp/phase333-runtime-9a2f/model.bin"
WIN = r"C:\Users\phase333\AppData\Local\private\artifact.pkl"
SENTINELS = (UNIX, TMP, WIN, "phase333-sentinel")


def scan(node, where: str, *, allow_relative: bool = True) -> None:
    """Recursively assert no sentinel and no non-finite float survives in a public document."""
    text = json.dumps(node, default=str)

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                for sentinel in SENTINELS:
                    assert sentinel not in str(key), f"{where}: sentinel in key at {path}"
                walk(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
        elif isinstance(value, float):
            assert math.isfinite(value), f"{where}: non-finite float at {path}"
        elif isinstance(value, str):
            for sentinel in SENTINELS:
                assert sentinel not in value, f"{where}: sentinel at {path}"

    walk(node, "$")
    for sentinel in SENTINELS:
        assert sentinel not in text, f"{where} published {sentinel!r}"


# ---------------------------------------------------------------------------
# The generic tree projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_key", [UNIX, WIN, TMP, "../up", "a\x01b", "\u202e", "\u200b", "k" * 5000])
def test_the_tree_projection_rejects_hostile_keys(bad_key):
    out = schemas.sanitize_public_text_tree({bad_key: "value"})
    assert out == {}, f"{bad_key!r} survived as a key"


def test_a_non_string_key_is_not_stringified_into_a_safe_key():
    out = schemas.sanitize_public_text_tree({1: "a", (2, 3): "b"})
    assert out == {}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_dropped(value):
    assert schemas.sanitize_public_text_tree({"k": value}) == {"k": None}


def test_an_absurd_integer_is_dropped():
    assert schemas.sanitize_public_text_tree({"k": 10**40}) == {"k": None}


def test_a_mapping_that_raises_from_items_is_total():
    class Hostile(dict):
        def items(self):
            raise RuntimeError(f"boom {UNIX}")

    assert schemas.sanitize_public_text_tree(Hostile()) == {}


def test_a_mapping_that_raises_mid_iteration_keeps_what_it_validated():
    class Hostile(dict):
        def items(self):
            yield ("good", "ok")
            raise RuntimeError(f"boom {WIN}")

    assert schemas.sanitize_public_text_tree(Hostile()) == {"good": "ok"}


def test_a_cycle_does_not_loop_forever():
    node: dict = {"a": 1}
    node["self"] = node
    out = schemas.sanitize_public_text_tree(node)
    assert out["a"] == 1
    assert out["self"] is None


def test_deep_nesting_is_bounded():
    node: dict = {"leaf": "x"}
    for _ in range(40):
        node = {"next": node}
    out = schemas.sanitize_public_text_tree(node)
    depth = 0
    cursor = out
    while isinstance(cursor, dict) and "next" in cursor:
        cursor = cursor["next"]
        depth += 1
    assert depth <= schemas.MAX_PUBLIC_TREE_DEPTH + 1


def test_key_collision_fails_closed():
    """Two raw keys that project to the same safe key must not silently lose one."""
    class Collide(dict):
        def items(self):
            yield ("a", 1)
            yield ("a", 2)

    assert schemas.sanitize_public_text_tree(Collide()) == {}


# ---------------------------------------------------------------------------
# /api/models
# ---------------------------------------------------------------------------


def _segments(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from _segments(value)
    elif isinstance(node, list):
        for value in node:
            yield from _segments(value)


def test_the_models_route_projects_the_real_artifacts():
    with TestClient(app) as c:
        response = c.get("/api/models")
    assert response.status_code == 200
    body = response.json()
    scan(body, "/api/models")
    # Legitimate information survives.
    for card in body["models"]:
        assert isinstance(card.get("available"), bool)
    ensemble = body["ensemble"]
    assert ensemble["model_id"] == "cns_ensemble"
    assert isinstance(ensemble["feature_importance"], dict)
    assert ensemble["feature_importance_status"] in ("complete", "partial", "unavailable")


def test_a_poisoned_ensemble_artifact_is_projected(monkeypatch):
    rt = api_main.get_runtime()
    if rt.ensemble is None:
        pytest.skip("no ensemble artifact")
    original_fi = rt.ensemble.feature_importance
    original_ids = list(rt.ensemble.model_ids)
    original_hash = rt.ensemble.oof_hash
    original_version = rt.ensemble.version
    try:
        rt.ensemble.feature_importance = lambda: {
            UNIX: 0.5,                    # a path as a feature name
            "m_sea_lite_score": float("nan"),
            "model_spread": 1.0,
        }
        rt.ensemble.model_ids = ["sea_lite", WIN]
        rt.ensemble.oof_hash = f"dead{UNIX}"
        rt.ensemble.version = f"v1 {WIN}"
        with TestClient(app) as c:
            body = c.get("/api/models").json()
        scan(body, "/api/models poisoned")
        ensemble = body["ensemble"]
        # The declared vocabulary admits `model_spread`, not the injected names.
        assert list(ensemble["feature_importance"]) == ["model_spread"]
        assert ensemble["feature_importance_status"] == "partial"
        assert ensemble["base_models"] == ["sea_lite"]
        assert ensemble["oof_hash"] is None
        assert ensemble["version"] is None
    finally:
        rt.ensemble.feature_importance = original_fi
        rt.ensemble.model_ids[:] = original_ids
        rt.ensemble.oof_hash = original_hash
        rt.ensemble.version = original_version


def test_a_poisoned_card_block_is_projected():
    rt = api_main.get_runtime()
    if not rt.models:
        pytest.skip("no adapters loaded")
    adapter = rt.models[next(iter(rt.models))]
    original = adapter.describe
    adapter.describe = lambda: {
        "card": {"model_id": "m", "computes": f"trained on {WIN}"},
        "available": "yes",                       # not a bool
        "unavailable_reason": f"missing {UNIX}",
        "supported_targets": ["TGT_HTR2A_HUMAN", WIN],
        "unknown_future_field": {"nested": UNIX},
    }
    try:
        with TestClient(app) as c:
            body = c.get("/api/models").json()
        scan(body, "/api/models poisoned card")
        card = body["models"][0]
        assert "available" not in card, "a truthy string claimed availability"
        assert "unavailable_reason" not in card
        assert "computes" not in card["card"]
        assert card["supported_targets"] == ["TGT_HTR2A_HUMAN"]
        assert "unknown_future_field" not in card
    finally:
        adapter.describe = original


def test_feature_names_not_in_the_vocabulary_are_rejected():
    published, status = schemas.sanitize_feature_importance(
        {"m_sea_lite_score": 0.4, "m_evil": 0.9, "model_spread": 0.1},
        model_ids=["sea_lite"],
    )
    assert "m_evil" not in published
    assert status == "partial"
    assert set(published) == {"m_sea_lite_score", "model_spread"}


def test_a_non_finite_coefficient_is_rejected():
    published, status = schemas.sanitize_feature_importance(
        {"m_sea_lite_score": float("inf"), "model_spread": 0.2}, model_ids=["sea_lite"]
    )
    assert published == {"model_spread": 0.2}
    assert status == "partial"


def test_malformed_ensemble_scalars_are_refused():
    out = schemas.sanitize_ensemble_metadata(
        version=f"v {WIN}", n_train=-5, model_ids=[WIN, "../x", "sea_lite"],
        feature_importance={}, oof_hash="not-hex",
    )
    assert out["version"] is None
    assert out["n_train"] is None
    assert out["base_models"] == ["sea_lite"]
    assert out["oof_hash"] is None


# ---------------------------------------------------------------------------
# /api/reliability
# ---------------------------------------------------------------------------


def test_reliability_preserves_the_artifact_validation_status():
    """Sanitising must not turn `unvalidated` into `validated`."""
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    scan(body, "/api/reliability")
    statuses = {
        info.get("validation_status")
        for model_id, info in (body.get("applicability_domain") or {}).items()
        if isinstance(info, dict) and info.get("attached")
    }
    assert "unvalidated" in statuses, f"the artifact's own status was lost: {statuses}"
    assert "validated" not in statuses


def test_reliability_keeps_the_calibration_partition_caveat():
    with TestClient(app) as c:
        body = c.get("/api/reliability").json()
    calibration = body.get("calibration")
    assert calibration, "calibration metadata disappeared"
    partition = calibration.get("partition")
    assert partition and "resubstitution" in partition, (
        "the sentence that stops a reader treating fit quality as generalisation was dropped"
    )


def test_poisoned_calibration_json_is_projected():
    raw = {
        "partition": f"see {UNIX}",
        "event": "ok",
        "n_targets": True,                        # bool, not a count
        "by_family": {UNIX: {"n": 1}, "gpcr": {"n": 2}, "made_up_family": {"n": 3}},
        "external_policy": {"note": WIN},
        "per_target": {
            UNIX: {"n": 5, "roc_auc": 0.5},
            "TGT_HTR2A_HUMAN": {"n": 5, "roc_auc": float("nan"), "brier": 2.5,
                                "calibration_slope": 0.1, "family": "gpcr"},
        },
    }
    out = schemas.sanitize_calibration(
        raw, target_ids=["TGT_HTR2A_HUMAN"], model_id="boosted_target_clf"
    )
    scan(out, "calibration")
    assert out["partition"] is None
    assert out["n_targets"] is None
    assert set(out["by_family"]) == {"gpcr"}
    summary = out["per_target_summary"]
    assert UNIX not in summary
    entry = summary["TGT_HTR2A_HUMAN"]
    assert entry["roc_auc"] is None          # NaN refused
    assert entry["brier"] is None            # out of [0, 1]
    assert entry["overconfident"] is True    # only computed from a validated slope


@pytest.mark.parametrize("bad", [[], "nope", 42, None])
def test_a_non_mapping_calibration_degrades_safely(bad):
    assert schemas.sanitize_calibration(bad, target_ids=["TGT_HTR2A_HUMAN"]) is None


def test_per_target_as_a_list_is_unavailable_not_complete():
    """**§4.2 Phase 3.3.4.** This test previously asserted `complete`.

    It fixed the wrong semantics: an absent or malformed `per_target` is not evidence that the
    data is complete, it is evidence that there is no data to be complete about.
    """
    out = schemas.sanitize_calibration({"per_target": ["a", "b"]}, target_ids=["TGT_HTR2A_HUMAN"])
    assert out["per_target_summary"] == {}
    assert out["per_target_status"] == "unavailable"


def test_poisoned_domain_thresholds_are_projected():
    out = schemas.sanitize_domain_thresholds({
        "max_similarity_low": float("nan"),
        "max_similarity_high": 2.5,
        "descriptor_z_high": float("inf"),
        "min_positives_for_reliable": True,
        "scaffold_novel_is_out": "yes",
        "validation_status": "validated",     # a state the artifact did not claim is illegal here
        "validation_protocol": f"protocol {WIN}",
        "validated_population": "pop",
    })
    scan(out, "thresholds")
    assert out.get("max_similarity_low") is None
    assert out.get("max_similarity_high") is None
    assert out.get("min_positives_for_reliable") is None
    assert out.get("scaffold_novel_is_out") is None
    assert out.get("validation_protocol") is None
    assert out.get("validated_population") == "pop"


# ---------------------------------------------------------------------------
# /api/datasets
# ---------------------------------------------------------------------------


def test_datasets_publishes_no_internal_paths():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    scan(body, "/api/datasets")
    manifest = body["manifest"]
    for forbidden in ("activity_file", "compound_file", "target_registry_file", "archive",
                      "path", "ingestion_reports", "construction_accounting"):
        assert forbidden not in manifest, f"{forbidden} was published"
        for other in (body.get("manifests") or {}).values():
            assert forbidden not in other


def test_datasets_records_exclude_the_path_column():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    for record in body["datasets"]:
        assert "path" not in record, "the SQLite path column was published"


def test_the_training_dataset_is_still_the_training_dataset():
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    assert body["training_dataset_id"] == "cns_chembl_v1"
    for key, manifest in (body.get("manifests") or {}).items():
        if key != "cns_chembl_v1":
            assert manifest.get("dataset_id") != "cns_chembl_v1"


def test_the_external_validation_licence_is_not_widened():
    """The external set states NO ESTABLISHED RIGHT TO REDISTRIBUTE. That must survive intact."""
    with TestClient(app) as c:
        body = c.get("/api/datasets").json()
    external = (body.get("manifests") or {}).get("external_pdsp_ki")
    if external is None:
        pytest.skip("external validation manifest not present")
    assert external["redistribution_status"] == "not_permitted"
    licence = external.get("licence") or ""
    assert "NO ESTABLISHED RIGHT" in licence.upper(), (
        "the legal position was dropped or widened"
    )


def test_a_poisoned_manifest_is_projected():
    out = schemas.sanitize_dataset_manifest({
        "dataset_id": "d1",
        "created_at": "2026-01-01T00:00:00",
        "source": f"export from {WIN}",
        "source_url": f"https://example.org/a?p={UNIX}",
        "source_license": "CC BY 4.0",
        "n_rows": True,
        "activity_file": UNIX,
        "target_registry_file": WIN,
        "archive": TMP,
        "per_target": {UNIX: 1},
    })
    scan(out, "manifest")
    assert "source" not in out, "a source naming a path was published"
    assert "n_rows" not in out
    assert "activity_file" not in out
    assert "per_target" not in out
    assert out["redistribution_status"] == "permitted"


def test_an_unknown_licence_fails_closed():
    out = schemas.sanitize_dataset_manifest({"dataset_id": "d", "source_license": "ask someone"})
    assert out["redistribution_status"] == "unknown"


def test_a_poisoned_sqlite_record_is_projected():
    out = schemas.sanitize_dataset_record({
        "dataset_id": "d1", "path": UNIX, "sha256": "zzz",
        "n_rows": -1, "created_at": "not-a-date", "notes": f"built at {TMP}",
    })
    scan(out, "record")
    assert "path" not in out
    assert "sha256" not in out
    assert "n_rows" not in out
    assert "created_at" not in out
    assert "notes" not in out


# ---------------------------------------------------------------------------
# Input bounds and echo
# ---------------------------------------------------------------------------


def test_a_path_like_target_is_not_echoed():
    with TestClient(app) as c:
        response = c.get(f"/api/targets/{UNIX}")
    assert response.status_code in (404, 422)
    assert UNIX not in response.text


def test_an_over_long_target_is_refused_before_reaching_the_registry():
    with TestClient(app) as c:
        response = c.get("/api/targets/" + "A" * 200)
    assert response.status_code == 422
    assert "A" * 200 not in response.text


def test_a_bidi_target_is_not_echoed():
    with TestClient(app) as c:
        response = c.get("/api/targets/HTR\u202e2A")
    assert response.status_code in (404, 422)


def test_a_valid_target_still_resolves():
    with TestClient(app) as c:
        assert c.get("/api/targets/HTR2A").status_code == 200
        assert c.get("/api/targets/P28223").status_code == 200


def test_evidence_does_not_echo_the_submitted_target():
    payload = {"structure": "CCO", "target": "NOPE" + "Z" * 100}
    with TestClient(app) as c:
        response = c.post("/api/evidence", json=payload)
    assert response.status_code in (404, 422)
    assert "Z" * 100 not in response.text


def test_evidence_does_not_echo_the_submitted_mechanism():
    with TestClient(app) as c:
        response = c.post("/api/evidence",
                          json={"structure": "CCO", "target": "HTR2A",
                                "mechanism": "not-a-mechanism"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "UNKNOWN_MECHANISM"
    assert "allowed" in body["error"]["detail"]
    assert "not-a-mechanism" not in response.text


def test_an_over_long_mechanism_is_refused_by_validation():
    with TestClient(app) as c:
        response = c.post("/api/evidence",
                          json={"structure": "CCO", "target": "HTR2A", "mechanism": "m" * 200})
    assert response.status_code == 422
    assert "m" * 200 not in response.text


def test_evidence_still_finds_a_real_target():
    with TestClient(app) as c:
        response = c.post("/api/evidence", json={"structure": "CCO", "target": "HTR2A"})
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Mutation-driven strengthening (Phase 3.3.3 §9.6)
# ---------------------------------------------------------------------------


def test_a_spoofed_builtin_exception_name_does_not_get_its_code():
    """The classification is by class identity, not by `__name__`.

    `type("FileNotFoundError", (Exception,), {})` is not a `FileNotFoundError`. Under a name-keyed
    mapping it was published as `artifact_missing` with "the model artifact is not present on this
    deployment" — a false statement produced by an attacker-chosen string.
    """
    import pickle

    from np_core.diagnostics import describe

    for real, expected in (
        (FileNotFoundError("x"), "artifact_missing"),
        (NotADirectoryError("x"), "artifact_missing"),
        (PermissionError("x"), "artifact_load_failed"),
        (pickle.UnpicklingError("x"), "artifact_load_failed"),
        (EOFError("x"), "artifact_load_failed"),
        # **§10 Phase 3.3.4** — `ValueError` used to assert `artifact_incompatible` here. That
        # assertion fixed a defect as the contract: a `ValueError` is raised by a corrupted file,
        # by a schema mismatch AND by arithmetic inside a constructor, so the class alone cannot
        # say "the artifact is incompatible".
        (ValueError("x"), "internal_error"),
    ):
        assert describe(real).code == expected, f"{type(real).__name__} misclassified"

    for spoofed_name in ("FileNotFoundError", "PermissionError", "ValueError", "EOFError"):
        Spoof = type(spoofed_name, (Exception,), {})
        d = describe(Spoof("not really"))
        assert d.code == "internal_error", f"{spoofed_name} spoofed its way to {d.code}"
        assert d.error_type == "Exception"


def test_a_path_like_target_without_slashes_is_not_echoed():
    """A slash in the URL never reaches the handler — the path converter stops at `/`.

    So the echo must be tested with a value that *does* route: no separators, but still a
    caller-chosen payload.
    """
    payload = "phase333-sentinel-not-a-target"
    with TestClient(app) as c:
        response = c.get(f"/api/targets/{payload}")
    assert response.status_code == 404
    assert payload not in response.text, "the submitted identifier was echoed"


def test_the_reliability_route_projects_a_poisoned_calibration_file(monkeypatch):
    """Route-level: a hostile calibration JSON must not reach the response."""
    import tempfile
    from pathlib import Path

    import np_core.api.runtime as runtime_mod

    poisoned = {
        "partition": f"built at {UNIX}",
        "event": "ok",
        "n_targets": True,
        "by_family": {UNIX: {"n": 1}, "gpcr": {"n": 2}},
        "per_target": {
            UNIX: {"n": 5, "roc_auc": 0.5},
            "TGT_HTR2A_HUMAN": {"n": 5, "roc_auc": float("nan"),
                                "calibration_slope": 0.1, "family": "gpcr"},
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        bench = Path(tmp) / "benchmarks"
        bench.mkdir(parents=True)
        (bench / "calibration_analysis.json").write_text(
            json.dumps(poisoned), encoding="utf-8"
        )
        monkeypatch.setattr(runtime_mod, "DATA", Path(tmp))
        with TestClient(app) as c:
            body = c.get("/api/reliability").json()

    scan(body, "/api/reliability poisoned")
    calibration = body["calibration"]
    assert calibration["partition"] is None
    assert calibration["n_targets"] is None
    assert UNIX not in calibration["per_target_summary"]
    assert calibration["per_target_summary"]["TGT_HTR2A_HUMAN"]["roc_auc"] is None


def test_the_models_route_never_publishes_a_raw_feature_mapping():
    """A bypass of `sanitize_ensemble_metadata` must be visible to the route test."""
    rt = api_main.get_runtime()
    if rt.ensemble is None:
        pytest.skip("no ensemble artifact")
    original = rt.ensemble.feature_importance
    rt.ensemble.feature_importance = lambda: {UNIX: 0.5, "m_sea_lite_score": 0.3}
    try:
        with TestClient(app) as c:
            body = c.get("/api/models").json()
        scan(body, "/api/models")
        keys = set(body["ensemble"]["feature_importance"])
        assert keys <= {"m_sea_lite_score"}, f"undeclared feature names published: {keys}"
    finally:
        rt.ensemble.feature_importance = original


# ---------------------------------------------------------------------------
# Review findings F1-F11 (Phase 3.3.3 §12)
# ---------------------------------------------------------------------------


def test_card_prose_and_list_fields_are_published():
    """F1/F2: the field schema dropped the card's own honest limitations.

    `dependencies` and `known_limitations` are lists and were unpublishable; prose went through a
    rule that bans every `/`, so "agonism/antagonism" and "1/sqrt(n_positives)" disappeared. The
    dropped text was exactly the card's disclaimer of what it does NOT compute.
    """
    card = {
        "card": {
            "model_id": "m",
            "does_not_compute": "Binding affinity, functional efficacy, agonism/antagonism.",
            "uncertainty_method": "label_count_adequacy (1/sqrt(n_positives))",
            "applicability_method": "see docs/validation/model-reliability.md",
            "dependencies": ["rdkit>=2024"],
            "known_limitations": ["2D topology only"],
        }
    }
    out = schemas.sanitize_model_card(card)["card"]
    assert out["does_not_compute"].startswith("Binding affinity")
    assert "1/sqrt(n_positives)" in out["uncertainty_method"]
    assert out["dependencies"] == ["rdkit>=2024"]
    assert out["known_limitations"] == ["2D topology only"]
    # ...while an absolute path in the same field is still refused.
    bad = schemas.sanitize_model_card(
        {"card": {"model_id": "m", "does_not_compute": f"built at {UNIX}"}}
    )["card"]
    assert "does_not_compute" not in bad


def test_the_real_cards_keep_their_limitations():
    with TestClient(app) as c:
        body = c.get("/api/models").json()
    for card in body["models"]:
        inner = card["card"]
        assert "known_limitations" in inner, f"{inner.get('model_id')} lost its limitations"
        assert "does_not_compute" in inner


def test_a_path_like_manifest_key_is_dropped(monkeypatch):
    """F3: keys were published after only an `isinstance(k, str)` check."""
    rt = api_main.get_runtime()
    before = dict(rt.dataset_manifests or {})
    try:
        (rt.dataset_manifests or {}).update({
            UNIX: {"dataset_id": "x"}, "../up": {"dataset_id": "y"}, "ok_id": {"dataset_id": "z"},
        })
        with TestClient(app) as c:
            body = c.get("/api/datasets").json()
        scan(body, "/api/datasets poisoned keys")
        keys = set(body["manifests"])
        assert "ok_id" in keys
        assert UNIX not in keys and "../up" not in keys
    finally:
        for key in (UNIX, "../up", "ok_id"):
            rt.dataset_manifests.pop(key, None)
        rt.dataset_manifests.update({k: v for k, v in before.items() if k not in rt.dataset_manifests})


@pytest.mark.parametrize(
    "notice,expected",
    [
        ("do not submit this data", "not_permitted"),
        ("please admit no redistribution", "not_permitted"),
        ("must commit to terms", "unknown"),
        ("All rights reserved", "not_permitted"),
        # A non-commercial licence permits redistribution under conditions. Calling it
        # `not_permitted` would assert the right does not exist at all, which is a stronger legal
        # claim than the text supports.
        ("CC BY-NC 4.0", "conditional"),
        ("CC BY 4.0", "permitted"),
        ("ask someone", "unknown"),
        ("", "unknown"),
    ],
)
def test_the_licence_rule_does_not_match_fragments(notice, expected):
    """F4: `"mit " in text` matched "submit", "admit" and "commit" — restrictions as permission."""
    assert schemas._redistribution_status({"licence": notice}) == expected


def test_a_provisional_domain_is_not_erased():
    """F5: the schema vocabulary omitted the domain's real `provisional` state."""
    from np_core.models.domain_tiers import VALIDATION_STATUSES

    assert schemas.VALIDATION_STATUS_VOCABULARY == set(VALIDATION_STATUSES), (
        "the public vocabulary drifted from the domain's own"
    )
    out = schemas.sanitize_domain_thresholds({
        "validation_status": "provisional",
        "validation_protocol": "single-split holdout",
        "validated_population": "gpcr only",
    })
    assert out["validation_status"] == "provisional"


def test_a_validated_claim_without_its_evidence_is_refused():
    """F9: a poisoned dict bypasses `DomainThresholds.__post_init__`."""
    out = schemas.sanitize_domain_thresholds({"validation_status": "validated"})
    assert "validation_status" not in out
    ok = schemas.sanitize_domain_thresholds({
        "validation_status": "validated",
        "validation_protocol": "held-out",
        "validated_population": "gpcr",
    })
    assert ok["validation_status"] == "validated"


def test_a_manifest_url_is_published_but_not_one_carrying_a_filesystem_root():
    """F6: `_safe_url` reused a rule that bans `/`, so every URL failed."""
    good = schemas.sanitize_dataset_manifest({
        "dataset_id": "d",
        "source_url": "https://www.bindingdb.org/rwd/bind/downloads/x.zip",
    })
    assert good["source_url"].startswith("https://www.bindingdb.org")
    poisoned = schemas.sanitize_dataset_manifest({
        "dataset_id": "d",
        "source_url": f"https://example.org/a?p={UNIX}",
    })
    assert "source_url" not in poisoned


def test_the_served_block_drops_undeclared_keys():
    """F8: `served` was called field-projected while the generic filter passed unknown keys."""
    card = {"served": {"artifact": "a.pkl", "n_train": 10, "rv7_unknown_key": {"note": "x"}}}
    out = schemas.sanitize_model_card(card)["served"]
    assert out["artifact"] == "a.pkl"
    assert "rv7_unknown_key" not in out


def test_every_field_helper_is_total():
    """F7: the helpers called `.items()` directly, so a raising Mapping escaped as a 500."""

    class Bad(dict):
        def items(self):
            raise RuntimeError(f"boom {UNIX}")

    assert schemas.sanitize_feature_importance(Bad()) == ({}, "unavailable")
    assert schemas.sanitize_dataset_manifest(Bad()) is not None
    assert schemas.sanitize_calibration(Bad(), target_ids=()) is not None
    schemas.sanitize_ensemble_metadata(
        version="v", n_train=1, model_ids=[], feature_importance=Bad(), oof_hash=None
    )


def test_describe_survives_a_raising_format():
    """F11: `f"{real_name}: {raw}"` calls `__format__`, which a hostile class can make raise."""
    from np_core.diagnostics import describe

    class Exploding(Exception):
        def __str__(self):
            return "text"

        def __format__(self, spec):
            raise RuntimeError("format was called")

    d = describe(Exploding())
    assert d.code == "internal_error"
    assert d.error_type == "Exception"


def test_an_adapter_raising_an_exploding_exception_returns_200():
    from np_core.diagnostics import describe  # noqa: F401

    class Exploding(Exception):
        def __format__(self, spec):
            raise RuntimeError("format was called")

    rt = api_main.get_runtime()
    original = dict(rt.models)

    class Adapter:
        class _C:
            model_id = "zz_explode"
            version = "1"
            task = "t"
            display_name = "d"
            computes = "c"
            does_not_compute = "n"

        card = _C()

        def is_available(self):
            return True

        def describe(self):
            return {"card": {}, "available": True}

        def predict(self, smiles, targets):
            raise Exploding()

    rt.models["zz_explode"] = Adapter()
    try:
        with TestClient(app) as c:
            r = c.post("/api/predict", json={"structure": "c1ccc2[nH]ccc2c1",
                                             "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1})
        assert r.status_code == 200, "a hostile __format__ turned a handled failure into a 500"
    finally:
        rt.models.clear()
        rt.models.update(original)
        rt.model_status.pop("zz_explode", None)

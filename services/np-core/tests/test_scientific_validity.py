"""Tests for explicit target-level scientific-integrity serving holds."""

import pytest

from np_core.models.base import Prediction
from np_core.api.main import _apply_scientific_validity_holds
from np_core.models.policy import serialize, serialize_audit
from np_core.models.scientific_validity import (
    BLOCKED_MODEL_IDS,
    BLOCKED_TARGET_IDS,
    SCIENTIFIC_VALIDITY_ISSUE,
    ENSEMBLE_META_MODEL_ISSUE,
    TARGET_LABEL_CONTAMINATION,
    scientific_validity_issue_for,
)


def test_all_audited_targets_are_blocked_for_both_label_consuming_models():
    assert len(TARGET_LABEL_CONTAMINATION) == 8
    assert BLOCKED_MODEL_IDS == {"sea_lite", "boosted_target_clf"}
    for target_id in TARGET_LABEL_CONTAMINATION:
        for model_id in BLOCKED_MODEL_IDS:
            assert scientific_validity_issue_for(model_id, target_id) == SCIENTIFIC_VALIDITY_ISSUE


def test_unaffected_pairs_and_unrelated_models_are_not_blocked_by_this_finding():
    assert scientific_validity_issue_for("sea_lite", "TGT_ACHE_HUMAN") is None
    assert scientific_validity_issue_for("boosted_target_clf", "TGT_ACHE_HUMAN") is None
    assert scientific_validity_issue_for("cns_ensemble", "TGT_NTRK2_HUMAN") is None


def test_scientific_validity_hold_withholds_score_but_keeps_local_audit_value():
    prediction = Prediction(
        model_id="boosted_target_clf",
        model_version="1.0.0",
        target_id="TGT_NTRK2_HUMAN",
        score=0.75,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={"scientific_validity_issue": SCIENTIFIC_VALIDITY_ISSUE},
    )

    public = serialize(prediction)
    assert public["abstention"]["abstained"] is True
    assert public["abstention"]["reason"] == "scientific_validity_blocked"
    assert (
        public["abstention"]["detail"]["scientific_validity_issue"]
        == SCIENTIFIC_VALIDITY_ISSUE
    )
    assert public["domain_detail"]["scientific_validity_issue"] == SCIENTIFIC_VALIDITY_ISSUE
    assert public["score"] is None
    assert public["available"] is False

    audit = serialize_audit(prediction)
    assert audit["withheld_value"] == 0.75
    assert audit["audit"]["withheld"] is True


def test_unavailable_prediction_is_not_mislabelled_as_scientifically_blocked():
    prediction = Prediction(
        model_id="boosted_target_clf",
        model_version="1.0.0",
        target_id="TGT_NTRK2_HUMAN",
        score=None,
        score_kind="probability",
        available=False,
        in_domain=None,
        domain_detail={"reason": "target not covered"},
    )
    result = _apply_scientific_validity_holds("boosted_target_clf", [prediction])[0]
    assert "scientific_validity_issue" not in (result.domain_detail or {})


def test_pooled_ensemble_abstains_even_when_runtime_inputs_look_available():
    from np_core.models.ensemble import EnsembleMetaModel

    model = EnsembleMetaModel(model_ids=["sea_lite", "boosted_target_clf"])
    predictions = {
        "sea_lite": Prediction(
            model_id="sea_lite", model_version="1", target_id="TGT_ACHE_HUMAN",
            score=2.4, score_kind="z_score", available=True,
        ),
        "boosted_target_clf": Prediction(
            model_id="boosted_target_clf", model_version="1", target_id="TGT_ACHE_HUMAN",
            score=0.62, score_kind="probability", available=True,
        ),
    }
    result = model.combine(
        target_id="TGT_ACHE_HUMAN",
        predictions=predictions,
        context={"scientific_validity_issue": ENSEMBLE_META_MODEL_ISSUE},
    )
    assert result.abstain is True
    assert result.ensemble_score is None
    assert ENSEMBLE_META_MODEL_ISSUE in result.abstain_reason

def test_ensemble_refuses_target_when_a_base_score_is_scientifically_withheld():
    from np_core.models.ensemble import EnsembleMetaModel

    model = EnsembleMetaModel(model_ids=["sea_lite", "boosted_target_clf"])
    predictions = {
        "sea_lite": Prediction(
            model_id="sea_lite", model_version="1", target_id="TGT_NTRK2_HUMAN",
            score=2.4, score_kind="z_score", available=True,
            domain_detail={"scientific_validity_issue": SCIENTIFIC_VALIDITY_ISSUE},
        ),
        "boosted_target_clf": Prediction(
            model_id="boosted_target_clf", model_version="1", target_id="TGT_NTRK2_HUMAN",
            score=0.62, score_kind="probability", available=True,
        ),
    }
    result = model.combine(target_id="TGT_NTRK2_HUMAN", predictions=predictions, context={})
    assert result.abstain is True
    assert result.ensemble_score is None
    assert SCIENTIFIC_VALIDITY_ISSUE in result.abstain_reason


# ---------------------------------------------------------------------------
# Phase 3.3.8 — the hold must name targets that actually exist
# ---------------------------------------------------------------------------
# Four of the eight ids were originally transcribed without their `_HUMAN` suffix, so the hold
# matched no registry entry and the affected targets stayed fully served. `TGT_PDE4A_HUMAN`
# returned boosted=1.0 while nominally held. These tests fail against that version.


def test_every_held_target_resolves_in_the_registry():
    """An id that matches nothing is a hold that protects nothing."""
    from np_core.api.runtime import get_runtime

    rt = get_runtime()
    assert rt.registry is not None, "registry must be loaded for this check"
    known = {r.target_id for r in rt.registry.records}
    missing = sorted(set(BLOCKED_TARGET_IDS) - known)
    assert not missing, f"held ids with no registry entry: {missing}"


def test_every_held_target_appears_in_the_training_evidence():
    """A held target with no measurements would mean the hold was aimed at the wrong id."""
    import pandas as pd

    a = pd.read_parquet("data/datasets/cns_chembl_v1.activities.parquet")
    present = set(a["target_id"].unique())
    missing = sorted(set(BLOCKED_TARGET_IDS) - present)
    assert not missing, f"held ids with no activity rows: {missing}"


def test_the_suffixless_forms_are_not_silently_used():
    """Guard against re-introducing the truncation: the bare stem must not be a hold key."""
    for stem in ("TGT_GPR55", "TGT_TAAR1", "TGT_PDE4A", "TGT_GRIN2B", "TGT_HCRTR1"):
        assert stem not in TARGET_LABEL_CONTAMINATION, (
            f"{stem} is not a registry id; the hold would never fire"
        )


@pytest.mark.parametrize("target_id", sorted(TARGET_LABEL_CONTAMINATION))
def test_a_held_target_withholds_both_base_models(target_id):
    """End-to-end: a held target must not publish a score for either blocked model."""
    from fastapi.testclient import TestClient

    from np_core.api.main import app

    with TestClient(app) as c:
        r = c.post("/api/profile", json={
            "structure": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "targets": [target_id], "max_targets": 1})
    assert r.status_code == 200, r.text[:200]
    block = next((t for t in (r.json().get("profile") or {}).get("targets") or []
                  if t.get("target_id") == target_id), None)
    assert block is not None, f"{target_id} has no target block"
    for pred in block.get("predictions") or []:
        if pred.get("model_id") not in BLOCKED_MODEL_IDS:
            continue
        assert pred.get("score") is None, (
            f"{target_id} published {pred.get('model_id')}={pred.get('score')} despite the hold"
        )
        assert pred.get("value_withheld") is True
        assert (pred.get("abstention") or {}).get("reason") == "scientific_validity_blocked"


def test_an_unheld_target_still_publishes_a_score():
    """The hold must be narrow: an unaffected target keeps working."""
    from fastapi.testclient import TestClient

    from np_core.api.main import app

    with TestClient(app) as c:
        r = c.post("/api/profile", json={
            "structure": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1})
    block = next((t for t in (r.json().get("profile") or {}).get("targets") or []
                  if t.get("target_id") == "TGT_HTR2A_HUMAN"), None)
    assert block is not None
    assert any(p.get("score") is not None for p in block.get("predictions") or []), (
        "the hold suppressed a target it does not cover"
    )

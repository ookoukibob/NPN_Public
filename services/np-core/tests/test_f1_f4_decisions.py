"""Phase 3.3 decisions F1 and F4 — regression tests.

F1: an adapter-derived value is withheld with the prediction it describes; provenance is internal
code metadata, so a field declaration alone cannot make a value publishable.
F4: a categorical outcome the source declared in `text_value` is not a quantitative measurement,
and the exclusion is applied symmetrically to both classes.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
import np_core.api.schemas as schemas
from np_core.api.main import app
from np_core.data.annotations import (
    CATEGORICAL_NOT_QUANTITATIVE,
    ELIGIBILITY_RULE_VERSION,
    TASK_CATEGORICAL_OUTCOME,
    TASK_GENERIC_BINARY,
    TASK_SCOPES,
    AnnotationClass,
    classify_annotation,
)
from np_core.models.base import Prediction
from np_core.models.policy import serialize

SENTINEL = 0.876543210987


def _withheld(**domain_detail):
    detail = {
        "tier": "out_of_domain",
        "thresholds": {
            "validation_status": "validated",
            "validation_protocol": "t",
            "validated_population": "t",
        },
    }
    detail.update(domain_detail)
    return Prediction(
        model_id="m", model_version="1.0.0", target_id="TGT_HTR1A_HUMAN",
        score=SENTINEL, score_kind="probability", in_domain=False, domain_detail=detail,
    )


# ---------------------------------------------------------------------------
# F1 — adapter-derived values are withheld with their record
# ---------------------------------------------------------------------------


def test_adapter_measurement_duplicating_the_withheld_score_is_withheld():
    """F1 requirement 1: an adapter-derived value is withheld with its prediction."""
    pred = _withheld()
    pred.diagnostics = {"experimental_ki_nM": SENTINEL, "measured_value": SENTINEL}
    out = serialize(pred)
    assert out["score"] is None
    assert out["diagnostics"]["experimental_ki_nM"] is None
    assert out["diagnostics"]["measured_value"] is None
    assert out["diagnostics_status"] == "partial"


def test_derived_diagnostics_cannot_reconstruct_the_score():
    """F1 requirement 5: no combination of published diagnostics recovers the z-score."""
    z, mu, beta = 0.925, 0.2954, 0.1099
    pred = _withheld(
        max_similarity=mu + z * beta, null_mu=mu, null_beta=beta,
        evalue=208.67, n_ligands=343, n_positives=5,
    )
    dd = serialize(pred)["domain_detail"]
    for field in ("max_similarity", "null_mu", "null_beta", "evalue"):
        assert dd.get(field) is None, f"{field} was published for a withheld prediction"
    # A count cannot invert to the score and survives, so the record stays legible.
    assert dd.get("n_ligands") == 343


def test_provenance_is_internal_metadata_not_a_field_declaration():
    """F1 requirement 3: declaring MEASUREMENT is not enough to publish a value.

    `experimental_ki_nM` *is* declared MEASUREMENT in the schema, and is still withheld, because
    the provenance registry — code the adapter cannot write — does not list it.
    """
    assert schemas.EVIDENCE_PROVENANCE_FIELDS == frozenset(), (
        "no prediction-bearing field is evidence-sourced today"
    )
    assert schemas.is_evidence_sourced("diagnostics.experimental_ki_nM") is False
    assert schemas.is_evidence_sourced("domain_detail.max_similarity") is False


def test_the_evidence_registry_is_the_only_way_to_publish_a_withheld_measurement(monkeypatch):
    """F1 requirement 2 + 3, keyed on the **full path**, not the field's basename.

    There is no evidence-sourced field on the prediction wire today, so this exercises the gate
    rather than pretending a field exists. It also pins the Phase 3.3.1 correction: registering
    one path must not authorise a same-named field in a different container.
    """
    monkeypatch.setattr(
        schemas, "EVIDENCE_PROVENANCE_FIELDS", frozenset({"diagnostics.independent_measurement"})
    )
    # Exact path only.
    assert schemas.is_evidence_sourced("diagnostics.independent_measurement") is True
    # Index-insensitive within one container, so one registration covers a list's elements.
    assert schemas.is_evidence_sourced("diagnostics.independent_measurement[0]") is True
    # Same basename, different container: NOT authorised.
    assert schemas.is_evidence_sourced("domain_detail.independent_measurement") is False
    assert schemas.is_evidence_sourced("domain_detail.nested.independent_measurement") is False
    # A different field entirely.
    assert schemas.is_evidence_sourced("diagnostics.experimental_ki_nM") is False
    # Empty registry: nothing is publishable.
    monkeypatch.setattr(schemas, "EVIDENCE_PROVENANCE_FIELDS", frozenset())
    assert schemas.is_evidence_sourced("diagnostics.independent_measurement") is False


def test_path_normalisation_strips_indices_but_keeps_containers():
    assert schemas.normalize_path("$.diagnostics.a[0].b[12].c") == "diagnostics.a.b.c"
    assert schemas.normalize_path("a[0]") == "a"
    assert schemas.normalize_path("a.b") == "a.b"


def test_an_unknown_optional_diagnostic_does_not_fail_a_valid_response():
    """F1 requirement 8: quarantine, not whole-response failure."""
    pred = _withheld()
    pred.diagnostics = {"my_score_v2": SENTINEL, "unknown_block": {"x": 1}}
    out = serialize(pred)
    assert out["abstention"]["abstained"] is True  # withheld for the domain reason
    assert out["target_id"] == "TGT_HTR1A_HUMAN"
    assert out["diagnostics_status"] == "partial"
    assert "my_score_v2" not in str(out)


def test_an_invalid_core_prediction_is_still_refused():
    """F1 requirement 9: unverifiable provenance still withholds."""
    pred = Prediction(
        model_id="", model_version="1", target_id="TGT_HTR1A_HUMAN",
        score=0.4, score_kind="probability",
    )
    out = serialize(pred)
    assert out["available"] is False
    assert out.get("failure_kind") is not None or out["score"] is None


def test_every_prediction_bearing_route_applies_the_same_rule():
    """F1 requirement: all affected API routes."""
    with TestClient(app) as c:
        for route, body in (
            ("/api/predict", {"structure": "c1ccc2[nH]ccc2c1",
                              "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1}),
            ("/api/profile", {"structure": "c1ccc2[nH]ccc2c1",
                              "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1}),
            ("/api/report", {"structure": "c1ccc2[nH]ccc2c1",
                             "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1}),
        ):
            r = c.post(route, json=body)
            assert r.status_code == 200
            assert "my_score_v2" not in r.text


# ---------------------------------------------------------------------------
# F4 — categorical outcomes are not quantitative labels, symmetrically
# ---------------------------------------------------------------------------


def _record(text_value, *, value=None, assay="CHEMBL_A", **extra):
    rec = {
        "activity_id": 1,
        "text_value": text_value,
        "standard_value": value,
        "standard_relation": None,
        "assay_chembl_id": assay,
    }
    rec.update(extra)
    return rec


@pytest.mark.parametrize("outcome", ["Not Active", "Active"])
def test_a_value_less_categorical_outcome_is_excluded_from_quantitative_training(outcome):
    """F4's decision, and its symmetry — the defect was that only one side was excluded."""
    res = classify_annotation(_record(outcome), task_scope=TASK_GENERIC_BINARY)
    assert res.eligible is False
    assert res.exclusion_reason == CATEGORICAL_NOT_QUANTITATIVE


def test_both_categorical_classes_get_identical_treatment():
    neg = classify_annotation(_record("Not Active"), task_scope=TASK_GENERIC_BINARY)
    pos = classify_annotation(_record("Active"), task_scope=TASK_GENERIC_BINARY)
    assert neg.exclusion_reason == pos.exclusion_reason == CATEGORICAL_NOT_QUANTITATIVE
    assert neg.label_eligibility.rule_id != pos.label_eligibility.rule_id
    assert all(ELIGIBILITY_RULE_VERSION in r.label_eligibility.rule_id
               for r in (neg, pos))


@pytest.mark.parametrize("outcome", ["Not Active", "Active"])
def test_a_categorical_outcome_is_eligible_for_the_categorical_benchmark(outcome):
    """F4: a separate categorical benchmark may use them, symmetrically."""
    res = classify_annotation(_record(outcome), task_scope=TASK_CATEGORICAL_OUTCOME)
    assert res.eligible is True
    assert res.exclusion_reason is None


def test_the_categorical_benchmark_requires_an_assay():
    res = classify_annotation(_record("Not Active", assay=None),
                              task_scope=TASK_CATEGORICAL_OUTCOME)
    assert res.eligible is False
    assert "assay_not_identified" in res.label_eligibility.exclusion_reasons


def test_a_record_with_both_a_text_outcome_and_a_number_is_conflicting():
    """Any text outcome alongside a numeric measurement is `conflicting_evidence` (Rule D).

    It is therefore ineligible for both scopes — more conservative than F4's exclusion, and the
    reason the categorical benchmark also requires `VALUE` empty.
    """
    res = classify_annotation(_record("Not Active", value=500.0),
                              task_scope=TASK_CATEGORICAL_OUTCOME)
    assert res.eligible is False
    assert res.annotation_class is AnnotationClass.CONFLICTING_EVIDENCE
    assert res.exclusion_reason == "conflicting_source_fields"


def test_a_numeric_categorical_outcome_stays_eligible_for_quantitative_training():
    """The complement: with a measurement it *is* quantitative and is not excluded by F4."""
    res = classify_annotation(_record("Not Active", value=500.0),
                              task_scope=TASK_GENERIC_BINARY)
    assert res.exclusion_reason != CATEGORICAL_NOT_QUANTITATIVE


# ---------------------------------------------------------------------------
# F4 — the qualification framework covers every category and every scope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", TASK_SCOPES)
@pytest.mark.parametrize("cls", list(AnnotationClass))
def test_every_class_in_every_scope_has_an_explicit_verdict(cls, scope):
    """No class/scope pair may fall through to an unexamined 'eligible' default."""
    from np_core.data.annotations import _eligibility_for

    elig = _eligibility_for(
        cls, task_scope=scope, source=type(
            "_S", (), {"standard_value": None, "text_value": None,
                       "standard_text_value": None, "assay_chembl_id": None})()
        , reason="test",
    )
    assert elig.rule_id.startswith(ELIGIBILITY_RULE_VERSION)
    assert elig.rule_id.endswith(scope)
    assert cls.value in elig.rule_id
    # A verdict must carry a reason whenever it refuses.
    if not elig.eligible:
        assert elig.exclusion_reason


@pytest.mark.parametrize("cls", list(AnnotationClass))
def test_no_outcome_classes_are_never_eligible(cls):
    """Classes that assert no usable outcome are ineligible in every scope."""
    from np_core.data.annotations import _NO_OUTCOME, _eligibility_for

    if cls not in _NO_OUTCOME:
        pytest.skip("not a no-outcome class")
    for scope in TASK_SCOPES:
        elig = _eligibility_for(
            cls, task_scope=scope,
            source=type("_S", (), {"standard_value": None, "text_value": None,
                                   "standard_text_value": None, "assay_chembl_id": None})(),
            reason="test",
        )
        assert elig.eligible is False, f"{cls.value} became eligible in {scope}"


def test_an_unregistered_class_is_refused():
    """F4: unknown categories default to ineligible."""
    from np_core.data.annotations import _eligibility_for

    elig = _eligibility_for(
        "some_future_class",  # type: ignore[arg-type]
        task_scope=TASK_GENERIC_BINARY,
        source=type("_S", (), {"standard_value": None, "text_value": None,
                               "standard_text_value": None, "assay_chembl_id": None})(),
        reason="test",
    )
    assert elig.eligible is False
    assert elig.exclusion_reason == "annotation_class_not_registered_for_eligibility"


def test_a_comment_cannot_manufacture_a_primary_categorical_outcome():
    """F4: `ACTIVITY_COMMENT` must never independently produce a `text_value` outcome."""
    rec = {
        "activity_id": 9,
        "activity_comment": "Not Active",
        "text_value": None,
        "standard_text_value": None,
        "standard_value": None,
        "standard_relation": None,
        "assay_chembl_id": "CHEMBL_A",
    }
    res = classify_annotation(rec, task_scope=TASK_CATEGORICAL_OUTCOME)
    assert res.eligible is False
    assert "no_primary_text_outcome" in res.label_eligibility.exclusion_reasons
    assert res.source.text_value is None, "the source field must not be invented"


def test_a_value_less_inactive_record_is_not_converted_into_a_measurement():
    """F4: preserve the record; do not invent a numeric value."""
    rec = _record("Not Active")
    res = classify_annotation(rec, task_scope=TASK_GENERIC_BINARY)
    assert res.source.standard_value is None
    assert res.activity_comment_raw is None
    assert res.source.text_value == "Not Active"

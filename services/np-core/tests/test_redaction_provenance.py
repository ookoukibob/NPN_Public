"""Phase 3.3 regression tests: the release boundary is a declared type (R7, R9) and the label
taxonomy's cardinal rule.

R7's rule used to be "a prediction is withheld by field name from an allow-list, and a name that
is not on the list is published and reported". That is a blocklist, and a blocklist fails open —
measured: ``diagnostics={"my_score_v2": 0.4}`` reached the client with the withheld number in
it. The release decision is now the **declared schema** in `np_core.api.schemas`:

* a field is released because the schema names it and gives it a kind;
* a :data:`PREDICTION_SCORE` is withheld when the policy abstained on a value;
* a :data:`MEASUREMENT` is released unconditionally, even at the withheld value;
* an undeclared field is quarantined (absent + audited + ``diagnostics_status: "partial"``).

So the tests here are about *declared kinds* and behaviour, not about a name list. R9 (a forged
caller context cannot override the structured domain gate) and the policy-route agreement live
in `test_release_boundary.py` and `test_policy_consistency.py`; this file holds what is new:

* which declared kinds exist, and that a prediction slot and a measurement cannot be the same
  field;
* the audit channel, which now reports instead of deleting — detection, not release;
* the label taxonomy's cardinal rules — `unknown` never becomes `inactive`, and `inactive` never
  becomes a positive.
"""

from __future__ import annotations

import pytest

from np_core.api import schemas
from np_core.models.base import Prediction
from np_core.models.policy import (
    DERIVED_SCORE_FIELDS,
    find_audit_channel_violations,
    serialize,
)


def _withheld(score: float, **detail) -> Prediction:
    return Prediction(
        model_id="m",
        model_version="1.0.0",
        target_id="TGT_HTR2A_HUMAN",
        score=score,
        score_kind="probability",
        in_domain=False,
        domain_detail={
            "tier": "out_of_domain",
            "thresholds": {
                "validation_status": "validated",
                "validation_protocol": "t",
                "validated_population": "t",
            },
            **detail,
        },
    )


# ---------------------------------------------------------------------------
# R7 — the boundary is a declared type, never a name pattern or a value comparison
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "schema,field",
    [
        (schemas.PREDICTION_SCHEMA, "score"),
        (schemas.DOMAIN_DETAIL_SCHEMA, "model_score"),
        (schemas.PER_FOLD_SCHEMA, "score"),
        (schemas.ENSEMBLE_SCHEMA, "ensemble_score"),
        (schemas.ENSEMBLE_CONTRIBUTION_SCHEMA, "raw_score"),
        (schemas.ENSEMBLE_CONTRIBUTION_SCHEMA, "calibrated_score"),
        (schemas.MECHANISM_EVIDENCE_SCHEMA, "score"),
        (schemas.SUMMARY_ENTRY_SCHEMA, "ensemble_score"),
    ],
)
def test_these_fields_are_declared_as_prediction_slots(schema, field):
    """A prediction slot is a *declared kind*, not a name that looks like a score.

    The previous version of this test asserted membership of a hand-maintained allow-list
    (`PREDICTION_VALUE_FIELDS`) plus a `m_<model>_score` suffix rule. Neither is the release
    decision any more: the schema declares each slot, so adding one is a deliberate edit to a
    declared shape.
    """
    assert schemas.declared_kind(schema, field) == schemas.PREDICTION_SCORE


@pytest.mark.parametrize(
    "schema,field",
    [
        (schemas.DIAGNOSTICS_SCHEMA, "experimental_ki_nM"),
        (schemas.DIAGNOSTICS_SCHEMA, "experimental_ic50_nM"),
        (schemas.DIAGNOSTICS_SCHEMA, "experimental_kd_nM"),
        (schemas.DIAGNOSTICS_SCHEMA, "measured_value"),
        (schemas.DIAGNOSTICS_SCHEMA, "reference_affinity"),
        (schemas.PER_FOLD_SCHEMA, "auc"),
        (schemas.DOMAIN_DETAIL_SCHEMA, "max_similarity"),
        (schemas.DOMAIN_DETAIL_SCHEMA, "null_mu"),
        (schemas.DOMAIN_DETAIL_SCHEMA, "null_beta"),
        (schemas.VALIDATION_METRICS_SCHEMA, "ece_raw"),
        (schemas.VALIDATION_METRICS_SCHEMA, "roc_auc_raw"),
        (schemas.DIMENSION_SCHEMA, "score"),
        (schemas.CNS_DESCRIPTORS_SCHEMA, "score"),
        (schemas.CNS_COMPONENT_SCHEMA, "score"),
        (schemas.EXPERIMENTAL_SCHEMA, "value"),
        (schemas.DOMAIN_CHECK_SCHEMA, "value"),
        (schemas.ASSESSMENT_SCHEMA, "evidence_strength"),
    ],
)
def test_these_fields_are_declared_as_measurements(schema, field):
    """The complement, and the whole point of the typed boundary.

    Two over-reaches were found and removed under the old rules: deleting any scalar
    *numerically equal* to the withheld score destroyed an experimental Ki of 0.4 alongside a
    withheld probability of 0.4; matching any name ending `_score` destroyed `quality_score`,
    `confidence_score`, `docking_score`, `assay_score` and `evidence_score`.

    Both are the same error — deciding what is secret from the wrong evidence. A measurement is
    a declared kind now, and its number is never the release decision.
    """
    assert schemas.declared_kind(schema, field) == schemas.MEASUREMENT


def test_adapter_measurements_are_withheld_with_the_record_they_belong_to():
    """`withheld score = 1.0`, adapter diagnostics also 1.0 — the adapter is not evidence.

    The original form of this test asserted these survived *because* the value happened to equal
    the score. A Phase 3.3 review showed the opposite is required: these fields are written by the
    adapter, the same component whose output the policy refused, so publishing them re-publishes
    the withheld number. Measured then: a withheld `0.8765…` reappeared at
    `diagnostics.experimental_ki_nM` and `diagnostics.measured_value`.

    Genuine experimental measurements come from the evidence store (`/api/profile`), not from
    `Prediction.diagnostics`, and are unaffected.
    """
    pred = _withheld(
        1.0,
        max_similarity=1.0,
        n_ligands=1,
        evalue_definition="n_ligands * P(M > max_sim) under the fitted null",
    )
    pred.diagnostics = {
        "experimental_ki_nM": 1.0,
        "measured_value": 1.0,
        "reference_affinity": 1.0,
    }
    out = serialize(pred)
    diag = out["diagnostics"]
    assert out["score"] is None
    for field in ("experimental_ki_nM", "measured_value", "reference_affinity"):
        assert diag[field] is None, f"{field} was published for a withheld record"
    # Identity and counts are not adapter predictions and still survive.
    assert out["target_id"] is not None
    assert out["model_version"] is not None


def test_identity_survives_every_representation_of_the_same_value():
    """Integer, float and near-float forms of the withheld value must not eat identifiers."""
    for score in (1, 1.0, 0.0, 0, 0.5, 1e-9):
        out = serialize(_withheld(float(score)))
        assert out["target_id"] == "TGT_HTR2A_HUMAN", f"target lost for score={score!r}"
        assert out["model_version"] == "1.0.0", f"version lost for score={score!r}"
        assert out["policy_version"] is not None


def test_several_models_producing_the_same_score_all_withhold():
    """Two predictions with an identical score must both be withheld, independently."""
    a = _withheld(0.4)
    b = Prediction(
        model_id="other", model_version="1", target_id="TGT_HTR2A_HUMAN",
        score=0.4, score_kind="probability", in_domain=False,
        domain_detail={
            "tier": "out_of_domain",
            "thresholds": {"validation_status": "validated",
                           "validation_protocol": "t", "validated_population": "t"},
        },
    )
    for p in (a, b):
        assert serialize(p)["score"] is None


def test_a_nested_measurement_in_a_list_of_diagnostic_objects_is_withheld_with_the_record():
    """A declared shape inside a list follows the same rule as the record it belongs to."""
    pred = _withheld(0.4)
    pred.diagnostics = {
        "per_fold": [
            {"fold": "0", "auc": 0.4, "score": 0.4},
            {"fold": "1", "auc": 0.55, "score": 0.11},
        ],
    }
    diag = serialize(pred)["diagnostics"]
    # Adapter-supplied numbers are not released for a withheld record.
    assert [entry["auc"] for entry in diag["per_fold"]] == [None, None]
    assert [entry["score"] for entry in diag["per_fold"]] == [None, None]
    # The structure survives, so a reader still sees two folds.
    assert [entry["fold"] for entry in diag["per_fold"]] == ["0", "1"]


def test_a_derived_score_field_is_withheld_with_a_marker():
    """`evalue` is invertible to the withheld z-score, so it goes — visibly."""
    pred = _withheld(2.94, evalue=208.67, max_similarity=0.41, null_mu=0.28, null_beta=0.045)
    dd = serialize(pred)["domain_detail"]
    assert "evalue" not in dd, "an invertible derived quantity was published"
    assert dd["evalue_withheld_by_policy"] is True, (
        "the removal must be visible, not silent"
    )
    # The reconstruction inputs are adapter-supplied too, so they are withheld as well: keeping
    # `max_similarity`, `null_mu` and `null_beta` while dropping `evalue` would leave
    # z = (max_sim - mu) / beta exactly recoverable. Measured: 0.0 error.
    assert dd["max_similarity"] is None
    assert dd["null_mu"] is None
    assert dd["null_beta"] is None


def test_every_derived_score_field_is_declared_with_the_derived_kind():
    """`DERIVED_SCORE_FIELDS` and the schema must agree, in both directions.

    The set is the R3 decision ("do not publish a function of the withheld value"); the schema
    is what enforces it. If a name is added to one and not the other, this fails rather than
    silently publishing an invertible quantity.
    """
    declared = {
        spec.name
        for spec in schemas.DOMAIN_DETAIL_SCHEMA
        if spec.kind == schemas.DERIVED_FROM_SCORE
    }
    assert declared == set(DERIVED_SCORE_FIELDS), (
        f"schema declares {sorted(declared)} as derived; policy lists "
        f"{sorted(DERIVED_SCORE_FIELDS)}"
    )


def test_the_audit_channel_still_flags_a_value_in_an_unexpected_field():
    """Detection replaces deletion for a name the schema does not declare.

    The detector is not the release path — the schema removed the field — but an operator still
    needs to know an adapter wrote a prediction-named value somewhere odd, because that is a
    defect in the adapter rather than a boundary failure.
    """
    pred = _withheld(0.9876543)
    out = serialize(pred)
    out["diagnostics"]["shap_activity"] = 0.9876543
    violations = find_audit_channel_violations(out, 0.9876543)
    assert violations, (
        "a withheld value written into an unexpected field must be reported, even though it is "
        "not on the release path"
    )


def test_no_value_ever_raises_during_a_clean_response():
    """A clean withheld response reports no violations."""
    out = serialize(_withheld(0.9876543, max_similarity=0.2))
    assert find_audit_channel_violations(out, 0.9876543) == []


def test_every_declared_block_covers_the_keys_its_source_produces():
    """A declared shape must not silently under-cover the object it releases.

    Fail-closed has a failure mode of its own: a schema that forgets a key *quarantines* real
    data instead of publishing it. That is the safe direction, but it must be loud, so each
    declared block is reconciled against the `to_dict()` it releases. Adding a field to
    `ExperimentalEvidence` therefore fails here rather than quietly disappearing from responses.
    """
    from np_core.evidence.model import ExperimentalEvidence

    declared = {spec.name for spec in schemas.EXPERIMENTAL_SCHEMA}
    produced = set(ExperimentalEvidence.__dataclass_fields__)
    assert produced <= declared, (
        f"ExperimentalEvidence produces {sorted(produced - declared)} which the schema would "
        "quarantine"
    )

    # The same check for the artifact's served metric block. Skipped when no artifact is
    # installed, because the vocabulary comes from the artifact rather than from the code.
    import pytest as _pytest

    try:
        from np_core.api.runtime import get_runtime

        rt = get_runtime()
        models = getattr(rt.models.get("boosted_target_clf"), "models", None) or {}
        served = set(next(iter(models.values())).served_metrics()) if models else set()
    except Exception:  # pragma: no cover - environment without the trained artifact
        served = set()
    if not served:
        _pytest.skip("no fitted artifact on this checkout")
    declared_metrics = {spec.name for spec in schemas.VALIDATION_METRICS_SCHEMA}
    assert served <= declared_metrics, (
        f"the artifact serves {sorted(served - declared_metrics)}, which the schema would "
        "quarantine"
    )


def test_no_declared_field_is_both_a_prediction_and_a_measurement():
    """A field cannot be released as a measurement and withheld as a prediction.

    The old test compared two hand-maintained frozensets. This walks every declared shape, so a
    new schema cannot introduce the contradiction between them.
    """
    contradictions: list[str] = []

    def walk(schema, label: str) -> None:
        kinds: dict[str, set[str]] = {}
        for spec in schema:
            kinds.setdefault(spec.name, set()).add(spec.kind)
            if spec.nested:
                walk(spec.nested, f"{label}.{spec.name}")
        for name, seen in kinds.items():
            if schemas.PREDICTION_SCORE in seen and schemas.MEASUREMENT in seen:
                contradictions.append(f"{label}.{name}")

    for label, schema in (
        ("PREDICTION_SCHEMA", schemas.PREDICTION_SCHEMA),
        ("DOMAIN_DETAIL_SCHEMA", schemas.DOMAIN_DETAIL_SCHEMA),
        ("DIAGNOSTICS_SCHEMA", schemas.DIAGNOSTICS_SCHEMA),
        ("ENSEMBLE_SCHEMA", schemas.ENSEMBLE_SCHEMA),
        ("MECHANISM_EVIDENCE_SCHEMA", schemas.MECHANISM_EVIDENCE_SCHEMA),
    ):
        walk(schema, label)
    assert not contradictions, f"declared as both kinds: {contradictions}"


# ---------------------------------------------------------------------------
# Label taxonomy — the cardinal rules from label-integrity-finding.md §5
# ---------------------------------------------------------------------------


def test_the_audit_script_classifies_inactive_comments_without_substring_matching():
    """`'active'` is a substring of `'inactive'`; substring matching would invert the audit."""
    import importlib.util
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "_label_audit", root / "scripts" / "audit_label_integrity.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["_label_audit"] = module
    spec.loader.exec_module(module)

    assert module._is_inactive("inactive")
    assert module._is_inactive("Not Active")
    assert module._is_inactive("Inactive")
    assert module._is_inactive("inactive at 300 uM, about 10% block")
    # The critical negatives:
    assert not module._is_inactive("active")
    assert not module._is_inactive("Active")
    assert not module._is_inactive("Not Determined")
    assert not module._is_inactive("No data")
    assert not module._is_inactive("inconclusive")


def test_not_determined_is_not_a_negative_class():
    """`Not Determined`, `No data`, `Not Tested` must never become negatives."""
    import importlib.util
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "_label_audit2", root / "scripts" / "audit_label_integrity.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["_label_audit2"] = module
    spec.loader.exec_module(module)

    for uncertain in ("Not Determined", "No data", "Not Tested", "inconclusive"):
        assert uncertain.strip().lower() in module.NON_ACTIVE_COMMENTS
        assert not module._is_inactive(uncertain), (
            f"{uncertain!r} was classified inactive; it is unknown, not a negative"
        )

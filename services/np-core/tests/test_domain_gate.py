"""The domain gate: three facts, three fields, one predicate.

Phase 3.2. `EnsembleMetaModel.combine` used to read
``context["applicability_in_domain"] is False`` as grounds for refusing to publish. One
boolean was carrying three different facts — what the domain observed, whether the thresholds
behind that observation were validated, and whether the ensemble may withhold — and the
ensemble was answering the third from the first two collapsed together. Consequences: a
`marginal` observation (which is `False`) triggered ensemble abstention that
`AbstentionPolicy(abstain_on_marginal=False)` does not use, and an `unvalidated`
`out_of_domain` triggered it too, though the single-model policy only warns. The base model
presented a number and the ensemble refused to, one layer up, about the same molecule.

Phase 3.1 measured the tempting "fix" — making `marginal` in-domain — and it loosened the
safety gate (published ensemble scores 1 → 6 of 120 pairs). So the tests below pin the
narrow direction: the gate may only withhold on an explicit `validated` + `out_of_domain`,
aggregation may only ever refuse more, and the stacker's feature vector must not move.

The mutation proofs live in `scripts/_mutation_probe_domain_gate.py` and are reported in
`docs/validation/agent-a-phase-3.2-notes.md`; each of the five mutations listed there is
caught by a named test in this file.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from np_core.models.applicability import (
    ApplicabilityAssessment,
    DomainCheck,
    assess_applicability,
    derive_applicability,
)
from np_core.models.base import Prediction
from np_core.models.domain_gate import (
    RULE_MIXED_TARGETS,
    RULE_NO_EXCLUSION,
    RULE_NO_INFORMATION,
    RULE_NO_MODEL_REPORTED,
    RULE_OUT_NOT_VALIDATED,
    RULE_VALIDATED_EXCLUSION,
    TIER_IN,
    TIER_MARGINAL,
    TIER_OUT,
    TIER_UNKNOWN,
    VALIDATION_PROVISIONAL,
    VALIDATION_UNKNOWN,
    VALIDATION_UNVALIDATED,
    VALIDATION_VALIDATED,
    DomainGateInput,
    DomainGateVerdict,
    aggregate_domain_gate,
    domain_gate_eligible,
    normalize_tier,
    normalize_validation_status,
)
from np_core.models.ensemble import EnsembleMetaModel

#: The exact feature-name list `_feature_vector` produced before Phase 3.2. Frozen as a
#: literal, not computed, so any change to the stacker's inputs fails here instead of
#: silently reinterpreting a fitted artifact.
FEATURE_NAMES_BASELINE = [
    "m_sea_score",
    "m_sea_present",
    "m_sea_in_domain",
    "m_boosted_score",
    "m_boosted_present",
    "m_boosted_in_domain",
    "model_spread",
    "n_models_present",
    "n_training_ligands",
    "n_training_ligands_missing",
    "max_similarity_to_ligands",
    "max_similarity_to_ligands_missing",
    "log1p_n_ligands",
    "family_gpcr",
    "family_transporter",
    "family_ion_channel",
    "family_enzyme",
    "target_in_training",
]

#: Every status a stored artifact could plausibly carry, including the malformed ones.
ALL_STATUSES = (
    VALIDATION_VALIDATED,
    VALIDATION_PROVISIONAL,
    VALIDATION_UNVALIDATED,
    VALIDATION_UNKNOWN,
    None,
    "",
    "Validated",           # case fold: same claim, still validated
    "VALIDATED",
    "valid",               # unrecognised
    "true",
    "yes",
    "1",
    0,
    1,
    True,
    False,
    [],
    {},
    3.5,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def gate_input(model_id="sea", tier=TIER_OUT, status=VALIDATION_VALIDATED, target="TGT",
               source=None):
    return DomainGateInput(
        target_id=target, model_id=model_id, tier=tier,
        validation_status=status, thresholds_source=source,
    )


def pred(model_id="sea", *, tier=None, status=None, in_domain=None, available=True,
         score=0.5, kind="z_score", source="test thresholds", target="TGT"):
    detail = {}
    if tier is not None:
        detail["tier"] = tier
    if status is not None or tier is not None:
        detail["thresholds"] = {
            "validation_status": status,
            "source": source,
            "validation_protocol": None,
        }
    return Prediction(
        model_id=model_id, model_version="1", target_id=target,
        score=score, score_kind=kind, in_domain=in_domain,
        domain_detail=detail, available=available,
    )


def fitted_ensemble(model_ids=("sea",), seed=0, n=400):
    """A fitted stacker whose feature vector comes from its own builder.

    Fitting through `build_features` rather than hand-built columns keeps this test honest
    about the shape the artifact was trained on.
    """
    rng = np.random.default_rng(seed)
    m = EnsembleMetaModel(model_ids=list(model_ids))
    rows, y = [], []
    for _ in range(n):
        truth = int(rng.integers(0, 2))
        preds = {
            mid: Prediction(
                model_id=mid, model_version="1", target_id="T",
                score=float(truth + rng.normal(0, 0.6)), score_kind="z_score",
                in_domain=True,
            )
            for mid in model_ids
        }
        x, names, _ = m.build_features(
            target_id="T", predictions=preds,
            context={"n_training_ligands": 50, "target_family": "gpcr"},
        )
        rows.append(x)
        y.append(truth)
    m.fit(np.array(rows), np.array(y, dtype=float), feature_names=names)
    return m


def combine_with(m, context, *, model_ids=("sea",), provenance=None):
    """Run `combine` with a wide disagreement band so only the domain gate can abstain.

    `provenance` controls whether the predictions carry their own `domain_detail`. Phase 3.2.2
    (R9) made prediction provenance authoritative and the caller's context a fallback, so a
    test that wants to exercise the *caller* path must leave `provenance=None`, and a test that
    wants the *authoritative* path must set it.
    """
    preds = {
        mid: Prediction(
            model_id=mid, model_version="1", target_id="T",
            score=0.4, score_kind="probability", in_domain=True,
            **({"domain_detail": dict(provenance)} if provenance is not None else {}),
        )
        for mid in model_ids
    }
    return m.combine(
        target_id="T", predictions=preds, context=dict(context), abstain_spread=10.0,
    )


# ---------------------------------------------------------------------------
# 1. The eligibility table — the single predicate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [VALIDATION_VALIDATED, VALIDATION_PROVISIONAL, VALIDATION_UNVALIDATED,
     VALIDATION_UNKNOWN, None, "garbage"],
)
def test_in_domain_is_never_eligible(status):
    """Being inside the domain is not grounds for withholding, whatever the status says."""
    assert domain_gate_eligible(TIER_IN, status) is False


@pytest.mark.parametrize(
    "status",
    [VALIDATION_VALIDATED, VALIDATION_PROVISIONAL, VALIDATION_UNVALIDATED,
     VALIDATION_UNKNOWN, None],
)
def test_marginal_is_never_eligible_even_when_validated(status):
    """The Phase 3.1 trap, pinned at the predicate.

    `marginal` is a warning. `AbstentionPolicy(abstain_on_marginal=False)` presents the score,
    so an ensemble that withheld here would contradict the layer below it. Making marginal
    eligible — or in-domain — is the forbidden fix.
    """
    assert domain_gate_eligible(TIER_MARGINAL, status) is False


@pytest.mark.parametrize(
    "status", [VALIDATION_PROVISIONAL, VALIDATION_UNVALIDATED, VALIDATION_UNKNOWN, None, ""]
)
def test_out_of_domain_without_validation_is_not_eligible(status):
    """An exclusion from thresholds with no measured error rate is a caveat, not a veto."""
    assert domain_gate_eligible(TIER_OUT, status) is False


@pytest.mark.parametrize("tier", [TIER_UNKNOWN, None, "", "nonsense"])
def test_unknown_domain_is_not_eligible(tier):
    assert domain_gate_eligible(tier, VALIDATION_VALIDATED) is False


def test_only_validated_out_of_domain_is_eligible():
    """Exactly one row of the table, asserted from both sides."""
    assert domain_gate_eligible(TIER_OUT, VALIDATION_VALIDATED) is True

    eligible_cells = [
        (tier, status)
        for tier in (TIER_IN, TIER_MARGINAL, TIER_OUT, TIER_UNKNOWN, None, "", "junk")
        for status in ALL_STATUSES
        if domain_gate_eligible(tier, status)
    ]
    assert eligible_cells == [(TIER_OUT, VALIDATION_VALIDATED)] + [
        (TIER_OUT, s) for s in ("Validated", "VALIDATED")
    ], "only a validated out-of-domain observation may licence withholding"


@pytest.mark.parametrize(
    "tier,status",
    [
        ("outside", VALIDATION_VALIDATED),
        ("out-of-domain", VALIDATION_VALIDATED),
        ("out of domain", VALIDATION_VALIDATED),
        ("OUT", VALIDATION_VALIDATED),
        (1, VALIDATION_VALIDATED),
        (True, VALIDATION_VALIDATED),
        ([TIER_OUT], VALIDATION_VALIDATED),
        (0.5, VALIDATION_VALIDATED),
    ],
)
def test_unrecognised_tier_tokens_are_unknown_and_not_eligible(tier, status):
    """Never fail open: an unknown spelling is not an exclusion."""
    assert normalize_tier(tier) == TIER_UNKNOWN
    assert domain_gate_eligible(tier, status) is False


@pytest.mark.parametrize(
    "status", ["valid", "true", "yes", "1", 1, True, 0, False, [], {}, 3.5, " validated_"]
)
def test_unrecognised_status_tokens_are_unknown_and_not_eligible(status):
    """A token that merely resembles `validated` is not a validation."""
    assert normalize_validation_status(status) == VALIDATION_UNKNOWN
    assert domain_gate_eligible(TIER_OUT, status) is False


def test_non_boolean_truthy_values_do_not_look_validated():
    """`True` as a status is a type error in the artifact, not a claim of validation."""
    assert normalize_validation_status(True) == VALIDATION_UNKNOWN
    assert domain_gate_eligible(TIER_OUT, True) is False


def test_status_and_tier_are_normalised_not_invented():
    assert normalize_tier("  out_of_domain  ") == TIER_OUT
    assert normalize_validation_status("  VALIDATED ") == VALIDATION_VALIDATED
    # Normalisation may only tighten: it never turns a non-exclusion into an exclusion.
    assert domain_gate_eligible("  marginal ", "  VALIDATED ") is False


# ---------------------------------------------------------------------------
# 2. Aggregation — conservative in both directions
# ---------------------------------------------------------------------------


def test_zero_inputs_is_no_information():
    """Absence is not evidence. No model, no verdict, no withholding."""
    v = aggregate_domain_gate([])
    assert v.eligible is False
    assert v.tier == TIER_UNKNOWN
    assert v.validation_status == VALIDATION_UNKNOWN
    assert v.rule == RULE_NO_INFORMATION
    assert v.contributing_models == {}
    assert "absence" in (v.reason or "").lower()


def test_models_that_reported_nothing_are_not_models_that_found_it_inside():
    """A model with no domain attached contributes nothing and licenses nothing."""
    v = aggregate_domain_gate([gate_input("sea", tier=None, status=None)])
    assert v.eligible is False
    assert v.tier == TIER_UNKNOWN
    assert v.validation_status == VALIDATION_UNKNOWN
    assert v.rule == RULE_NO_MODEL_REPORTED
    assert "sea" in v.contributing_models


def test_eligibility_is_a_disjunction_across_models():
    """One model's validated exclusion stands on its own thresholds."""
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_IN, VALIDATION_VALIDATED),
    ])
    assert v.eligible is True
    assert v.tier == TIER_OUT
    assert v.rule == RULE_VALIDATED_EXCLUSION
    assert v.validation_status == VALIDATION_VALIDATED


def test_one_model_validated_status_does_not_transfer_to_another():
    """The status is per-model. A validated model does not validate its neighbour's rule.

    `boosted` validated its thresholds and found the molecule *inside*. `sea` found it
    *outside* on thresholds it never validated. The ensemble must not borrow `boosted`'s
    validation to withhold on `sea`'s exclusion — that would attribute one model's measured
    error rate to a rule it does not describe.
    """
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_UNVALIDATED),
        gate_input("boosted", TIER_IN, VALIDATION_VALIDATED),
    ])
    assert v.eligible is False
    assert v.tier == TIER_OUT
    assert v.rule == RULE_OUT_NOT_VALIDATED
    # And the aggregate status is not upgraded by the validated contributor either.
    assert v.validation_status == VALIDATION_UNVALIDATED
    assert "does not transfer" not in (v.reason or "")  # no eligible verdict, no transfer note


def test_validated_exclusion_survives_an_unvalidated_neighbour():
    """The mirror case: eligibility by disjunction, status by minimum.

    `sea`'s exclusion is validated, so the ensemble may withhold; `boosted`'s tier came from
    unvalidated thresholds, so the aggregate status is `unvalidated`. Both facts are true at
    once and the verdict says so rather than picking one.
    """
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_MARGINAL, VALIDATION_UNVALIDATED),
    ])
    assert v.eligible is True, "a validated exclusion is enough on its own"
    assert v.tier == TIER_OUT
    assert v.validation_status == VALIDATION_UNVALIDATED, "aggregation never upgrades"
    assert v.rule == RULE_VALIDATED_EXCLUSION
    assert "does not transfer" in (v.reason or ""), (
        "an eligible verdict with a non-validated aggregate status must explain itself"
    )


@pytest.mark.parametrize(
    "tiers,expected",
    [
        ((TIER_IN, TIER_IN), TIER_IN),
        ((TIER_IN, TIER_MARGINAL), TIER_MARGINAL),
        ((TIER_MARGINAL, TIER_UNKNOWN), TIER_MARGINAL),
        ((TIER_UNKNOWN, TIER_OUT), TIER_OUT),
        ((TIER_OUT, TIER_IN, TIER_MARGINAL), TIER_OUT),
        ((TIER_UNKNOWN, TIER_IN), TIER_UNKNOWN),
    ],
)
def test_aggregated_tier_is_the_worst_observation(tiers, expected):
    """`out_of_domain` > `marginal` > `unknown` > `in_domain`.

    `unknown` outranks `in_domain` because "we could not tell" is not evidence of being
    inside; ranking them level would let a missing measurement average into an inside verdict.
    """
    v = aggregate_domain_gate([
        gate_input(f"m{i}", tier=t, status=VALIDATION_UNVALIDATED)
        for i, t in enumerate(tiers)
    ])
    assert v.tier == expected


@pytest.mark.parametrize(
    "statuses,expected",
    [
        ((VALIDATION_VALIDATED, VALIDATION_VALIDATED), VALIDATION_VALIDATED),
        ((VALIDATION_VALIDATED, VALIDATION_PROVISIONAL), VALIDATION_PROVISIONAL),
        ((VALIDATION_VALIDATED, VALIDATION_UNVALIDATED), VALIDATION_UNVALIDATED),
        ((VALIDATION_VALIDATED, VALIDATION_UNKNOWN), VALIDATION_UNKNOWN),
        ((VALIDATION_VALIDATED, None), VALIDATION_UNKNOWN),
        ((VALIDATION_PROVISIONAL, VALIDATION_UNKNOWN), VALIDATION_UNKNOWN),
    ],
)
def test_aggregated_status_is_the_weakest_contributor(statuses, expected):
    """Aggregation never upgrades: one validated model does not validate the ensemble."""
    v = aggregate_domain_gate([
        gate_input(f"m{i}", tier=TIER_IN, status=s)
        for i, s in enumerate(statuses)
    ])
    assert v.validation_status == expected


def test_marginal_aggregate_is_a_warning_not_an_exclusion():
    v = aggregate_domain_gate([
        gate_input("sea", TIER_MARGINAL, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_IN, VALIDATION_VALIDATED),
    ])
    assert v.eligible is False
    assert v.tier == TIER_MARGINAL
    assert v.rule == RULE_NO_EXCLUSION
    assert "abstain_on_marginal" in (v.reason or "")


def test_all_inside_is_not_eligible():
    v = aggregate_domain_gate([
        gate_input("sea", TIER_IN, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_UNKNOWN, VALIDATION_UNVALIDATED),
    ])
    assert v.eligible is False
    assert v.tier == TIER_UNKNOWN
    assert v.rule == RULE_NO_EXCLUSION


def test_contributing_models_keep_every_per_model_triple():
    """Merging these away is how one model's status gets attributed to another."""
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_IN, VALIDATION_PROVISIONAL),
        gate_input("third", None, None),
    ])
    assert set(v.contributing_models) == {"sea", "boosted", "third"}
    assert v.contributing_models["sea"]["eligible"] is True
    assert v.contributing_models["boosted"]["eligible"] is False
    assert v.contributing_models["third"]["eligible"] is False
    assert v.contributing_models["third"]["reported"] is False
    for record in v.contributing_models.values():
        assert {"tier", "validation_status", "eligible", "reported_tier"} <= set(record)
    # The disjunction is visible, not just its result.
    eligible_in_models = [
        m for m, r in v.contributing_models.items() if r["eligible"]
    ]
    assert eligible_in_models == ["sea"]


def test_verdict_is_independent_of_input_order():
    """Determinism: a verdict must not depend on dict ordering upstream."""
    inputs = [
        gate_input("a", TIER_OUT, VALIDATION_UNVALIDATED),
        gate_input("b", TIER_IN, VALIDATION_VALIDATED),
        gate_input("c", TIER_MARGINAL, VALIDATION_PROVISIONAL),
    ]
    verdicts = {
        (v.eligible, v.tier, v.validation_status, v.rule)
        for v in (aggregate_domain_gate(list(p)) for p in itertools.permutations(inputs))
    }
    assert len(verdicts) == 1


def test_duplicate_reports_for_one_model_merge_conservatively():
    """Two reports for one model must not let the later, looser one win."""
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_UNVALIDATED),
        gate_input("sea", TIER_IN, VALIDATION_VALIDATED),
    ])
    record = v.contributing_models["sea"]
    assert record["tier"] == TIER_OUT
    assert record["validation_status"] == VALIDATION_UNVALIDATED
    assert record["duplicate_reports"] == 2
    assert "duplicate" in (v.reason or "").lower()


def test_cross_target_aggregation_is_refused():
    """A domain verdict is about one molecule; mixing targets describes neither."""
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED, target="DRD2"),
        gate_input("sea", TIER_IN, VALIDATION_VALIDATED, target="HTR2A"),
    ])
    assert v.eligible is False
    assert v.rule == RULE_MIXED_TARGETS
    assert "TGT" not in v.tier
    assert v.tier == TIER_UNKNOWN


def test_differing_threshold_sources_are_recorded_not_reconciled():
    """Models on different threshold versions: the verdict says so."""
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED, source="calib-v3"),
        gate_input("boosted", TIER_IN, VALIDATION_VALIDATED, source="calib-v1"),
    ])
    assert v.eligible is True, "a validated exclusion does not depend on the neighbour's version"
    assert "threshold sets" in (v.reason or "")
    assert "calib-v1" in (v.reason or "") and "calib-v3" in (v.reason or "")
    assert v.contributing_models["sea"]["thresholds_source"] == "calib-v3"


def test_absent_domain_reference_is_no_information():
    """A gate built from models that carry no domain reference at all."""
    v = aggregate_domain_gate([
        DomainGateInput(target_id="T", model_id="sea", tier=None, validation_status=None)
    ])
    assert v.eligible is False
    assert v.tier == TIER_UNKNOWN
    assert v.rule == RULE_NO_MODEL_REPORTED


def test_verdict_serialises_without_losing_the_per_model_evidence():
    v = aggregate_domain_gate([
        gate_input("sea", TIER_OUT, VALIDATION_VALIDATED),
        gate_input("boosted", TIER_MARGINAL, VALIDATION_UNVALIDATED),
    ])
    payload = v.to_dict()
    assert payload["eligible"] is True
    assert payload["tier"] == TIER_OUT
    assert payload["validation_status"] == VALIDATION_UNVALIDATED
    assert payload["rule"] == RULE_VALIDATED_EXCLUSION
    assert payload["contributing_models"]["boosted"]["tier"] == TIER_MARGINAL


# ---------------------------------------------------------------------------
# 3. `ApplicabilityAssessment` carries the three facts
# ---------------------------------------------------------------------------


def test_assessment_fills_the_structured_fields():
    a = derive_applicability({
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_VALIDATED, in_domain=False),
        "boosted": pred("boosted", tier=TIER_IN, status=VALIDATION_VALIDATED, in_domain=True),
    })
    assert a is not None
    assert a.in_domain is False          # unchanged meaning, still used by profile summaries
    assert a.worst_tier == TIER_OUT
    assert a.validation_status == VALIDATION_VALIDATED
    assert a.gate_eligible is True
    assert set(a.per_model) == {"sea", "boosted"}
    assert a.per_model["sea"]["eligible"] is True
    assert a.per_model["boosted"]["eligible"] is False


def test_assessment_does_not_upgrade_one_models_status():
    a = derive_applicability({
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_UNVALIDATED, in_domain=False),
        "boosted": pred("boosted", tier=TIER_IN, status=VALIDATION_VALIDATED, in_domain=True),
    })
    assert a.gate_eligible is False
    assert a.validation_status == VALIDATION_UNVALIDATED
    assert a.worst_tier == TIER_OUT


def test_marginal_assessment_is_not_gate_eligible():
    """The cross-layer contradiction: applicability False, ensemble presents."""
    a = derive_applicability({
        "sea": pred("sea", tier=TIER_MARGINAL, status=VALIDATION_VALIDATED, in_domain=False),
    })
    assert a.in_domain is False, "marginal is still not in-domain"
    assert a.gate_eligible is False
    assert a.worst_tier == TIER_MARGINAL


def test_assessment_without_domain_detail_is_not_eligible():
    """An artifact that records no tier is not an artifact that found the molecule inside."""
    a = derive_applicability({"sea": pred("sea", in_domain=False)})
    assert a is not None
    assert a.gate_eligible is False
    assert a.worst_tier == TIER_UNKNOWN
    assert a.validation_status == VALIDATION_UNKNOWN


def test_no_reported_domain_means_no_assessment_at_all():
    """No domain subsystem attached at all ⇒ no assessment.

    Phase 3.2.2 (R4) split what used to be one `None`. The `pred()` helper always passes a
    `domain_detail` dict (possibly empty), which now counts as "a domain was attached". A
    genuinely unattached domain means `domain_detail is None`, asserted here. An *empty* dict
    is the `unavailable` case, covered by the next test.
    """
    unattached = Prediction(
        model_id="sea", model_version="1", target_id="TGT",
        score=0.5, score_kind="z_score", in_domain=None,
        domain_detail=None, available=True,
    )
    assert derive_applicability({"sea": unattached}) is None
    assert derive_applicability({}) is None


def test_attached_domain_without_a_tier_is_unavailable_not_absent():
    """R4: "asked and could not answer" must not look like "nobody asked".

    Measured before the fix: a domain attached with no tier, an explicit `tier="unknown"`, and
    no domain subsystem at all all returned `None`. A caller reading `None` as "no objection"
    could not tell a failed domain from an unattached one.
    """
    attached_no_tier = Prediction(
        model_id="m", model_version="1", target_id="TGT_HTR2A_HUMAN",
        score=0.5, score_kind="probability", available=True, in_domain=None,
        domain_detail={"calibrated": True},
    )
    a = derive_applicability({"m": attached_no_tier})
    assert a is not None, "an attached domain must produce an assessment, not silence"
    assert a.assessment_status == "unavailable"
    assert a.worst_tier is None
    assert a.in_domain is None, "unavailable must not become a verdict"


def test_an_explicit_unknown_tier_is_reported_as_unknown():
    """The third state: the domain ran and could not place the molecule."""
    a = derive_applicability({"sea": pred(tier="unknown")})
    assert a is not None
    assert a.assessment_status == "unknown"
    assert a.worst_tier == "unknown"
    assert a.in_domain is None, "unknown must never be upgraded to in_domain"
    assert a.gate_eligible is False


def test_assess_applicability_from_checks_never_invents_a_gate():
    """Caller-supplied checks are a verdict without per-model domain evidence.

    A failed check is not a validated exclusion: no model reported thresholds, so the gate
    has nothing to stand on and says so instead of inheriting the failure.
    """
    a = assess_applicability([DomainCheck("similarity", 0.1, 0.45, "fail", "far away")])
    assert a.in_domain is False
    assert a.gate_eligible is False
    assert a.worst_tier is None
    assert a.per_model == {}


def test_assessment_dict_carries_the_new_fields():
    a = derive_applicability({
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_VALIDATED, in_domain=False),
    })
    payload = a.to_dict()
    assert payload["worst_tier"] == TIER_OUT
    assert payload["validation_status"] == VALIDATION_VALIDATED
    assert payload["gate_eligible"] is True
    assert payload["per_model"]["sea"]["tier"] == TIER_OUT
    # Back-compat: the old keys are untouched.
    assert {"checks", "in_domain", "summary", "failed_checks"} <= set(payload)


def test_assessment_tolerates_a_malformed_domain_detail():
    """A stored payload with the wrong types must not raise inside a request."""
    p = pred("sea", in_domain=False)
    p.domain_detail = {"tier": 5, "thresholds": "not-a-dict", "validation_status": None}
    a = derive_applicability({"sea": p})
    assert a is not None
    assert a.gate_eligible is False
    assert a.worst_tier == TIER_UNKNOWN


def test_available_false_prediction_still_contributes_no_domain():
    a = derive_applicability({
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_VALIDATED, in_domain=False,
                    available=False),
    })
    assert a is None, "an unavailable prediction reported nothing to assess"


# ---------------------------------------------------------------------------
# 4. `combine()` keys on the gate and ignores the boolean
# ---------------------------------------------------------------------------


def test_validated_exclusion_makes_the_ensemble_abstain():
    m = fitted_ensemble()
    res = combine_with(m, {
        "n_training_ligands": 100,
        "domain_tier": TIER_OUT,
        "domain_validation_status": VALIDATION_VALIDATED,
        "domain_gate_eligible": True,
        "domain_gate_models": ["sea"],
    })
    assert res.abstain is True
    assert "validated applicability-domain exclusion" in (res.abstain_reason or "")
    assert "sea" in (res.abstain_reason or "")
    assert res.ensemble_score is None
    assert res.context["domain_gate_decision"]["abstained_on_domain"] is True


def test_deprecated_boolean_alone_does_not_make_the_ensemble_abstain():
    """The defect, pinned: `applicability_in_domain=False` is no longer a domain veto.

    `marginal` produced `False` here, and `AbstentionPolicy` presents a marginal prediction.
    An ensemble that abstained on this key refused a number the layer below published.
    """
    m = fitted_ensemble()
    res = combine_with(m, {
        "n_training_ligands": 100,
        "applicability_in_domain": False,
    })
    assert res.abstain is False
    assert res.ensemble_score is not None
    decision = res.context["domain_gate_decision"]
    assert decision["source"] == "absent"
    assert decision["eligible"] is False
    assert "applicability_in_domain" in decision["note"]


def test_gate_false_with_the_boolean_false_does_not_abstain():
    m = fitted_ensemble()
    res = combine_with(m, {
        "n_training_ligands": 100,
        "applicability_in_domain": False,
        "domain_tier": TIER_MARGINAL,
        "domain_validation_status": VALIDATION_VALIDATED,
        "domain_gate_eligible": False,
    })
    assert res.abstain is False
    assert res.ensemble_score is not None
    note = res.context["domain_gate_decision"]["note"]
    assert "did not licence withholding" in note
    assert "marginal" in note


def test_boolean_true_does_not_suppress_a_gate_verdict():
    """`applicability_in_domain=True` is not consulted either — in either direction."""
    m = fitted_ensemble()
    res = combine_with(m, {
        "n_training_ligands": 100,
        "applicability_in_domain": True,
        "domain_tier": TIER_OUT,
        "domain_validation_status": VALIDATION_VALIDATED,
        "domain_gate_eligible": True,
    })
    assert res.abstain is True


@pytest.mark.parametrize("value", ["False", "false", "yes", 1, 1.0, 0, [], {}, "no"])
def test_only_the_boolean_true_licences_abstention(value):
    """Identity, not truthiness: a JSON string or an int is not a verdict."""
    m = fitted_ensemble()
    res = combine_with(m, {
        "n_training_ligands": 100,
        "domain_gate_eligible": value,
        "domain_tier": TIER_OUT,
        "domain_validation_status": VALIDATION_VALIDATED,
    })
    assert res.abstain is False, f"domain_gate_eligible={value!r} must not licence withholding"
    assert res.context["domain_gate_decision"]["eligible"] is False


def test_absent_gate_says_why_in_the_result():
    """Absent is not eligible, and the result explains the refusal to guess."""
    m = fitted_ensemble()
    res = combine_with(m, {"n_training_ligands": 100})
    assert res.abstain is False
    decision = res.context["domain_gate_decision"]
    assert decision["eligible"] is False
    assert decision["source"] == "absent"
    assert "absent is not eligible" in decision["note"]


def test_marginal_end_to_end_does_not_abstain():
    """The cross-layer contradiction, closed end to end.

    Base models report `marginal` on validated thresholds → `derive_applicability` says
    `in_domain=False` (true to its meaning) but `gate_eligible=False` → the ensemble presents
    the score, matching `AbstentionPolicy(abstain_on_marginal=False)`.
    """
    m = fitted_ensemble()
    preds = {
        "sea": pred("sea", tier=TIER_MARGINAL, status=VALIDATION_VALIDATED, in_domain=False),
    }
    assessment = derive_applicability(preds)
    context = {
        "n_training_ligands": 100,
        "applicability_in_domain": assessment.in_domain,
        "domain_tier": assessment.worst_tier,
        "domain_validation_status": assessment.validation_status,
        "domain_gate_eligible": assessment.gate_eligible,
    }
    res = m.combine(target_id="TGT", predictions=preds, context=context, abstain_spread=10.0)
    assert assessment.in_domain is False
    assert res.abstain is False, "the ensemble must not refuse what the policy presents"
    assert res.ensemble_score is not None


def test_unvalidated_exclusion_end_to_end_does_not_abstain():
    """Same rule as the policy: an unvalidated exclusion warns, it does not withhold."""
    m = fitted_ensemble()
    preds = {
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_UNVALIDATED, in_domain=False),
    }
    assessment = derive_applicability(preds)
    res = m.combine(
        target_id="TGT", predictions=preds, abstain_spread=10.0,
        context={
            "n_training_ligands": 100,
            "applicability_in_domain": assessment.in_domain,
            "domain_tier": assessment.worst_tier,
            "domain_validation_status": assessment.validation_status,
            "domain_gate_eligible": assessment.gate_eligible,
        },
    )
    assert assessment.in_domain is False
    assert assessment.gate_eligible is False
    assert res.abstain is False


def test_validated_exclusion_end_to_end_abstains():
    """The one case that must still withhold, through the real derivation path."""
    m = fitted_ensemble()
    preds = {
        "sea": pred("sea", tier=TIER_OUT, status=VALIDATION_VALIDATED, in_domain=False),
    }
    assessment = derive_applicability(preds)
    res = m.combine(
        target_id="TGT", predictions=preds, abstain_spread=10.0,
        context={
            "n_training_ligands": 100,
            "applicability_in_domain": assessment.in_domain,
            "domain_tier": assessment.worst_tier,
            "domain_validation_status": assessment.validation_status,
            "domain_gate_eligible": assessment.gate_eligible,
            "domain_gate_models": ["sea"],
        },
    )
    assert assessment.gate_eligible is True
    assert res.abstain is True
    assert res.ensemble_score is None


def test_domain_gate_does_not_override_the_other_refusals():
    """Order matters: a gate verdict must not mask a coverage or spread refusal."""
    m = fitted_ensemble(model_ids=("sea", "boosted"))
    res = m.combine(
        target_id="T",
        predictions={
            "sea": Prediction("sea", "1", "T", 6.0, "z_score", in_domain=True),
            "boosted": Prediction("boosted", "1", "T", 0.0, "probability", in_domain=True),
        },
        context={"n_training_ligands": 100, "domain_gate_eligible": False},
        abstain_spread=0.02,
    )
    assert res.abstain is True
    assert "disagree" in (res.abstain_reason or "")


# ---------------------------------------------------------------------------
# 5. Train/serve parity — the gate is not a stacker feature
# ---------------------------------------------------------------------------


def test_feature_name_list_is_byte_identical_to_the_pre_phase_3_2_list():
    """No artifact may be silently reinterpreted.

    Adding `domain_gate_eligible` or its siblings as features would change this list, and a
    stacker fitted on the old list would then either raise on width (good) or, worse, be fed
    a vector whose columns it misreads. The list is frozen as a literal so a change is a test
    failure with a diff, not a silent retrain requirement.
    """
    m = EnsembleMetaModel(model_ids=["sea", "boosted"])
    preds = {
        "sea": Prediction("sea", "1", "T", 1.5, "z_score", in_domain=True),
        "boosted": Prediction("boosted", "1", "T", 0.4, "probability", in_domain=False),
    }
    context = {
        "n_training_ligands": 120,
        "max_similarity_to_ligands": 0.42,
        "target_family": "gpcr",
        "target_in_training": True,
        "applicability_in_domain": False,
    }
    _x, names, _detail = m._feature_vector(
        target_id="T", predictions=preds, context=context
    )
    assert names == FEATURE_NAMES_BASELINE


def test_feature_values_are_unchanged_by_the_gate_keys():
    """Same numbers, not just the same names."""
    m = EnsembleMetaModel(model_ids=["sea", "boosted"])
    preds = {
        "sea": Prediction("sea", "1", "T", 1.5, "z_score", in_domain=True),
        "boosted": Prediction("boosted", "1", "T", 0.4, "probability", in_domain=False),
    }
    base = {
        "n_training_ligands": 120,
        "max_similarity_to_ligands": 0.42,
        "target_family": "gpcr",
        "target_in_training": True,
        "applicability_in_domain": False,
    }
    variants = [
        base,
        {**base, "domain_gate_eligible": True, "domain_tier": TIER_OUT,
         "domain_validation_status": VALIDATION_VALIDATED},
        {**base, "domain_gate_eligible": False, "domain_tier": TIER_MARGINAL},
        {**base, "domain_gate_eligible": "yes", "domain_tier": TIER_UNKNOWN},
    ]
    vectors = [
        m._feature_vector(target_id="T", predictions=preds, context=dict(c))
        for c in variants
    ]
    first = vectors[0]
    for x, names, detail in vectors[1:]:
        assert names == first[1]
        assert np.array_equal(x, first[0]), "gate inputs must not reach the stacker"
        assert detail == first[2]


def test_gate_keys_are_not_features():
    m = EnsembleMetaModel(model_ids=["sea", "boosted"])
    _x, names, detail = m._feature_vector(
        target_id="T",
        predictions={"sea": Prediction("sea", "1", "T", 1.0, "z_score")},
        context={"n_training_ligands": 10, "domain_gate_eligible": True},
    )
    for forbidden in ("domain_gate_eligible", "domain_tier", "domain_validation_status"):
        assert forbidden not in names
        assert forbidden not in detail


def test_the_stacker_artifact_still_loads_and_runs():
    """A round-trip through `to_dict`/`from_dict` keeps the width the fit used."""
    m = fitted_ensemble(model_ids=("sea", "boosted"))
    assert m.feature_names == FEATURE_NAMES_BASELINE
    payload = json.loads(json.dumps(m.to_dict()))
    reloaded = EnsembleMetaModel.from_dict(payload)
    assert reloaded.feature_names == FEATURE_NAMES_BASELINE
    x, names, _ = reloaded.build_features(
        target_id="T",
        predictions={
            "sea": Prediction("sea", "1", "T", 1.0, "z_score"),
            "boosted": Prediction("boosted", "1", "T", 0.5, "probability"),
        },
        context={"n_training_ligands": 50},
    )
    assert names == FEATURE_NAMES_BASELINE
    assert reloaded.predict_proba(x[None, :]).shape == (1,)


# ---------------------------------------------------------------------------
# 6. The predicate is the only decision point
# ---------------------------------------------------------------------------


def test_no_other_module_re_derives_eligibility_from_the_boolean():
    """A grep-level guard: the collapse must not be reintroduced beside the fix."""
    from pathlib import Path

    import np_core

    root = Path(np_core.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "domain_gate.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # The ensemble legitimately reads `domain_gate_eligible`; what must not appear is a
        # branch that turns `applicability_in_domain` into an abstention decision.
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "applicability_in_domain" in stripped and (
                "is False" in stripped or "is True" in stripped
            ):
                offenders.append(f"{path.relative_to(root)}:{lineno}: {stripped}")
    assert not offenders, (
        "abstention is being derived from the deprecated boolean again:\n"
        + "\n".join(offenders)
    )

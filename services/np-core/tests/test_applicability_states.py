"""Phase 3.2.2 regressions: R4 applicability states and R9 authoritative provenance.

R4: three different situations — nobody asked the domain, the domain was asked and failed, the
domain ran and could not conclude — all surfaced as `None`, indistinguishable to a caller.

R9: `combine()` re-derived eligibility from the *caller's* `tier`/`status`, so a caller supplying
a matching forged pair was accepted. The authoritative source is each prediction's own
`domain_detail`.
"""

from __future__ import annotations

import pytest

from np_core.models.applicability import (
    ASSESSMENT_ASSESSED,
    ASSESSMENT_NOT_COMPUTED,
    ASSESSMENT_UNAVAILABLE,
    ASSESSMENT_UNKNOWN,
    DomainCheck,
    assess_applicability,
    derive_applicability,
)
from np_core.models.base import Prediction
from np_core.models.ensemble import _read_domain_gate


def _p(detail=None, *, in_domain=None, model_id="m"):
    return Prediction(
        model_id=model_id, model_version="1", target_id="TGT_HTR2A_HUMAN",
        score=0.5, score_kind="probability", available=True,
        in_domain=in_domain, domain_detail=detail,
    )


VALIDATED_OUT = {
    "tier": "out_of_domain",
    "thresholds": {"validation_status": "validated",
                   "validation_protocol": "t", "validated_population": "t"},
}
UNVALIDATED_OUT = {
    "tier": "out_of_domain",
    "thresholds": {"validation_status": "unvalidated"},
}
IN_DOMAIN = {"tier": "in_domain", "thresholds": {"validation_status": "validated"}}


# ---------------------------------------------------------------------------
# R4 — the four states must survive to serialisation
# ---------------------------------------------------------------------------


def test_the_four_assessment_states_are_distinct():
    """Every state must be nameable; a single `None` cannot express any of them."""
    assert len({ASSESSMENT_NOT_COMPUTED, ASSESSMENT_UNAVAILABLE,
                ASSESSMENT_UNKNOWN, ASSESSMENT_ASSESSED}) == 4


def test_no_domain_attached_is_not_computed_and_returns_nothing():
    """Nothing was asked, so nothing is invented."""
    assert derive_applicability({"m": _p(None)}) is None


def test_attached_domain_without_a_tier_is_unavailable():
    a = derive_applicability({"m": _p({"calibrated": True})})
    assert a is not None
    assert a.assessment_status == ASSESSMENT_UNAVAILABLE
    assert a.in_domain is None
    assert a.worst_tier is None


def test_explicit_unknown_tier_is_unknown_not_in_domain():
    a = derive_applicability({"m": _p({"tier": "unknown"})})
    assert a is not None
    assert a.assessment_status == ASSESSMENT_UNKNOWN
    assert a.worst_tier == "unknown"
    assert a.in_domain is None, "unknown must never be upgraded to in_domain"
    assert a.gate_eligible is False


def test_a_real_tier_is_assessed():
    a = derive_applicability({"m": _p(VALIDATED_OUT)})
    assert a is not None
    assert a.assessment_status == ASSESSMENT_ASSESSED
    assert a.worst_tier == "out_of_domain"
    assert a.gate_eligible is True


def test_no_checks_supplied_is_not_computed_not_in_domain():
    """`assess_applicability([])` used to say "inside the domain on all checks" vacuously."""
    a = assess_applicability([])
    assert a.assessment_status == ASSESSMENT_NOT_COMPUTED
    assert a.in_domain is None, "an empty check list is not evidence of being in-domain"


def test_states_survive_serialisation():
    a = assess_applicability([DomainCheck("similarity", 0.9, 0.45, "pass", "close")])
    d = a.to_dict()
    assert d["assessment_status"] == ASSESSMENT_ASSESSED
    assert "assessment_status_reason" in d


# ---------------------------------------------------------------------------
# R9 — prediction provenance outranks a forged caller context
# ---------------------------------------------------------------------------


def _pred(model_id, detail):
    return Prediction(
        model_id=model_id, model_version="1", target_id="T",
        score=0.4, score_kind="probability", in_domain=True, domain_detail=detail,
    )


FORGED = {
    "domain_tier": "out_of_domain",
    "domain_validation_status": "validated",
    "domain_gate_eligible": True,
}


def test_provenance_beats_a_forged_unvalidated_prediction():
    """The caller claims validated; the prediction says unvalidated. Provenance wins."""
    g = _read_domain_gate(dict(FORGED), predictions={"sea": _pred("sea", UNVALIDATED_OUT)})
    assert g["eligible"] is False, "a forged caller context licensed withholding"
    assert g["source"] == "prediction_provenance_overrode_caller"
    assert g["validation_status"] == "unvalidated"


def test_provenance_beats_a_forged_in_domain_prediction():
    g = _read_domain_gate(dict(FORGED), predictions={"sea": _pred("sea", IN_DOMAIN)})
    assert g["eligible"] is False
    assert g["tier"] == "in_domain"


def test_an_honest_validated_exclusion_still_withholds():
    g = _read_domain_gate(dict(FORGED), predictions={"sea": _pred("sea", VALIDATED_OUT)})
    assert g["eligible"] is True
    assert g["source"] == "prediction_provenance"


def test_a_forged_context_cannot_suppress_a_real_exclusion():
    """The complement: claiming ineligible must not waive a genuine validated exclusion."""
    lying = {"domain_gate_eligible": False, "domain_tier": "in_domain",
             "domain_validation_status": "unvalidated"}
    g = _read_domain_gate(lying, predictions={"sea": _pred("sea", VALIDATED_OUT)})
    assert g["eligible"] is True, "a caller suppressed a real validated exclusion"


def test_one_models_status_does_not_transfer_to_another():
    g = _read_domain_gate(
        dict(FORGED),
        predictions={
            "a": _pred("a", VALIDATED_OUT),
            "b": _pred("b", UNVALIDATED_OUT),
        },
    )
    # Eligibility is a disjunction (one validated exclusion is enough) but the aggregated
    # status is the weakest, so no reader can conclude that b's thresholds were validated.
    assert g["eligible"] is True
    assert g["validation_status"] == "unvalidated"


def test_an_empty_domain_detail_falls_back_to_the_caller():
    """`domain_detail` defaults to `{}`; that is not provenance, so context is used."""
    plain = Prediction(model_id="sea", model_version="1", target_id="T",
                       score=0.4, score_kind="probability", in_domain=True)
    g = _read_domain_gate(dict(FORGED), predictions={"sea": plain})
    assert g["eligible"] is True, "a legacy caller with no provenance lost its path"
    assert g["source"] == "context"


def test_legacy_artifact_without_validation_metadata_is_not_validated():
    legacy = {"tier": "out_of_domain"}
    g = _read_domain_gate(dict(FORGED), predictions={"sea": _pred("sea", legacy)})
    assert g["eligible"] is False, "a missing status must never become validated"

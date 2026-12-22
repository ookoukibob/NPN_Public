"""Censoring, bounds and label-eligibility contracts.

These pin the defects an independent adversarial review found in the first version of this work:
impossible values passing through `bounds_nm()`, `~` masquerading as exact, and `context_only`
being positive-eligible.
"""

from __future__ import annotations

import math

import pytest

from np_core.data.annotation import (
    AnnotationCategory,
    classify_comment,
    is_negative_eligible,
    is_positive_eligible,
)
from np_core.evidence.model import Endpoint, ExperimentalEvidence, Qualifier


def ev(value, qualifier=Qualifier.EXACT):
    return ExperimentalEvidence(
        evidence_id="x", compound_id="c", target_id="t",
        endpoint=Endpoint.KI, value=value, unit="nM", qualifier=qualifier,
    )


# ---------------------------------------------------------------------------
# Direction of censoring
# ---------------------------------------------------------------------------

def test_a_greater_than_bound_means_potency_is_at_most_the_nominal():
    """Concentration and potency are inverse: '> concentration' bounds potency from above."""
    lower, upper = ev(100.0, Qualifier.GREATER_THAN).bounds_nm()
    assert lower == 100.0 and upper is None


def test_a_less_than_bound_means_potency_is_at_least_the_nominal():
    lower, upper = ev(100.0, Qualifier.LESS_THAN).bounds_nm()
    assert lower is None and upper == 100.0


def test_inclusive_bounds_behave_like_their_strict_forms_for_direction():
    assert ev(100.0, Qualifier.GREATER_EQUAL).bounds_nm() == (100.0, None)
    assert ev(100.0, Qualifier.LESS_EQUAL).bounds_nm() == (None, 100.0)


def test_an_unspecified_relation_yields_no_interval():
    """The direction is not established, so no interval may be inferred."""
    assert ev(100.0, Qualifier.UNSPECIFIED).bounds_nm() == (None, None)


# ---------------------------------------------------------------------------
# An approximate value is not an exact one
# ---------------------------------------------------------------------------

def test_approximate_does_not_return_a_degenerate_interval():
    """`~` concedes an unknown error. Returning (v,v) silently claimed exactness."""
    assert ev(100.0, Qualifier.APPROXIMATE).bounds_nm() == (None, None)


def test_approximate_is_not_a_usable_point():
    assert not ev(100.0, Qualifier.APPROXIMATE).is_usable_point()


# ---------------------------------------------------------------------------
# Impossible values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [0.0, -5.0, -0.001, float("nan"), float("inf"), float("-inf")])
def test_an_impossible_concentration_yields_no_interval(value):
    """The shipped artifact contains 198 such rows; none may become a bound."""
    assert ev(value).bounds_nm() == (None, None)


@pytest.mark.parametrize("value", [0.0, -5.0, float("nan")])
def test_an_impossible_value_is_not_a_usable_point(value):
    assert not ev(value).is_usable_point()


def test_zero_concentration_does_not_mean_binding_at_zero():
    """(0.0, 0.0) would state a compound binds at zero nanomolar."""
    assert ev(0.0).bounds_nm() != (0.0, 0.0)


def test_a_missing_value_yields_no_interval():
    assert ev(None).bounds_nm() == (None, None)


def test_only_an_exact_positive_value_is_a_usable_point():
    assert ev(100.0, Qualifier.EXACT).is_usable_point()
    for q in (Qualifier.GREATER_THAN, Qualifier.LESS_THAN, Qualifier.APPROXIMATE,
              Qualifier.UNSPECIFIED):
        assert not ev(100.0, q).is_usable_point(), q


# ---------------------------------------------------------------------------
# Eligibility: only explicit or absent claims may be positive
# ---------------------------------------------------------------------------

def test_context_only_is_not_positive_eligible():
    assert not is_positive_eligible(AnnotationCategory.CONTEXT_ONLY)


def test_an_antagonist_is_not_positive_eligible():
    """332 records say 'Antagonist'. Negative modulation is not an active claim."""
    assert not is_positive_eligible(classify_comment("Antagonist").category)


def test_only_explicit_inactive_is_negative_eligible():
    assert is_negative_eligible(AnnotationCategory.EXPLICIT_INACTIVE)
    assert not is_negative_eligible(AnnotationCategory.EXPLICIT_ACTIVE)
    assert not is_negative_eligible(AnnotationCategory.CONTEXT_ONLY)


# ---------------------------------------------------------------------------
# Regex inversions the review found
# ---------------------------------------------------------------------------

def test_non_toxic_is_not_an_inactivity_claim():
    """A negated toxicity finding says nothing about target activity."""
    c = classify_comment("Non-toxic")
    assert c.category is AnnotationCategory.CONTEXT_ONLY
    assert not is_negative_eligible(c.category)


def test_no_response_is_not_directionless_context():
    for s in ("no response", "No response observed", "no measurable response"):
        assert classify_comment(s).rule_id != "R-46-RESPONSE-DESCRIPTOR", s


def test_a_negative_finding_with_a_citation_stays_negative():
    s = "No inhibition. Original reference for datapoint is pubmed_id: 12345"
    c = classify_comment(s)
    assert c.category is AnnotationCategory.EXPLICIT_INACTIVE, c.rule_id


def test_not_determined_is_not_inactive_despite_opening_with_not():
    """A negation of the *outcome* is different from a negation of *activity*."""
    for s in ("Not Determined", "Not Tested", "Not Evaluated", "not isolated", "No data"):
        c = classify_comment(s)
        assert c.category is not AnnotationCategory.EXPLICIT_INACTIVE, s
        assert not is_positive_eligible(c.category), s


def test_weak_affinity_is_not_more_active_than_moderate():
    """'weak' must not be an active claim while 'moderate' is not."""
    assert not is_positive_eligible(classify_comment("Showed Weak Affinity").category)


# ---------------------------------------------------------------------------
# Negation-rule false positives found on the full snapshot population
# ---------------------------------------------------------------------------

def test_not_done_does_not_become_an_inactive_claim():
    """'Not done' means the experiment was not performed, so no outcome exists.

    An earlier version of R-16-NEGATION-FIRST matched it and produced an explicit_inactive
    category, which is a fabricated negative label for an experiment that never happened.
    """
    c = classify_comment("Not done")
    assert c.category is not AnnotationCategory.EXPLICIT_INACTIVE
    assert not is_negative_eligible(c.category)


def test_non_classical_inhibitor_is_a_mechanism_not_an_absence_of_activity():
    """A non-classical inhibitor IS an inhibitor. 'non' here negates the class, not the activity."""
    c = classify_comment("Non classical inhibitor")
    assert c.category is AnnotationCategory.CONTEXT_ONLY, c.rule_id
    assert not is_negative_eligible(c.category)
    assert not is_positive_eligible(c.category)


def test_non_competitive_antagonist_is_a_mechanism():
    c = classify_comment("non competitive antagonist")
    assert c.category is AnnotationCategory.CONTEXT_ONLY, c.rule_id


def test_genuine_negations_still_work():
    """The lookaheads must not disarm the rule for genuine negative findings."""
    for s in ("No inhibition", "not active", "no binding affinity"):
        assert classify_comment(s).category is AnnotationCategory.EXPLICIT_INACTIVE, s


# ---------------------------------------------------------------------------
# Absent-experiment phrases are inconclusive, not unknown and not inactive
# ---------------------------------------------------------------------------

def test_absent_experiment_phrases_are_inconclusive():
    """'not done', 'not performed', bare 'NT' state that no experiment took place.

    That is inconclusive: the text is perfectly legible, there is simply no result. Calling it
    'unknown' would imply we could not read it.
    """
    for s in ("Not done", "not performed", "not assayed", "not screened", "NT", "N.T."):
        c = classify_comment(s)
        assert c.category is AnnotationCategory.INCONCLUSIVE, (s, c.category, c.rule_id)


def test_absent_experiment_phrases_are_not_negative_eligible():
    from np_core.data.annotation import is_negative_eligible
    for s in ("Not done", "not performed", "NT"):
        assert not is_negative_eligible(classify_comment(s).category), s


# ---------------------------------------------------------------------------
# C9: a zero or negative value cannot be a direction conflict
# ---------------------------------------------------------------------------

def test_a_zero_value_is_not_a_direction_conflict():
    """199 of the 236 historical conflict flags came from `0 <= 1000`. Zero is not potency."""
    from np_core.data.annotation import detect_direction_conflict
    assert not detect_direction_conflict(AnnotationCategory.EXPLICIT_INACTIVE, 0.0, "=")


def test_a_negative_value_is_not_a_direction_conflict():
    from np_core.data.annotation import detect_direction_conflict
    assert not detect_direction_conflict(AnnotationCategory.EXPLICIT_INACTIVE, -5.0, "=")


def test_a_genuinely_potent_exact_value_still_flags():
    from np_core.data.annotation import detect_direction_conflict
    assert detect_direction_conflict(AnnotationCategory.EXPLICIT_INACTIVE, 5.0, "=")

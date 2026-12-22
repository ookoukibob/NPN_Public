"""Annotation taxonomy tests, including the four forbidden shortcuts.

Each test here corresponds to a rule that a naive classifier gets wrong. They are not
completeness checks — they pin the specific mistakes that would silently corrupt labels.
"""

from __future__ import annotations

import pytest

from np_core.data.annotation import (
    AnnotationCategory,
    classify_comment,
    detect_direction_conflict,
    is_positive_eligible,
    normalise,
)


# ---------------------------------------------------------------------------
# The four forbidden shortcuts
# ---------------------------------------------------------------------------

def test_inactive_is_not_active_by_substring():
    """'inactive' contains 'active'. A substring rule flips its meaning."""
    assert classify_comment("inactive").category is AnnotationCategory.EXPLICIT_INACTIVE
    assert classify_comment("Inactive").category is AnnotationCategory.EXPLICIT_INACTIVE
    assert classify_comment("active").category is AnnotationCategory.EXPLICIT_ACTIVE
    assert classify_comment("Active").category is AnnotationCategory.EXPLICIT_ACTIVE


def test_not_active_is_inactive():
    assert classify_comment("Not Active").category is AnnotationCategory.EXPLICIT_INACTIVE


def test_not_determined_is_not_inactive():
    """A 'not' substring rule would call all of these inactive."""
    for s in ("Not Determined", "not determined", "Not Tested", "Not Evaluated", "not isolated"):
        got = classify_comment(s).category
        assert got is not AnnotationCategory.EXPLICIT_INACTIVE, s
        assert got is not AnnotationCategory.EXPLICIT_ACTIVE, s


def test_a_bindingdb_id_is_not_a_verdict():
    """ChEMBL: numeric values in activity_comment are typically BindingDB identifiers."""
    c = classify_comment("742610")
    # A join key asserts no direction, so the numeric measurement legitimately governs the
    # label. It is directionless, NOT ambiguous, and NOT a verdict.
    assert c.category is AnnotationCategory.CONTEXT_DIRECTIONLESS
    assert c.rule_id == "R-01-BINDINGDB-ID"
    assert is_positive_eligible(c.category)


def test_an_unrecognised_string_stays_unknown():
    c = classify_comment("xyzzy plugh frobnicate")
    assert c.category is AnnotationCategory.UNKNOWN
    assert c.rule_id == "R-99-UNMATCHED"


def test_only_an_explicit_active_or_an_absent_claim_is_positive_eligible():
    """context_only is NOT eligible.

    An earlier revision made it eligible on the reasoning that descriptive text does not change
    the outcome. That is wrong for a regex-defined category: 'Antagonist' (332 records),
    'Inhibitor', 'no response' and 'non-toxic' are descriptive AND directional, so the whole
    category being eligible promoted confirmed negative modulation into the positive class.
    """
    assert not is_positive_eligible(AnnotationCategory.UNKNOWN)
    assert not is_positive_eligible(AnnotationCategory.EXPLICIT_INACTIVE)
    assert not is_positive_eligible(AnnotationCategory.INCONCLUSIVE)
    assert not is_positive_eligible(AnnotationCategory.ANNOTATION_CONFLICT)
    assert not is_positive_eligible(AnnotationCategory.CONTEXT_ONLY)
    assert is_positive_eligible(AnnotationCategory.EXPLICIT_ACTIVE)
    assert is_positive_eligible(AnnotationCategory.ABSENT)
    assert is_positive_eligible(AnnotationCategory.CONTEXT_DIRECTIONLESS)


def test_a_directional_context_comment_is_not_positive_eligible():
    """'Antagonist' and 'Inhibitor' are context AND directional - they must not qualify."""
    for s in ("Antagonist", "Inhibitor"):
        assert not is_positive_eligible(classify_comment(s).category), s


def test_only_an_explicit_inactive_is_negative_eligible():
    from np_core.data.annotation import is_negative_eligible
    assert is_negative_eligible(AnnotationCategory.EXPLICIT_INACTIVE)
    for c in (AnnotationCategory.EXPLICIT_ACTIVE, AnnotationCategory.CONTEXT_ONLY,
              AnnotationCategory.INCONCLUSIVE, AnnotationCategory.UNKNOWN,
              AnnotationCategory.ABSENT):
        assert not is_negative_eligible(c), c


# ---------------------------------------------------------------------------
# Absence, NaN and empty
# ---------------------------------------------------------------------------

def test_absent_comment_asserts_nothing():
    for v in (None, "", "   ", float("nan")):
        c = classify_comment(v)
        assert c.category is AnnotationCategory.ABSENT, repr(v)
        assert c.rule_id == "R-00-ABSENT"


def test_absent_and_unknown_are_distinguishable():
    """A NaN must not be reported as an unrecognised string."""
    assert classify_comment(float("nan")).category is AnnotationCategory.ABSENT
    assert classify_comment("something unrecognisable").category is AnnotationCategory.UNKNOWN


# ---------------------------------------------------------------------------
# The specific strings that carry the most weight
# ---------------------------------------------------------------------------

def test_the_u3_below_threshold_string_is_inconclusive_not_inactive():
    """2,5049 records say the curve was not measured. That is not a declared inactivity."""
    s = "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured"
    c = classify_comment(s)
    assert c.category is AnnotationCategory.INCONCLUSIVE
    assert c.rule_id == "R-30-U3-BELOW-THRESHOLD"


def test_the_u3_typo_is_matched_verbatim():
    """The source misspells 'response' as 'reponse'. Do not silently correct it."""
    assert classify_comment(
        "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured"
    ).rule_id == "R-30-U3-BELOW-THRESHOLD"
    # The correctly-spelled variant does not occur in this source and is not silently aliased.
    assert classify_comment(
        "Inhibition < 50% @ 10 uM and thus dose-response curve not measured"
    ).rule_id != "R-30-U3-BELOW-THRESHOLD"


def test_a_qualified_inactive_statement_is_still_inactive():
    """A trailing citation must not demote an inactivity claim to context."""
    s = "inactive at 300 uM, about 10% block at 1mM. Original reference for datapoint is pubmed_id: 1"
    c = classify_comment(s)
    assert c.category is AnnotationCategory.EXPLICIT_INACTIVE
    assert not is_positive_eligible(c.category)


def test_a_note_about_another_record_being_active_is_not_this_records_activity():
    s = "Note: corresponding IC50 reported as Active"
    c = classify_comment(s)
    assert c.category is not AnnotationCategory.EXPLICIT_ACTIVE


def test_toxicity_is_orthogonal_to_activity():
    for s in ("Low Risk Of Cardiac Issue Observed", "Lack Of Cardiac Toxicity", "Non-toxic"):
        assert classify_comment(s).category is AnnotationCategory.CONTEXT_ONLY


def test_not_tested_is_inconclusive_not_context():
    """'Not Tested' must not be positive-eligible: there is no numeric evidence to govern."""
    c = classify_comment("Not Tested")
    assert c.category is AnnotationCategory.INCONCLUSIVE
    assert not is_positive_eligible(c.category)


def test_an_antagonist_comment_is_never_positive_eligible():
    """332 records say 'Antagonist'. Negative modulation is not an active claim."""
    for s in ("Antagonist", "Inhibitor", "Non classical inhibitor"):
        c = classify_comment(s)
        assert not is_positive_eligible(c.category), (s, c.category)


def test_a_negated_toxicity_finding_is_not_read_as_toxicity():
    """'Non-toxic' must not fire the toxicity rule on the substring 'toxic'.

    The previous version ended both assertions in `or True`, so neither could fail. The first was in
    fact FALSE: the classifier returns CONTEXT_ONLY for "Non-toxic", which the old assertion denied.
    What the docstring claims - and what the classifier guarantees - is that a negated toxicity
    finding is not treated as a toxicity finding, which is asserted directly below.
    """
    result = classify_comment("Non-toxic")
    # The negated substring must not produce a toxicity classification.
    assert "TOXIC" not in str(result.category).upper(), (
        f"'Non-toxic' was classified as {result.category}")
    # And it is not a bare 'toxic' substring match.
    assert "non-toxic" not in (result.reason or "").lower(), result.reason


def test_no_response_is_not_directionless_context():
    """A lookbehind keeps 'no response' out of the response-descriptor rule."""
    for s in ("no response", "No response observed", "no measurable response"):
        c = classify_comment(s)
        assert c.rule_id != "R-46-RESPONSE-DESCRIPTOR", (s, c.rule_id)


def test_a_negative_finding_followed_by_a_citation_stays_negative():
    """A trailing provenance clause must not demote a negative claim to context."""
    s = "No inhibition. Original reference for datapoint is pubmed_id: 12345"
    c = classify_comment(s)
    assert c.category is AnnotationCategory.EXPLICIT_INACTIVE, c.rule_id
    assert not is_positive_eligible(c.category)


def test_showed_weak_affinity_is_not_an_active_claim():
    """'weak' must not be more active than 'moderate'; both are directionless."""
    assert not is_positive_eligible(classify_comment("Showed Weak Affinity").category)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def test_normalisation_is_semantic_free():
    assert normalise("  Active  ") == "active"
    assert normalise("NOT  ACTIVE") == "not active"
    # NFKC folds compatibility forms but does not change letters' meaning.
    assert normalise("Ｉｎａｃｔｉｖｅ") == "inactive"


def test_normalisation_does_not_merge_distinct_claims():
    assert normalise("active") != normalise("inactive")
    assert normalise("determined") != normalise("not determined")


# ---------------------------------------------------------------------------
# Determinism and traceability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("s", [
    "active", "inactive", "Not Active", "ND", "Substrate", "NA", "probe",
    "Interpretation: Specific Binding", "742610", "", None,
])
def test_classification_is_deterministic(s):
    a, b = classify_comment(s), classify_comment(s)
    assert a == b


def test_every_classification_names_its_rule():
    for s in ("active", "inactive", "unknown nonsense", "ND", "", None):
        c = classify_comment(s)
        assert c.rule_id
        assert c.reason


# ---------------------------------------------------------------------------
# Direction conflicts
# ---------------------------------------------------------------------------

def test_an_exact_potent_value_against_an_inactive_claim_is_a_conflict():
    assert detect_direction_conflict(
        AnnotationCategory.EXPLICIT_INACTIVE, 5.0, "="
    ) is True


def test_a_censored_bound_against_an_inactive_claim_is_not_a_conflict():
    """'>' already concedes the true value is weaker, which agrees with 'inactive'."""
    assert detect_direction_conflict(
        AnnotationCategory.EXPLICIT_INACTIVE, 30000.0, ">"
    ) is False


def test_a_weak_exact_value_against_an_inactive_claim_is_not_a_conflict():
    assert detect_direction_conflict(
        AnnotationCategory.EXPLICIT_INACTIVE, 50000.0, "="
    ) is False


def test_an_active_claim_never_conflicts_by_this_rule():
    assert detect_direction_conflict(AnnotationCategory.EXPLICIT_ACTIVE, 5.0, "=") is False


def test_a_missing_value_cannot_conflict():
    assert detect_direction_conflict(AnnotationCategory.EXPLICIT_INACTIVE, None, "=") is False

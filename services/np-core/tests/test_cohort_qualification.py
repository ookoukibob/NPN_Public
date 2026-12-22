"""Phase 3.3.1 — cohort-level categorical qualification.

Record-level eligibility says an observation is structurally usable. It does not say a usable
benchmark cohort exists. These tests pin the second question, including the pooling rules that
would otherwise manufacture a cohort out of incomparable experiments.
"""

from __future__ import annotations

import pytest

from np_core.data.cohort import (
    CLASS_ACTIVE,
    CLASS_NOT_ACTIVE,
    COHORT_ELIGIBLE,
    R_CONFLICT,
    R_DUPLICATE,
    R_INELIGIBLE_CLASS_SOURCE,
    R_MISSING_KEY,
    R_NO_CLASS,
    R_NUMERIC_MIXED,
    R_ONE_CLASS,
    R_UNKNOWN_OUTCOME,
    build_cohort_report,
    normalize_outcome,
    qualify_cohort,
    to_cohort_record,
)

A, N = "Active", "Not Active"


def rec(**kw):
    """One raw activity record, minimal but realistic."""
    base = {
        "activity_id": 1,
        "text_value": A,
        "standard_value": None,
        "standard_relation": None,
        "assay_chembl_id": "CHEMBL_A",
        "target_chembl_id": "CHEMBL_T1",
        "standard_type": "IC50",
    }
    base.update(kw)
    return base


def cohort_of(*records):
    parsed = [to_cohort_record(r)[0] for r in records]
    assert all(p is not None for p in parsed)
    key = parsed[0].cohort_key
    fields = to_cohort_record(records[0])[1]
    return qualify_cohort(key, fields, [p for p in parsed if p is not None])


# ---------------------------------------------------------------------------
# Single-class cohorts are not cohorts
# ---------------------------------------------------------------------------


def test_active_only_cohort_is_ineligible():
    r = cohort_of(rec(activity_id=1, text_value=A), rec(activity_id=2, text_value=A))
    assert r.qualified is False
    assert R_ONE_CLASS in r.reason_codes
    assert r.n_active == 2 and r.n_not_active == 0


def test_not_active_only_cohort_is_ineligible():
    r = cohort_of(rec(activity_id=1, text_value=N), rec(activity_id=2, text_value=N))
    assert r.qualified is False
    assert R_ONE_CLASS in r.reason_codes


def test_dual_class_same_assay_target_endpoint_is_eligible():
    r = cohort_of(rec(activity_id=1, text_value=A), rec(activity_id=2, text_value=N))
    assert r.qualified is True
    assert r.reason_codes == (COHORT_ELIGIBLE,)
    assert r.n_active == 1 and r.n_not_active == 1


def test_a_single_record_is_never_a_cohort():
    """The core distinction: one record can be eligible and still not form a cohort."""
    one = rec(activity_id=1, text_value=A)
    parsed, fields = to_cohort_record(one)
    assert parsed.eligible_record is True, "the record is structurally fine"
    r = qualify_cohort(parsed.cohort_key, fields, [parsed])
    assert r.qualified is False, "one eligible record is not a usable benchmark cohort"
    assert R_ONE_CLASS in r.reason_codes


# ---------------------------------------------------------------------------
# Pooling across assay / target / endpoint must not manufacture a cohort
# ---------------------------------------------------------------------------


def test_different_assays_do_not_pool():
    rep = build_cohort_report([
        rec(activity_id=1, text_value=A, assay_chembl_id="A1"),
        rec(activity_id=2, text_value=N, assay_chembl_id="A2"),
    ])
    assert len(rep.cohorts) == 2
    assert rep.qualified == []
    for c in rep.cohorts:
        assert R_ONE_CLASS in c.reason_codes


def test_different_targets_do_not_pool():
    rep = build_cohort_report([
        rec(activity_id=1, text_value=A, target_chembl_id="T1"),
        rec(activity_id=2, text_value=N, target_chembl_id="T2"),
    ])
    assert len(rep.cohorts) == 2
    assert rep.qualified == []


def test_different_endpoints_do_not_pool():
    rep = build_cohort_report([
        rec(activity_id=1, text_value=A, standard_type="IC50"),
        rec(activity_id=2, text_value=N, standard_type="Ki"),
    ])
    assert len(rep.cohorts) == 2
    assert rep.qualified == []


# ---------------------------------------------------------------------------
# Missing context fails closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["assay_chembl_id", "target_chembl_id", "standard_type"])
def test_a_missing_cohort_key_field_fails_closed(field):
    rep = build_cohort_report([rec(activity_id=1, **{field: None}),
                               rec(activity_id=2, text_value=N, **{field: None})])
    assert rep.qualified == []
    assert rep.n_records_without_key == 2
    assert rep.reason_tally[R_MISSING_KEY] == 2


def test_blank_string_key_field_is_treated_as_missing():
    rep = build_cohort_report([rec(activity_id=1, assay_chembl_id="   ")])
    assert rep.n_records_without_key == 1


# ---------------------------------------------------------------------------
# Task-type mixing, unknown outcomes, conflicts
# ---------------------------------------------------------------------------


def test_numeric_mixed_with_categorical_is_refused():
    r = cohort_of(rec(activity_id=1, text_value=A), rec(activity_id=2, text_value=N, standard_value=500.0))
    assert r.qualified is False
    assert R_NUMERIC_MIXED in r.reason_codes


def test_unknown_outcome_is_counted_and_never_a_class():
    """An unrecognised outcome is reported, not silently mapped to a class.

    It blocks the cohort only when it comes from a *usable* record — an ineligible record with
    no recognisable outcome was never going to supply one, so the two clean classes below still
    make a valid cohort. What must never happen is `"Maybe"` becoming `active` or `not_active`.
    """
    r = cohort_of(rec(activity_id=1, text_value=A),
                  rec(activity_id=2, text_value=N),
                  rec(activity_id=3, text_value="Maybe"))
    assert r.n_unknown_outcome == 1, "the unrecognised outcome must be counted"
    assert r.n_active == 1 and r.n_not_active == 1
    assert r.qualified is True, "two clean classes still form a cohort"


def test_a_comment_cannot_manufacture_a_class():
    """`activity_comment` mentioning 'Active' must not become a label."""
    raw = rec(activity_id=1, text_value=None, activity_comment="Not Active")
    parsed, fields = to_cohort_record(raw)
    assert parsed.outcome_class is None
    r = qualify_cohort(parsed.cohort_key, fields, [parsed])
    assert r.qualified is False
    assert R_NO_CLASS in r.reason_codes


def test_conflicting_evidence_blocks_the_cohort():
    r = cohort_of(rec(activity_id=1, text_value=A),
                  rec(activity_id=2, text_value=N, standard_value=10.0))
    assert r.qualified is False
    assert R_CONFLICT in r.reason_codes or R_NUMERIC_MIXED in r.reason_codes


# ---------------------------------------------------------------------------
# Duplicates and determinism
# ---------------------------------------------------------------------------


def test_duplicate_activity_ids_block_the_cohort():
    r = cohort_of(rec(activity_id=7, text_value=A), rec(activity_id=7, text_value=N))
    assert r.qualified is False
    assert R_DUPLICATE in r.reason_codes
    assert r.n_duplicates == 1


def test_output_is_independent_of_input_order():
    records = [
        rec(activity_id=1, text_value=A),
        rec(activity_id=2, text_value=N),
        rec(activity_id=3, text_value=A, assay_chembl_id="A2"),
        rec(activity_id=4, text_value=N, assay_chembl_id="A2"),
    ]
    forward = build_cohort_report(records).to_dict()
    backward = build_cohort_report(list(reversed(records))).to_dict()
    assert forward == backward


def test_reason_codes_are_machine_readable_and_versioned():
    r = cohort_of(rec(activity_id=1, text_value=A))
    d = r.to_dict()
    assert d["rule_version"].startswith("cohort-v")
    assert all(isinstance(c, str) for c in d["reason_codes"])
    assert d["qualified"] is False


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Active", CLASS_ACTIVE),
        ("active", CLASS_ACTIVE),
        ("  ACTIVE  ", CLASS_ACTIVE),
        ("Not Active", CLASS_NOT_ACTIVE),
        ("not  active", CLASS_NOT_ACTIVE),
        ("NOT ACTIVE", CLASS_NOT_ACTIVE),
        ("Maybe", None),
        ("", None),
        (None, None),
        ("inactive", None),          # not a canonical categorical spelling
        ("Not Determined", None),
    ],
)
def test_normalisation_is_exact_not_substring(raw, expected):
    assert normalize_outcome(raw) == expected


def test_active_is_not_matched_inside_not_active():
    """The substring trap: `"active" in "not active"` is True."""
    assert "active" in "not active"
    assert normalize_outcome("not active") == CLASS_NOT_ACTIVE
    assert normalize_outcome("active") == CLASS_ACTIVE


# ---------------------------------------------------------------------------
# Interaction with record-level eligibility
# ---------------------------------------------------------------------------


def test_an_ineligible_record_is_counted_not_dropped():
    r = cohort_of(rec(activity_id=1, text_value=A),
                  rec(activity_id=2, text_value="Maybe"))
    assert r.n_records == 2
    assert r.n_ineligible >= 1


def test_record_eligibility_and_cohort_qualification_are_separate_questions():
    """A record can pass its own check while its cohort still fails."""
    raw = rec(activity_id=1, text_value=A)
    parsed, fields = to_cohort_record(raw)
    assert parsed.eligible_record is True
    result = qualify_cohort(parsed.cohort_key, fields, [parsed])
    assert result.qualified is False


# ---------------------------------------------------------------------------
# Phase 3.3.1 review findings — a cohort must not qualify on refused records
# ---------------------------------------------------------------------------


def test_an_ineligible_record_cannot_supply_a_class():
    """The review constructed a FALSE QUALIFIED cohort; this pins the fix.

    `qualify_cohort` tallied classes over every record, so a record the annotation classifier had
    explicitly refused (`low_inhibition_single_concentration`) still filled the `not_active` slot.
    A class a reader is told to trust must not come from a record the record layer rejected.
    """
    a = rec(activity_id="E1A", text_value=A)
    b = {
        "activity_id": "E1B",
        "activity_comment": "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured",
        "text_value": N,
        "standard_value": None,
        "standard_relation": None,
        "assay_chembl_id": "CHEMBL_A",
        "target_chembl_id": "CHEMBL_T1",
        "standard_type": "IC50",
    }
    r = cohort_of(a, b)
    assert r.qualified is False, "a cohort qualified on a record the classifier refused"
    assert R_INELIGIBLE_CLASS_SOURCE in r.reason_codes
    assert r.n_not_active == 0, "the refused record must not fill the negative slot"
    assert r.n_ineligible == 1


def test_blank_activity_ids_cannot_hide_duplicates():
    """Duplicates used to be invisible when ids were blank, so exact duplicates qualified."""
    rows = [
        {**rec(activity_id=None, text_value=A)},
        {**rec(activity_id=None, text_value=A)},
        {**rec(activity_id=None, text_value=N)},
        {**rec(activity_id=None, text_value=N)},
    ]
    rep = build_cohort_report(rows)
    assert rep.qualified == [], "exact duplicate rows qualified a cohort"
    assert any(R_DUPLICATE in c.reason_codes for c in rep.ineligible)


def test_the_same_activity_id_is_a_duplicate_even_with_different_outcomes():
    r = cohort_of(rec(activity_id=7, text_value=A), rec(activity_id=7, text_value=N))
    assert r.qualified is False
    assert R_DUPLICATE in r.reason_codes


# ---------------------------------------------------------------------------
# Phase 3.3.1 closure — taxonomy-aware scope, without widening the task
# ---------------------------------------------------------------------------
# The benchmark vocabulary stays exactly {Active, Not Active}. What changes is that the audit can
# now tell a taxonomy-recognised outcome outside that set apart from a genuinely unknown string.
# A taxonomically richer source must NOT become more eligible.


def _scope_of(raw):
    rec, _ = to_cohort_record(raw)
    return rec


@pytest.mark.parametrize(
    "text,expected_scope",
    [
        ("Active", "accepted"),
        ("Not Active", "accepted"),
        ("inactive", "recognised_out_of_scope"),
        ("no effect", "recognised_out_of_scope"),
        ("no inhibition", "recognised_out_of_scope"),
        ("no detectable activity", "recognised_out_of_scope"),
        ("Not Determined", "recognised_out_of_scope"),
        ("Not Tested", "recognised_out_of_scope"),
    ],
)
def test_scope_distinguishes_recognised_from_unknown(text, expected_scope):
    parsed = _scope_of(rec(text_value=text))
    assert parsed.outcome_scope == expected_scope
    if expected_scope == "recognised_out_of_scope":
        assert parsed.outcome_class is None, (
            f"{text!r} must not be mapped to a cohort class"
        )


def test_a_genuinely_unknown_primary_outcome_is_unknown_not_out_of_scope():
    parsed = _scope_of(rec(text_value="Perhaps mildly"))
    assert parsed.outcome_scope == "unknown_primary"
    assert parsed.outcome_class is None


def test_a_recognised_out_of_scope_outcome_cannot_complete_a_cohort():
    """The strict vocabulary is unchanged: `inactive` is not a substitute for `Not Active`."""
    r = cohort_of(rec(activity_id=1, text_value="Active"),
                  rec(activity_id=2, text_value="inactive"))
    assert r.qualified is False
    assert r.n_active == 1 and r.n_not_active == 0
    assert r.n_recognised_out_of_scope >= 1


def test_comment_only_annotations_never_supply_a_class():
    for comment in ("Active", "Not Active"):
        rec_ = _scope_of(rec(activity_id=1, text_value=None, activity_comment=comment))
        assert rec_.outcome_class is None, f"comment {comment!r} became a class"
        assert rec_.outcome_scope == "comment_only"


def test_a_comment_cannot_override_a_valid_primary_class():
    rec_ = _scope_of(rec(activity_id=1, text_value="Active", activity_comment="Not Active"))
    assert rec_.outcome_class == "active", "the comment replaced the primary outcome"


def test_scope_precedence_counts_each_record_once():
    """A record with both a comment and a primary text is counted once, by the primary.

    The two rows below disagree between their primary outcome and their comment. What matters
    for the audit is that neither is counted twice and that a *disagreeing* record is not
    reported as cleanly `accepted`.
    """
    rows = [
        rec(activity_id=1, text_value="Active", activity_comment="Not Active"),
        rec(activity_id=2, text_value="Not Active", activity_comment="Active"),
    ]
    rep = build_cohort_report(rows)
    assert sum(rep.scope_tally.values()) == 2, "a record was counted twice"
    # The first row is conflicting and therefore ineligible; it must not be called accepted.
    first = to_cohort_record(rows[0])[0]
    assert first.eligible_record is False
    assert first.outcome_scope == "accepted_but_ineligible"


def test_the_audit_schema_version_is_separate_from_the_rule_version():
    """A reporting change must be distinguishable from a scientific one."""
    rep = build_cohort_report([])
    assert rep.rule_version == "cohort-v1", "the scientific rule did not change"
    assert rep.audit_schema_version == "cohort-audit-v2", "the audit representation changed"


def test_scope_does_not_change_input_order_independence():
    rows = [
        rec(activity_id=1, text_value="Active"),
        rec(activity_id=2, text_value="inactive"),
        rec(activity_id=3, text_value="Not Active"),
    ]
    a = build_cohort_report(rows).to_dict()
    b = build_cohort_report(list(reversed(rows))).to_dict()
    assert a == b


def test_a_taxonomy_rich_corpus_does_not_yield_a_cohort():
    """The regression this phase exists to prevent: richer taxonomy must not mean more cohorts."""
    rep = build_cohort_report([
        rec(activity_id=1, text_value="Active"),
        rec(activity_id=2, text_value="inactive"),
        rec(activity_id=3, text_value="no effect"),
        rec(activity_id=4, text_value="no inhibition"),
        rec(activity_id=5, text_value="no detectable activity"),
    ])
    assert rep.qualified == [], "recognised-but-out-of-scope outcomes widened the task"
    assert sum(rep.scope_tally.values()) == 5
    assert rep.scope_tally["accepted"] == 1
    assert rep.scope_tally["recognised_out_of_scope"] == 4

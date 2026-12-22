"""Annotation taxonomy tests — provenance, the U3 rules, and the substring trap.

The headline risk this file guards is not a crash; it is a *quiet* relabelling.
``"active"`` is a substring of ``"inactive"``, so a substring matcher turns 4 201
genuine actives into negatives and leaves no trace. ``test_no_substring_matching``
exists to make that failure impossible to reintroduce silently.

The second risk is fabrication: promoting a single-concentration screen
observation to a universal "inactive" label, or inventing a categorical outcome
the source never stated. ``test_u3_comment_only_is_rule_b`` and
``test_source_fields_are_preserved_verbatim`` pin that down.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from np_core.data.annotations import (
    CHECK_ORDER,
    EXACT_LEXEMES,
    PREFIX_LEXEMES,
    TAXONOMY_VERSION,
    TASK_GENERIC_BINARY,
    TASK_SINGLE_CONC_FUNCTIONAL,
    U3_COMMENT,
    AnnotationClass,
    Basis,
    Rule,
    build_inventory,
    classify_annotation,
    parse_concentrations,
)

#: The verbatim phrase as stored in the cache. Test-local so a change to the module
#: constant cannot silently change what the test asserts.
U3 = "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured"

#: A DRUGMATRIX binding assay description, as stored in the cache. It states no
#: percentage threshold, which is exactly why protocol check 4 cannot pass on it.
DRUGMATRIX_DESC = (
    "DRUGMATRIX: Muscarinic M4 radioligand binding (ligand: [3H] N-Methylscopolamine)"
)


def record(**overrides):
    """A minimal raw ChEMBL activity payload; only the fields under test are set."""
    base = {
        "activity_id": 1,
        "activity_comment": None,
        "text_value": None,
        "standard_text_value": None,
        "standard_type": "IC50",
        "standard_value": None,
        "standard_relation": None,
        "standard_units": None,
        "value": None,
        "relation": None,
        "units": None,
        "assay_type": "B",
        "assay_chembl_id": "CHEMBL1909173",
        "assay_description": DRUGMATRIX_DESC,
        "target_organism": "Homo sapiens",
        "target_chembl_id": "CHEMBL1821",
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# Rule A — phrase plus an independent source outcome
# --------------------------------------------------------------------------- #


def test_u3_plus_not_active_is_rule_a():
    """Rule A: the source itself says Not Active; keep both, label neither as universal."""
    result = classify_annotation(
        record(activity_comment=U3, text_value="Not Active", standard_text_value="Not active")
    )

    assert result.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    assert result.rule is Rule.A
    assert result.classification_basis is Basis.EXACT
    assert result.matched_field == "activity_comment"
    # Both source statements survive untouched.
    assert result.source.text_value == "Not Active"
    assert result.source.standard_text_value == "Not active"
    assert result.activity_comment_raw == U3
    # The class is explicitly not a universal inactivity label.
    assert result.annotation_class is not AnnotationClass.SOURCE_DECLARED_INACTIVE
    assert result.label_eligibility.eligible is False
    assert result.label_eligibility.task_scope == TASK_GENERIC_BINARY
    assert result.requires_review is False


def test_u3_rule_a_is_never_binary_training_eligible():
    result = classify_annotation(record(activity_comment=U3, text_value="Not Active"))
    assert result.label_eligibility.eligible is False
    assert result.exclusion_reason in {
        "protocol_threshold_not_stated",
        "task_not_declared_functional_screen",
    }
    assert result.label_eligibility.exclusion_reasons  # the full list is retained


# --------------------------------------------------------------------------- #
# Rule B — phrase in the comment only
# --------------------------------------------------------------------------- #


def test_u3_comment_only_is_rule_b():
    """Rule B: no categorical outcome anywhere, so none may be invented."""
    result = classify_annotation(record(activity_comment=U3, text_value=None))

    assert result.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    assert result.rule is Rule.B
    assert result.source.text_value is None
    assert result.label_eligibility.checks["source_primary_outcome_supports_reading"] is False
    assert result.exclusion_reason == "primary_outcome_absent"
    # A comment-only observation is context, so it goes to a human.
    assert result.requires_review is True
    # Nothing anywhere in the result claims "Not Active".
    payload = json.dumps(result.to_dict()).lower()
    assert "not active" not in payload
    assert "not_active" not in payload


# --------------------------------------------------------------------------- #
# Rule C — a numeric percentage measurement exists
# --------------------------------------------------------------------------- #


def test_u3_with_numeric_measurement_is_rule_c_and_value_preserved():
    """Rule C: preserve value/relation/units; never convert them to a binary label."""
    result = classify_annotation(
        record(
            activity_comment=U3,
            text_value=None,
            standard_type="% inhibition",
            standard_value="37.0",
            standard_relation="=",
            standard_units="%",
            assay_type="F",
            assay_description="Single concentration screen, 50% inhibition threshold",
        )
    )

    assert result.rule is Rule.C
    assert result.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    assert result.source.standard_value == "37.0"       # verbatim, not re-typed as float
    assert result.source.standard_relation == "="
    assert result.source.standard_units == "%"
    assert result.source.assay_chembl_id == "CHEMBL1909173"
    assert result.requires_review is True
    # A percentage readout is not a binding affinity, so the endpoint is untouched.
    assert result.source.standard_type == "% inhibition"


def test_threshold_percent_is_not_mistaken_for_a_measurement():
    """`< 50%` is a criterion; treating it as a result would make every U3 record Rule C."""
    result = classify_annotation(record(activity_comment=U3, text_value="Not Active"))
    assert result.rule is Rule.A
    assert result.annotation_subclass == "screen_negative_below_50pct_at_10uM"


def test_comment_internal_percentage_is_rule_c_without_inventing_a_standard_value():
    result = classify_annotation(
        record(
            activity_comment=(
                "inactive at 300 uM, about 10% block at 1mM. "
                "Original reference for datapoint is pubmed_id: 15033373"
            ),
            assay_type="F",
            assay_chembl_id="CHEMBL3638076",
            assay_description="Inhibition of Cav1.2 calcium current (whole cell patch clamp)",
        )
    )

    assert result.rule is Rule.C
    assert result.classification_basis is Basis.PREFIX
    assert result.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    # standard_value is null in the payload and stays null.
    assert result.source.standard_value is None
    assert any("percentage lives in activity_comment" in note for note in result.notes)
    # Two concentrations are stated, so the concentration check must fail.
    assert result.label_eligibility.checks["concentration_unambiguous"] is False
    assert "concentration_ambiguous" in result.label_eligibility.exclusion_reasons


# --------------------------------------------------------------------------- #
# Different concentration / unit
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("comment", "subclass", "concentration", "basis"),
    [
        # The verbatim cache string is in the exact table; every re-spelling is
        # reached through the documented prefix rule.
        ("Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured",
         "screen_negative_below_50pct_at_10uM", (10.0, "uM"), Basis.EXACT),
        ("Inhibition < 50 % @ 30 uM and thus dose-response curve not measured",
         "screen_negative_below_50pct_at_30uM", (30.0, "uM"), Basis.PREFIX),
        ("Inhibition < 50% @ 1 uM and thus dose-response curve not measured",
         "screen_negative_below_50pct_at_1uM", (1.0, "uM"), Basis.PREFIX),
        ("Inhibition < 50% @ 100 nM and thus dose-response curve not measured",
         "screen_negative_below_50pct_at_100nM", (100.0, "nM"), Basis.PREFIX),
        ("Inhibition < 50% @ 0.3 \u00b5M and thus dose-response curve not measured",
         "screen_negative_below_50pct_at_0.3uM", (0.3, "uM"), Basis.PREFIX),
    ],
)
def test_u3_other_concentrations_and_units(comment, subclass, concentration, basis):
    result = classify_annotation(record(activity_comment=comment, text_value="Not Active"))

    assert result.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    assert result.classification_basis is basis
    assert result.annotation_subclass == subclass
    parsed = parse_concentrations(comment)
    assert len(parsed) == 1
    assert (parsed[0][0], parsed[0][1]) == concentration
    # The raw string is preserved exactly as given, whatever the spelling.
    assert result.activity_comment_raw == comment


def test_unknown_concentration_unit_makes_eligibility_fail_loudly():
    """A unit outside the molar table is ambiguity, not a silent default."""
    comment = "Inhibition < 50 % @ 10 v/v and thus dose-response curve not measured"
    result = classify_annotation(record(activity_comment=comment, text_value="Not Active"))
    assert parse_concentrations(comment) == []
    assert result.label_eligibility.checks["concentration_unambiguous"] is False
    assert result.exclusion_reason == "concentration_absent"


# --------------------------------------------------------------------------- #
# Rule D — conflicting evidence
# --------------------------------------------------------------------------- #


def test_conflicting_primary_outcome_product_vs_comment():
    """Primary says Active, comment says sub-50 %: keep both, classify as conflicting."""
    result = classify_annotation(
        record(activity_comment=U3, text_value="Active", standard_text_value="Active")
    )

    assert result.annotation_class is AnnotationClass.CONFLICTING_EVIDENCE
    assert result.rule is Rule.D
    assert result.requires_review is True
    assert result.source.text_value == "Active"
    assert result.activity_comment_raw == U3
    assert result.exclusion_reason == "conflicting_source_fields"


def test_relation_equal_with_inactive_comment_is_conflicting_not_rewritten():
    """The 626-row family: a finite `=` value plus an 'inactive' comment.

    The classifier must preserve the operator verbatim and refuse to pick the
    convenient reading. Nothing here rewrites `=` into `>` or into a null.
    """
    result = classify_annotation(
        record(
            activity_comment="inactive",
            standard_type="EC50",
            standard_value="17700.0",
            standard_relation="=",
            standard_units="nM",
            assay_type="F",
            assay_chembl_id="CHEMBL1737984",
        )
    )

    assert result.annotation_class is AnnotationClass.CONFLICTING_EVIDENCE
    assert result.rule is Rule.D
    assert result.requires_review is True
    assert result.source.standard_relation == "="          # not rewritten
    assert result.source.standard_value == "17700.0"       # not rewritten
    assert result.source.standard_units == "nM"
    assert result.label_eligibility.eligible is False
    assert result.label_eligibility.exclusion_reason == "conflicting_source_fields"


def test_relation_equal_with_null_relation_is_also_conflicting():
    """A finite value with no operator still cannot be an 'inactive' claim."""
    result = classify_annotation(
        record(activity_comment="inactive", standard_value="10000.0", standard_relation=None)
    )
    assert result.annotation_class is AnnotationClass.CONFLICTING_EVIDENCE
    assert result.rule is Rule.D
    assert result.source.standard_relation is None


def test_censored_upper_bound_with_inactive_comment_is_consistent():
    """`> 10000 nM` plus 'inactive' is a properly censored negative, not a conflict."""
    result = classify_annotation(
        record(activity_comment="inactive", standard_value="10000.0", standard_relation=">")
    )
    assert result.annotation_class is AnnotationClass.SOURCE_DECLARED_INACTIVE
    assert result.rule is Rule.NONE
    assert result.requires_review is False
    assert result.source.standard_relation == ">"
    assert result.label_eligibility.eligible is True


def test_conflicting_value_and_comment_both_survive_serialisation():
    result = classify_annotation(
        record(activity_comment="Not Active", standard_value="5000", standard_relation="=")
    )
    payload = result.to_dict()
    assert payload["source"]["standard_relation"] == "="
    assert payload["source"]["standard_value"] == "5000"
    assert payload["activity_comment_raw"] == "Not Active"
    assert payload["annotation_class"] == "conflicting_evidence"
    assert payload["rule"] == "D"


# --------------------------------------------------------------------------- #
# The remaining taxonomy states
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("Not Determined", AnnotationClass.NOT_DETERMINED),
        ("not determined", AnnotationClass.NOT_DETERMINED),
        ("Not_determined", AnnotationClass.NOT_DETERMINED),
        ("ND(Insoluble)", AnnotationClass.NOT_DETERMINED),
        ("Not Tested", AnnotationClass.NOT_TESTED),
        ("not isolated", AnnotationClass.NOT_TESTED),
        ("Inconclusive", AnnotationClass.INCONCLUSIVE),
        ("inconclusive", AnnotationClass.INCONCLUSIVE),
        ("No data", AnnotationClass.NO_DATA),
        ("Antagonist", AnnotationClass.CONTEXTUAL_COMMENT),
    ],
)
def test_named_states(comment, expected):
    result = classify_annotation(record(activity_comment=comment))
    assert result.annotation_class is expected
    assert result.classification_basis is Basis.EXACT
    assert result.rule is Rule.NONE
    assert result.activity_comment_raw == comment
    assert result.label_eligibility.eligible is False


def test_not_determined_and_not_tested_are_distinct_and_carry_reasons():
    nd = classify_annotation(record(activity_comment="Not Determined"))
    nt = classify_annotation(record(activity_comment="Not Tested"))
    assert nd.annotation_class is not nt.annotation_class
    assert nd.exclusion_reason == "source_states_not_determined"
    assert nt.exclusion_reason == "source_states_not_tested"


def test_missing_annotation_is_no_data_and_never_a_label():
    """Absence of an annotation must not become inactive, nor active-because-numeric."""
    result = classify_annotation(record(standard_value="42.0", standard_relation="="))

    assert result.annotation_class is AnnotationClass.NO_DATA
    assert result.classification_basis is Basis.ABSENT
    assert result.activity_comment_raw is None
    assert result.annotation_normalized is None
    assert result.matched_field is None
    assert result.label_eligibility.eligible is False
    assert result.exclusion_reason == "no_annotation_present"
    assert result.requires_review is False


def test_missing_comment_falls_back_to_the_standard_text_field():
    """When the comment is empty the source outcome still decides — and stays visible."""
    result = classify_annotation(record(text_value="Not Active", standard_value="10000",
                                        standard_relation=">"))
    assert result.annotation_class is AnnotationClass.SOURCE_DECLARED_INACTIVE
    assert result.activity_comment_raw is None
    assert result.matched_field == "text_value"
    assert result.classification_basis is Basis.EXACT
    assert result.source.text_value == "Not Active"


def test_unrecognised_annotation_requires_review_rather_than_guessing():
    result = classify_annotation(record(activity_comment="Modest Activity Was Exemplified",
                                        standard_value="2200.0", standard_relation="="))

    assert result.annotation_class is AnnotationClass.UNCLASSIFIED_REQUIRES_REVIEW
    assert result.classification_basis is Basis.UNRECOGNISED
    assert result.requires_review is True
    assert result.source.standard_value == "2200.0"
    assert result.label_eligibility.eligible is False


def test_contextual_free_text_is_not_forced_into_review():
    result = classify_annotation(
        record(activity_comment="Original reference for datapoint is pubmed_id: 15033373")
    )
    assert result.annotation_class is AnnotationClass.CONTEXTUAL_COMMENT
    assert result.classification_basis is Basis.UNRECOGNISED
    assert result.requires_review is False


# --------------------------------------------------------------------------- #
# The substring trap
# --------------------------------------------------------------------------- #


def test_no_substring_matching():
    """A substring matcher would classify 'inactive' as active. Prove ours does not.

    This is the regression test for the whole taxonomy: 4 201 genuine actives carry
    an ``active`` comment, and every one of them contains the substring ``active``
    inside ``inactive``'s competitors. If matching ever becomes substring-based,
    these assertions fail immediately.
    """
    assert "active" in "inactive"  # the hazard, stated as a premise

    inactive = classify_annotation(record(activity_comment="inactive"))
    active = classify_annotation(record(activity_comment="active"))

    assert inactive.annotation_class is AnnotationClass.SOURCE_DECLARED_INACTIVE
    assert active.annotation_class is AnnotationClass.MEASURED_ACTIVE
    assert inactive.annotation_class is not active.annotation_class

    # Case folding must not blur the same boundary.
    assert classify_annotation(
        record(activity_comment="INACTIVE")).annotation_class is AnnotationClass.SOURCE_DECLARED_INACTIVE
    assert classify_annotation(
        record(activity_comment="ACTIVE")).annotation_class is AnnotationClass.MEASURED_ACTIVE

    # A word that merely contains "active" must not become an activity claim.
    for text in ("photoactive compound", "reactivate after washout", "non-active analogue"):
        result = classify_annotation(record(activity_comment=text))
        assert result.annotation_class is not AnnotationClass.MEASURED_ACTIVE, text
        assert result.annotation_class is not AnnotationClass.SOURCE_DECLARED_INACTIVE, text

    # "not active" must not be reached by a substring test on "active" either.
    assert classify_annotation(
        record(activity_comment="not active")).annotation_class is AnnotationClass.SOURCE_DECLARED_INACTIVE


def test_matching_tables_are_exact_or_prefix_only():
    """Structural guard: no lexeme may be declared with any other match kind."""
    for lexeme in EXACT_LEXEMES:
        assert lexeme.match == "exact", lexeme
    for lexeme in PREFIX_LEXEMES:
        assert lexeme.match == "prefix", lexeme
    # Prefixes must actually be prefixes of the phrase they are meant to capture.
    assert U3.casefold().startswith("inhibition < 50")
    assert "inactive at 300 uM, about 10% block".casefold().startswith("inactive at 300 um")


def test_classifier_source_has_no_substring_branch():
    """Read the module and fail if the match path ever tests membership of a string."""
    module = Path(__file__).resolve().parents[1] / "np_core" / "data" / "annotations.py"
    text = module.read_text(encoding="utf-8")
    match_body = text.split("def _match(", 1)[1].split("\ndef ", 1)[0]
    for forbidden in (" in folded", " in raw", " in annotation", " in text", " in value"):
        assert forbidden not in match_body, (forbidden, match_body)
    assert ".startswith(" in match_body
    assert "==" in match_body


# --------------------------------------------------------------------------- #
# Eligibility is computable, not decorative
# --------------------------------------------------------------------------- #


def test_eligibility_checks_are_six_named_booleans():
    result = classify_annotation(record(activity_comment=U3, text_value="Not Active"))
    checks = result.label_eligibility.checks
    assert tuple(checks) == CHECK_ORDER
    assert all(isinstance(v, bool) for v in checks.values())
    assert len(CHECK_ORDER) == 6


def test_eligibility_can_actually_pass_when_all_six_hold():
    """The functional-screening escape hatch must be reachable, or it is a fiction."""
    qualifying = record(
        activity_comment=U3,
        text_value="Not Active",
        assay_type="F",
        assay_description="Single-concentration screen, inhibition < 50% reported as inactive",
    )
    functional = classify_annotation(qualifying, task_scope=TASK_SINGLE_CONC_FUNCTIONAL)

    assert all(functional.label_eligibility.checks.values()), (
        functional.label_eligibility.check_notes)
    assert functional.label_eligibility.eligible is True
    assert functional.exclusion_reason is None

    # The same record is still excluded from generic binary training: the task
    # scope itself is one of the six checks.
    generic = classify_annotation(qualifying, task_scope=TASK_GENERIC_BINARY)
    assert generic.label_eligibility.eligible is False
    assert generic.exclusion_reason == "task_not_declared_functional_screen"
    # And the emitted class never becomes a universal inactivity label.
    assert functional.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
    assert generic.annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION


def test_each_check_failure_is_reported_individually():
    base = record(activity_comment=U3, text_value="Not Active")

    no_assay = classify_annotation({**base, "assay_chembl_id": None})
    assert no_assay.label_eligibility.checks["assay_chembl_id_present"] is False
    assert "assay_chembl_id_absent" in no_assay.label_eligibility.exclusion_reasons

    no_units = classify_annotation({**base, "standard_units": "nM"})
    assert no_units.label_eligibility.checks["concentration_unambiguous"] is False
    assert "concentration_conflicts_with_record_units" in no_units.label_eligibility.exclusion_reasons

    binding = classify_annotation(
        {**base, "assay_description": "50% inhibition threshold"},
        task_scope=TASK_SINGLE_CONC_FUNCTIONAL,
    )
    assert binding.label_eligibility.checks["assay_protocol_supports_threshold"] is True
    assert binding.label_eligibility.checks[
        "task_explicit_single_concentration_functional_screen"] is False
    assert binding.exclusion_reason == "assay_type_binding_not_functional"


def test_eligibility_is_json_serialisable():
    result = classify_annotation(record(activity_comment=U3, text_value="Not Active"))
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["label_eligibility"]["eligible"] is False
    assert isinstance(payload["label_eligibility"]["checks"], dict)
    assert payload["taxonomy_version"] == TAXONOMY_VERSION
    assert payload["taxonomy_version"] == "chembl-annotation-taxonomy/1.0.0"


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def test_source_fields_are_preserved_verbatim():
    """Every field the classifier looked at comes back byte-identical."""
    raw = record(
        activity_id=7599080,
        activity_comment=U3,
        text_value="Not Active",
        standard_text_value="Not active",
        standard_type="IC50",
        standard_value=None,
        standard_relation=None,
        standard_units=None,
        value=None,
        relation=None,
        units=None,
        assay_type="B",
        assay_chembl_id="CHEMBL1909173",
        assay_description=DRUGMATRIX_DESC,
    )
    result = classify_annotation(raw)

    assert result.activity_comment_raw == raw["activity_comment"]
    for key in (
        "activity_comment", "text_value", "standard_text_value", "standard_value",
        "standard_relation", "standard_units", "value", "relation", "units",
        "assay_type", "assay_chembl_id", "assay_description", "standard_type",
        "target_organism", "target_chembl_id", "activity_id",
    ):
        assert getattr(result.source, key) == raw[key], key

    # The classifier does not mutate the input payload.
    assert raw["activity_comment"] == U3
    assert raw["standard_relation"] is None


def test_normalised_form_is_casefolded_only_so_matching_cannot_be_smuggled():
    result = classify_annotation(record(activity_comment="  Inactive  "))
    assert result.activity_comment_raw == "  Inactive  "
    assert result.annotation_normalized == "inactive"


def test_build_inventory_groups_and_counts():
    rows = build_inventory(
        [
            record(activity_comment="active", standard_value="1.0", standard_relation="="),
            record(activity_comment="active", standard_value="2.0", standard_relation="="),
            record(activity_comment=U3, text_value="Not Active"),
            record(activity_comment=None),
        ]
    )
    by_annotation = {(r.annotation, r.annotation_class): r for r in rows}
    assert by_annotation[("active", "measured_active")].count == 2
    assert by_annotation[(U3, "low_inhibition_single_concentration")].count == 1
    assert by_annotation[(None, "no_data")].count == 1
    assert rows[0].count == 2  # sorted by count descending
    assert all(r.taxonomy_version == TAXONOMY_VERSION for r in rows)


# --------------------------------------------------------------------------- #
# Real-cache invariants (skipped when the gitignored cache is absent)
# --------------------------------------------------------------------------- #

CACHE_FILES_GLOB = ("data", "cache")


def _cache_files() -> list[Path]:
    """Raw ChEMBL cache files, if the gitignored cache is present."""
    repo_root = Path(__file__).resolve().parents[3]
    return sorted((repo_root.joinpath(*CACHE_FILES_GLOB)).rglob("chembl_act_*.json"))


def _v1_scope_activities() -> list[dict] | None:
    """The activities the shipped v1 build used, taken from today's cache.

    The cache is no longer what v1 was built from: every target was originally fetched as a single
    page and 82 of 139 were truncated at exactly 1000 rows, and later work paged through the
    remainder. The headline counts this module pins are properties of the v1 build, so they must be
    measured over the record set that build saw. Scoped from the manifest's per-target counts.
    """
    files = _cache_files()
    if not files:
        return None
    repo_root = Path(__file__).resolve().parents[3]
    manifest_path = repo_root / "data" / "datasets" / "cns_chembl_v1.manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    per_target = {
        str(r.get("chembl_target_id") or ""): int(r.get("fetched") or 0)
        for r in (manifest.get("ingestion_reports") or [])
    }
    by_target: dict[str, list[dict]] = {}
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            tid = str(activity.get("target_chembl_id") or "")
            by_target.setdefault(tid, []).append(activity)
    scoped: list[dict] = []
    for tid, expected in per_target.items():
        rows = by_target.get(tid, [])
        if expected and len(rows) < expected:
            raise AssertionError(
                f"target {tid}: cache holds {len(rows)} records, the v1 build used {expected}"
            )
        scoped.extend(rows[:expected] if len(rows) > expected else rows)
    return scoped


@pytest.mark.skipif(not _cache_files(), reason="raw ChEMBL cache not present")
def test_real_cache_u3_and_inactive_counts():
    """Pin the four headline numbers this workstream reports.

    Reads the cache once. It is gitignored and re-fetchable, so the test is skipped
    rather than failed when it is absent.
    """

    activities = _v1_scope_activities()
    assert activities is not None
    records = 0
    comments: dict[str, int] = {}
    u3_rules: dict[str, int] = {}
    active = inactive = None
    if True:
        for activity in activities:
            records += 1
            comment = activity.get("activity_comment")
            if comment:
                comments[comment] = comments.get(comment, 0) + 1
            if comment == U3:
                result = classify_annotation(activity)
                u3_rules[result.rule.value] = u3_rules.get(result.rule.value, 0) + 1

    assert records == 97_339
    assert len(comments) == 6_369
    assert comments[U3] == 1_917
    # Every U3 record in this cache carries text_value == "Not Active", so rule A.
    assert u3_rules == {"A": 1_917}
    assert comments["active"] + comments["Active"] == 4_201
    assert comments["inactive"] + comments["Inactive"] == 2_731

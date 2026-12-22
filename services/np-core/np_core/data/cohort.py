"""Cohort-level qualification for categorical ChEMBL outcomes.

Record-level eligibility answers "is this observation structurally usable as a categorical
candidate?". That is **not** the same question as "does a usable benchmark cohort exist?". A
single record labelled `Active` is a candidate observation; it is not a binary classification
cohort, and Phase 3.3's record-level verdict could not express that difference.

This module adds the cohort step as an explicit, separate decision. It is deliberately strict and
deterministic: a cohort qualifies only when one assay, one target and one endpoint contribute
records of **both** canonical classes, each with a primary declared text outcome and no numeric
measurement, and nothing in the group contradicts itself.

Design notes that matter scientifically:

* **Grouping must not pool across assay, target or endpoint.** Combining them to obtain both
  classes would manufacture a benchmark whose positive and negative examples come from different
  experiments — a comparison of assays dressed up as a comparison of compounds.
* **Numeric observations are a different task.** A cohort mixing measured values with text-only
  outcomes is refused, not silently filtered into shape.
* **Comments never become labels.** Only the primary text outcome fields count.
* **Unknown outcomes are not a class.** They are counted and reported.
* **Order independence.** Results depend on set membership, never on input order.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping

from .annotations import (
    AnnotationClass,
    SourceFields,
    classify_annotation,
)

#: Version of the cohort-qualification rule set. **Unchanged in the 3.3.1 closure**: the accepted
#: vocabulary, grouping key, eligibility and qualification decision are all identical.
COHORT_RULE_VERSION = "cohort-v1"

#: Version of the *audit representation* — the fields and counts the audit reports. Bumped
#: separately so a reporting change can never be mistaken for a scientific one.
COHORT_AUDIT_SCHEMA_VERSION = "cohort-audit-v2"

#: The canonical classes a generic binary categorical cohort needs.
CLASS_ACTIVE = "active"
CLASS_NOT_ACTIVE = "not_active"

#: Normalised primary-outcome spellings accepted as each class. Exact matches after case-folding
#: and whitespace collapse — never substring, because "not active" contains "active".
_OUTCOME_TO_CLASS: dict[str, str] = {
    "active": CLASS_ACTIVE,
    "not active": CLASS_NOT_ACTIVE,
}

#: Cohort key fields, in order. Every one must be present and non-empty or the cohort fails
#: closed: a cohort identified only by assay would pool different endpoints.
COHORT_KEY_FIELDS: tuple[str, ...] = (
    "assay_chembl_id",
    "target_chembl_id",
    "standard_type",
)

#: Stable reason codes.
COHORT_ELIGIBLE = "cohort_eligible"
R_MISSING_KEY = "cohort_key_incomplete"
R_ONE_CLASS = "cohort_has_only_one_class"
R_NO_CLASS = "cohort_has_no_recognised_class"
R_UNKNOWN_OUTCOME = "cohort_contains_unknown_outcome"
R_CONFLICT = "cohort_contains_conflicting_evidence"
R_NUMERIC_MIXED = "cohort_mixes_numeric_and_categorical_observations"
R_NO_RECORDS = "cohort_empty"
R_DUPLICATE = "cohort_contains_duplicate_records"
#: A record the record-level classifier refused must not supply a class. Without this the
#: cohort layer could qualify on a record the taxonomy explicitly rejected — a real false
#: positive, measured during review.
R_INELIGIBLE_CLASS_SOURCE = "cohort_class_supplied_by_ineligible_record"


def normalize_outcome(raw: Any) -> str | None:
    """Map a primary text outcome to a canonical class, or ``None``.

    Exact after case-fold and internal-whitespace collapse. No substring matching: `"active"` is a
    substring of `"not active"`, and a substring classifier would place every negative in the
    positive class.

    **This vocabulary is deliberately narrow** and Phase 3.3.1 closure did not widen it. A source
    that spells its outcome `inactive` is *recognised by the taxonomy* and still *out of scope*
    for this benchmark — see :class:`OutcomeScope`. Mapping those in would silently redefine the
    task, so they stay out.
    """
    if raw is None:
        return None
    text = " ".join(str(raw).split()).casefold()
    return _OUTCOME_TO_CLASS.get(text)


class OutcomeScope(str, Enum):
    """Why a record did or did not contribute a class — the audit's central distinction.

    Before this existed, the audit could only say "no recognised class", which conflated four
    genuinely different situations. A reader could not tell a source that spells its outcome
    `inactive` (recognised, just not this benchmark's vocabulary) from a string nobody
    recognises at all.
    """

    #: A primary text outcome in the accepted vocabulary **and** the record is eligible. This is
    #: the only scope that may supply a cohort class.
    ACCEPTED = "accepted"
    #: A class was assigned from an accepted primary outcome, but the record layer refused the
    #: record. It supplies no class. Kept separate so "accepted" cannot overstate usable labelled
    #: observations — measured before the split: 2 453 "accepted" was really 536 eligible plus
    #: 1 917 ineligible `low_inhibition_single_concentration` records.
    ACCEPTED_BUT_INELIGIBLE = "accepted_but_ineligible"
    #: The taxonomy recognised a *primary text outcome* that this benchmark does not accept
    #: (`inactive`, `no effect`, `no inhibition`, `no detectable activity`, …). Out of scope is
    #: **not** unknown, and it is never mapped to a class.
    RECOGNISED_OUT_OF_SCOPE = "recognised_out_of_scope"
    #: The classifier's match came from `activity_comment` only. Context, never a label.
    COMMENT_ONLY = "comment_only"
    #: A non-empty primary text outcome that the taxonomy itself does not recognise.
    UNKNOWN_PRIMARY = "unknown_primary"
    #: No primary text outcome and no relevant comment.
    ABSENT = "absent"


#: Classes that describe an activity outcome the taxonomy understands. Used to tell
#: "recognised but out of scope" apart from "no outcome asserted at all".
_OUTCOME_BEARING_CLASSES = frozenset(
    {
        AnnotationClass.MEASURED_ACTIVE,
        AnnotationClass.SOURCE_DECLARED_INACTIVE,
        AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION,
        AnnotationClass.INCONCLUSIVE,
        AnnotationClass.NOT_DETERMINED,
        AnnotationClass.NOT_TESTED,
        AnnotationClass.NO_DATA,
    }
)

_PRIMARY_FIELDS = frozenset({"text_value", "standard_text_value"})


def outcome_scope(record: CohortRecord, result: Any, declared: str | None) -> tuple[str, str | None]:
    """Classify the record's outcome scope. Returns ``(scope, canonical_class)``.

    Precedence, decided once here so no caller re-derives it: an accepted primary class wins;
    otherwise a taxonomy-recognised primary text outcome is out of scope; otherwise a
    comment-channel match is context; otherwise a non-empty unrecognised primary is unknown;
    otherwise absent. One source record is counted **once**.
    """
    if record.outcome_class is not None:
        # The vocabulary accepted the outcome. Whether the *record* may supply a class is a
        # separate fact, and conflating them made "accepted" overstate usable labels 4.6x.
        if record.eligible_record:
            return OutcomeScope.ACCEPTED.value, record.outcome_class
        return OutcomeScope.ACCEPTED_BUT_INELIGIBLE.value, None
    matched_field = getattr(result, "matched_field", None)
    annotation_class = getattr(result, "annotation_class", None)
    basis = getattr(getattr(result, "classification_basis", None), "value", None)
    has_primary_text = bool(declared and str(declared).strip())
    if has_primary_text and basis in ("absent", "unrecognised"):
        # The taxonomy did not understand this primary string at all. That is genuinely unknown,
        # not "recognised but out of scope" — the distinction the audit exists to make.
        return OutcomeScope.UNKNOWN_PRIMARY.value, None
    if has_primary_text and annotation_class in _OUTCOME_BEARING_CLASSES:
        # The taxonomy understood it; this benchmark does not accept it.
        return OutcomeScope.RECOGNISED_OUT_OF_SCOPE.value, None
    if matched_field is not None and matched_field not in _PRIMARY_FIELDS:
        return OutcomeScope.COMMENT_ONLY.value, None
    if has_primary_text:
        return OutcomeScope.UNKNOWN_PRIMARY.value, None
    return OutcomeScope.ABSENT.value, None


@dataclass(frozen=True)
class CohortRecord:
    """One observation as the cohort layer sees it, after record-level classification.

    Carries the provenance needed to explain *why* it did or did not supply a class. The raw
    source value is preserved; nothing is overwritten with a normalised string.
    """

    activity_id: str
    cohort_key: tuple[str, ...]
    outcome_class: str | None
    annotation_class: str
    has_numeric_value: bool
    eligible_record: bool
    exclusion_reason: str | None
    #: The primary text outcome exactly as the source gave it.
    primary_outcome_raw: str | None = None
    #: Which source field the classifier matched, and how (`exact`, `prefix`, …).
    matched_field: str | None = None
    classification_basis: str | None = None
    #: Why this record did or did not contribute a class — see `OutcomeScope`.
    outcome_scope: str = ""
    #: `OutcomeScope` member describing a refusal, when one applies.
    scope_reason: str | None = None


@dataclass(frozen=True)
class CohortResult:
    """Why a cohort does or does not qualify. Never a bare boolean."""

    key: tuple[str, ...]
    key_fields: dict[str, str | None]
    n_records: int
    n_active: int
    n_not_active: int
    n_unknown_outcome: int
    n_conflicting: int
    n_numeric: int
    n_ineligible: int
    n_duplicates: int
    qualified: bool
    reason_codes: tuple[str, ...]
    rule_version: str = COHORT_RULE_VERSION
    #: Per-cohort scope counts, so a reason can be explained without re-reading every record.
    n_recognised_out_of_scope: int = 0
    n_comment_only: int = 0
    n_unknown_primary: int = 0
    n_absent_outcome: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_key": list(self.key),
            "key_fields": dict(self.key_fields),
            "n_records": self.n_records,
            "n_active": self.n_active,
            "n_not_active": self.n_not_active,
            "n_unknown_outcome": self.n_unknown_outcome,
            "n_conflicting": self.n_conflicting,
            "n_numeric": self.n_numeric,
            "n_ineligible": self.n_ineligible,
            "n_duplicates": self.n_duplicates,
            "n_recognised_out_of_scope": self.n_recognised_out_of_scope,
            "n_comment_only": self.n_comment_only,
            "n_unknown_primary": self.n_unknown_primary,
            "n_absent_outcome": self.n_absent_outcome,
            "qualified": self.qualified,
            "reason_codes": list(self.reason_codes),
            "rule_version": self.rule_version,
        }


@dataclass
class CohortReport:
    """Whole-inventory result: every cohort, plus why records did or did not supply a class."""

    cohorts: list[CohortResult] = field(default_factory=list)
    n_records_seen: int = 0
    n_records_without_key: int = 0
    reason_tally: Counter = field(default_factory=Counter)
    #: One count per `OutcomeScope`. Each record is counted exactly once, by the precedence rule
    #: in `outcome_scope`, so the tally sums to the number of grouped records.
    scope_tally: Counter = field(default_factory=Counter)
    rule_version: str = COHORT_RULE_VERSION
    audit_schema_version: str = COHORT_AUDIT_SCHEMA_VERSION

    @property
    def qualified(self) -> list[CohortResult]:
        return [c for c in self.cohorts if c.qualified]

    @property
    def ineligible(self) -> list[CohortResult]:
        return [c for c in self.cohorts if not c.qualified]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "audit_schema_version": self.audit_schema_version,
            "n_records_seen": self.n_records_seen,
            "n_records_without_key": self.n_records_without_key,
            "n_cohorts": len(self.cohorts),
            "n_qualified": len(self.qualified),
            "n_ineligible": len(self.ineligible),
            "reason_tally": dict(self.reason_tally),
            "scope_tally": dict(self.scope_tally),
            "cohorts": [c.to_dict() for c in self.cohorts],
        }


def _key_of(record: Mapping[str, Any]) -> tuple[tuple[str, ...] | None, dict[str, str | None]]:
    fields: dict[str, str | None] = {}
    values: list[str] = []
    for name in COHORT_KEY_FIELDS:
        raw = record.get(name)
        text = None if raw is None else str(raw).strip()
        fields[name] = text
        if not text:
            return None, fields
        values.append(text)
    return tuple(values), fields


def to_cohort_record(record: Mapping[str, Any]) -> tuple[CohortRecord | None, dict[str, str | None]]:
    """Classify one raw activity record for the cohort layer.

    Record-level eligibility is consulted, not re-implemented: a record that the annotation
    classifier refuses is carried as ineligible so the cohort can report it rather than drop it
    silently.
    """
    key, key_fields = _key_of(record)
    if key is None:
        return None, key_fields

    source = SourceFields.from_record(record)
    result = classify_annotation(record, task_scope="categorical_outcome")
    declared = source.text_value if source.text_value else source.standard_text_value
    outcome = normalize_outcome(declared)

    base = CohortRecord(
        activity_id=str(source.activity_id or ""),
        cohort_key=key,
        outcome_class=outcome,
        annotation_class=result.annotation_class.value,
        has_numeric_value=source.standard_value is not None,
        eligible_record=result.eligible,
        exclusion_reason=result.exclusion_reason,
        primary_outcome_raw=None if declared is None else str(declared),
        matched_field=getattr(result, "matched_field", None),
        classification_basis=getattr(
            getattr(result, "classification_basis", None), "value", None
        ),
    )
    scope, _ = outcome_scope(base, result, declared)
    return replace(base, outcome_scope=scope), key_fields


def qualify_cohort(
    key: tuple[str, ...],
    key_fields: dict[str, str | None],
    records: list[CohortRecord],
) -> CohortResult:
    """Decide whether one cohort forms a valid generic binary categorical benchmark."""
    # **Only record-eligible observations may supply a class.** The review constructed a cohort
    # that qualified on a record the classifier had explicitly refused
    # (`low_inhibition_single_concentration`, `protocol_threshold_not_stated`): the tally counted
    # every record, so a refused observation still filled the `not_active` slot. A class a reader
    # is told to trust must not come from a record the record layer rejected.
    usable = [r for r in records if r.eligible_record]
    n_active = sum(1 for r in usable if r.outcome_class == CLASS_ACTIVE)
    n_not_active = sum(1 for r in usable if r.outcome_class == CLASS_NOT_ACTIVE)
    n_unknown = sum(1 for r in records if r.outcome_class is None)
    # An unknown outcome blocks the cohort only when it comes from a *usable* record: an
    # eligible observation whose outcome we cannot classify means the cohort's class tally is
    # incomplete. An ineligible record with no class was never going to contribute one.
    n_unknown_blocking = sum(
        1 for r in records if r.eligible_record and r.outcome_class is None
    )
    n_conflicting = sum(
        1 for r in records if r.annotation_class == AnnotationClass.CONFLICTING_EVIDENCE.value
    )
    n_numeric = sum(1 for r in records if r.has_numeric_value)
    n_ineligible = sum(1 for r in records if not r.eligible_record)
    #: Ineligible records that *would* have supplied a class — the dangerous subset.
    n_ineligible_classed = sum(
        1 for r in records if not r.eligible_record and r.outcome_class is not None
    )

    # Duplicate detection must not depend on the id being truthy: blank ids previously made
    # duplicate rows invisible. Identity falls back to the record's own content.
    identities = [_identity_of(r) for r in records]
    n_duplicates = len(identities) - len(set(identities))

    reasons: list[str] = []
    if not records:
        reasons.append(R_NO_RECORDS)
    if n_duplicates:
        reasons.append(R_DUPLICATE)
    if n_numeric:
        # A measured value and a declared text outcome are different tasks; mixing them would
        # silently compare a potency against a screening call.
        reasons.append(R_NUMERIC_MIXED)
    if n_conflicting:
        reasons.append(R_CONFLICT)
    if n_ineligible_classed:
        reasons.append(R_INELIGIBLE_CLASS_SOURCE)
    if n_unknown_blocking:
        reasons.append(R_UNKNOWN_OUTCOME)
    if not n_active and not n_not_active:
        reasons.append(R_NO_CLASS)
    elif not n_active or not n_not_active:
        reasons.append(R_ONE_CLASS)

    qualified = not reasons
    return CohortResult(
        key=key,
        key_fields=key_fields,
        n_records=len(records),
        n_active=n_active,
        n_not_active=n_not_active,
        n_unknown_outcome=n_unknown,
        n_conflicting=n_conflicting,
        n_numeric=n_numeric,
        n_ineligible=n_ineligible,
        n_duplicates=n_duplicates,
        qualified=qualified,
        reason_codes=tuple([COHORT_ELIGIBLE] if qualified else reasons),
        n_recognised_out_of_scope=sum(
            1 for r in records if r.outcome_scope == OutcomeScope.RECOGNISED_OUT_OF_SCOPE.value
        ),
        n_comment_only=sum(
            1 for r in records if r.outcome_scope == OutcomeScope.COMMENT_ONLY.value
        ),
        n_unknown_primary=sum(
            1 for r in records if r.outcome_scope == OutcomeScope.UNKNOWN_PRIMARY.value
        ),
        n_absent_outcome=sum(
            1 for r in records if r.outcome_scope == OutcomeScope.ABSENT.value
        ),
    )


def _identity_of(record: CohortRecord) -> tuple[str, str, str, str]:
    """Stable record identity that does not vanish when `activity_id` is blank.

    Two rows with no `activity_id` used to be indistinguishable from two distinct rows, so exact
    duplicates qualified. When an id *is* present it is the identity — two rows sharing an id are
    the same source record even if they claim different outcomes. Only when the id is blank does
    the content tuple stand in, which is order-independent and stable across runs.
    """
    if record.activity_id:
        return (record.activity_id, "", "", "")
    return (
        "",
        record.cohort_key[0] if record.cohort_key else "",
        record.outcome_class or "",
        record.annotation_class,
    )


def build_cohort_report(records: Iterable[Mapping[str, Any]]) -> CohortReport:
    """Qualify every cohort in an inventory. Order-independent by construction."""
    grouped: dict[tuple[str, ...], list[CohortRecord]] = defaultdict(list)
    key_fields_by_cohort: dict[tuple[str, ...], dict[str, str | None]] = {}
    report = CohortReport()

    for raw in records:
        report.n_records_seen += 1
        rec, fields = to_cohort_record(raw)
        if rec is None:
            report.n_records_without_key += 1
            report.reason_tally[R_MISSING_KEY] += 1
            continue
        grouped[rec.cohort_key].append(rec)
        key_fields_by_cohort.setdefault(rec.cohort_key, fields)
        report.scope_tally[rec.outcome_scope] += 1

    for key in sorted(grouped):
        result = qualify_cohort(key, key_fields_by_cohort[key], grouped[key])
        report.cohorts.append(result)
        for code in result.reason_codes:
            report.reason_tally[code] += 1
    return report

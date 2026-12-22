"""Provenance-preserving annotation classification for ChEMBL activity records.

Why this module exists
----------------------
A ChEMBL activity record carries several *independent* statements about the same
measurement: the standardised number (`standard_value` / `standard_relation` /
`standard_units`), the standardised text outcome (`standard_text_value`, and its
almost-always-identical twin `text_value`), the curator's free-text
`activity_comment`, and the assay identity (`assay_chembl_id`,
`assay_description`, `assay_type`). Each is evidence. Collapsing them into one
binary label throws away the part that says *what kind of observation* was made.

The concrete failure this module prevents: the phrase

    Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured

is a **single-concentration screen observation**. It is not a binding affinity,
not a weak binder, and not a universal statement of biological inactivity. A
pipeline that reads it as "inactive" fabricates a potency claim; a pipeline that
reads it as "not tested" erases a real measurement. Both are wrong, and neither
is recoverable after the fact unless the original strings were preserved.

Design rules
------------
1. **Nothing is rewritten.** Every source field is copied verbatim into the
   result. Classification adds; it never mutates.
2. **Matching is exact or a documented prefix — never substring.**
   ``"active"`` is a substring of ``"inactive"``. A substring classifier would
   relabel 4 201 genuine actives as inactive. ``_match`` therefore uses a
   case-folded dict lookup followed by an ordered ``str.startswith`` table, and
   there is no ``in`` test anywhere on the match path. ``tests/test_annotation_taxonomy.py``
   pins this with a regression test that fails if anyone reintroduces one.
3. **Absent is not a label.** A record with no annotation at all classifies as
   ``no_data``; it does not become ``inactive`` by default and it does not
   become ``active`` because it happens to carry a number.
4. **Unknown is visible.** A comment that mentions activity but matches no
   documented lexeme is ``unclassified_requires_review``, not
   ``contextual_comment``. Silence is reserved for comments that assert nothing.
5. **Training eligibility is computed, not asserted.** ``LabelEligibility`` runs
   six named checks on the record itself; ``checks`` carries each boolean and
   ``check_notes`` says why, so a reviewer can disagree with a specific check
   instead of with a verdict.

Field availability, measured on the shipped cache
-------------------------------------------------
Verified over the 139 cached payloads (97 339 activity records, 137 targets):

===========================  =========  =========
field                        non-null   notes
===========================  =========  =========
``activity_comment``            17 829   6 369 distinct non-empty values
``text_value``                   2 522   ``Not Active`` 2 453, ``No effect`` 28,
                                         ``Not_determined`` 26, ``No inhibition`` 9,
                                         ``No detectable activity`` 6
``standard_text_value``          2 522   same rows, case-normalised twin
``standard_value``              92 556
``standard_relation``           90 441
``standard_units``              93 751
``modality``                         0   always null in this cache
``standard_upper_value``             0   always null in this cache
===========================  =========  =========

So the brief's `TEXT_VALUE` field does exist and *does* carry ``Not Active``: it
is populated on 2 522 records, 2 453 of them the literal string ``Not Active``.
It is **not** always null. Where it disagrees with ``standard_text_value`` it is
only by casing/underscoring (``Not Active``/``Not active``,
``Not_determined``/``Not determined``, ``No detectable activity``/``No activity``
— 2 485 rows), so the two are one curation act stored twice, not two independent
observations. ``text_value`` is treated as the authoritative source string and
``standard_text_value`` is preserved alongside it.

Because ``text_value`` is populated, **every** record carrying the
single-concentration phrase in this cache also carries a source-declared
categorical outcome — see :func:`classify_annotation` rule A. Rule B (phrase in
``activity_comment`` only) is real and must be implemented, but it is
unexercised by this cache; the test suite constructs the case explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

#: Bumped whenever a lexeme, a class or a check changes meaning. Consumers that
#: persist a classification must store this with it.
TAXONOMY_VERSION = "chembl-annotation-taxonomy/1.0.0"

#: The phrase at the centre of this workstream, verbatim as it appears in the
#: cache (note: ``50%``, no space — the brief's ``50 %`` spelling matches 0
#: records). Kept as a constant so the report, the audit and the tests cannot
#: drift apart.
U3_COMMENT = "Inhibition < 50% @ 10 uM and thus dose-reponse curve not measured"


class AnnotationClass(str, Enum):
    """Closed taxonomy. A string outside this set is not a classification."""

    #: The source states the compound was active (``activity_comment == "active"``).
    MEASURED_ACTIVE = "measured_active"
    #: The source states inactivity, and the record does not contradict it.
    SOURCE_DECLARED_INACTIVE = "source_declared_inactive"
    #: Sub-threshold observation at a stated single concentration. Never a
    #: universal inactivity claim, never a binding affinity.
    LOW_INHIBITION_SINGLE_CONCENTRATION = "low_inhibition_single_concentration"
    #: The source says the result could not be interpreted.
    INCONCLUSIVE = "inconclusive"
    #: The source says the value/outcome was not determined.
    NOT_DETERMINED = "not_determined"
    #: The source says the compound was not tested.
    NOT_TESTED = "not_tested"
    #: No annotation present at all, or the source literally says "no data".
    NO_DATA = "no_data"
    #: Free-text context that asserts nothing about activity.
    CONTEXTUAL_COMMENT = "contextual_comment"
    #: Two source fields disagree about the outcome. Both are preserved.
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    #: Non-empty annotation that mentions activity but matches no lexeme.
    UNCLASSIFIED_REQUIRES_REVIEW = "unclassified_requires_review"


class Basis(str, Enum):
    """How the annotation string met the taxonomy."""

    EXACT = "exact"
    PREFIX = "prefix"
    ABSENT = "absent"
    UNRECOGNISED = "unrecognised"


class Rule(str, Enum):
    """Which of the four U3 rules decided the outcome."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    #: Em dash, per the specification: no U3 rule applied.
    NONE = "\u2014"


class _Role(str, Enum):
    """What an annotation lexeme claims. Drives the conflict logic."""

    ACTIVE = "active_claim"
    INACTIVE = "inactive_claim"
    LOW_INHIBITION = "low_inhibition"
    INCONCLUSIVE = "inconclusive"
    NOT_DETERMINED = "not_determined"
    NOT_TESTED = "not_tested"
    NO_DATA = "no_data"
    CONTEXT = "context"


@dataclass(frozen=True)
class Lexeme:
    """One entry of the matching table.

    ``match`` is either ``"exact"`` (whole case-folded string equality) or
    ``"prefix"`` (``str.startswith`` on the case-folded string). There is no
    third option, and no substring option, by design.
    """

    text: str
    match: str
    annotation_class: AnnotationClass
    role: _Role
    reason: str

    @property
    def folded(self) -> str:
        return self.text.casefold()


#: Exact, case-folded table. Order is irrelevant for exact lookup but is kept
#: alphabetical-ish and audited by ``tests/test_annotation_taxonomy.py``.
EXACT_LEXEMES: tuple[Lexeme, ...] = (
    Lexeme("active", "exact", AnnotationClass.MEASURED_ACTIVE, _Role.ACTIVE,
           "source activity_comment states the compound was active"),
    Lexeme("inactive", "exact", AnnotationClass.SOURCE_DECLARED_INACTIVE, _Role.INACTIVE,
           "source activity_comment states the compound was inactive"),
    Lexeme("not active", "exact", AnnotationClass.SOURCE_DECLARED_INACTIVE, _Role.INACTIVE,
           "source activity_comment states the compound was not active"),
    Lexeme("no effect", "exact", AnnotationClass.SOURCE_DECLARED_INACTIVE, _Role.INACTIVE,
           "source field states no effect was observed"),
    Lexeme("no inhibition", "exact", AnnotationClass.SOURCE_DECLARED_INACTIVE, _Role.INACTIVE,
           "source field states no inhibition was observed"),
    Lexeme("no detectable activity", "exact", AnnotationClass.SOURCE_DECLARED_INACTIVE,
           _Role.INACTIVE, "source field states no detectable activity"),
    Lexeme("inconclusive", "exact", AnnotationClass.INCONCLUSIVE, _Role.INCONCLUSIVE,
           "source states the result was inconclusive"),
    Lexeme("not determined", "exact", AnnotationClass.NOT_DETERMINED, _Role.NOT_DETERMINED,
           "source states the value was not determined"),
    Lexeme("not_determined", "exact", AnnotationClass.NOT_DETERMINED, _Role.NOT_DETERMINED,
           "source states the value was not determined (underscore spelling)"),
    Lexeme("nd(insoluble)", "exact", AnnotationClass.NOT_DETERMINED, _Role.NOT_DETERMINED,
           "source states not determined because the compound was insoluble"),
    Lexeme("not tested", "exact", AnnotationClass.NOT_TESTED, _Role.NOT_TESTED,
           "source states the compound was not tested"),
    Lexeme("not isolated", "exact", AnnotationClass.NOT_TESTED, _Role.NOT_TESTED,
           "source states the compound was not isolated, so nothing was measured"),
    Lexeme("no data", "exact", AnnotationClass.NO_DATA, _Role.NO_DATA,
           "source states there is no data"),
    # Mechanism annotations: they describe the mode of action of a compound, not
    # whether this record measured activity. They are context, never a label.
    Lexeme("agonist", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("antagonist", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("partial agonist", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("inverse agonist", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("inhibitor", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("substrate", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "mechanism annotation; says nothing about this record's outcome"),
    Lexeme("probe", "exact", AnnotationClass.CONTEXTUAL_COMMENT, _Role.CONTEXT,
           "curator marker; says nothing about this record's outcome"),
    # The single-concentration phrase, verbatim.
    Lexeme(U3_COMMENT, "exact", AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION,
           _Role.LOW_INHIBITION,
           "single-concentration sub-threshold screen observation"),
)

#: Prefix table. Ordered; the first matching entry wins. Every entry must be a
#: genuine leading prefix of the strings it is meant to capture, and each one is
#: listed here explicitly rather than being derived from a wildcard.
PREFIX_LEXEMES: tuple[Lexeme, ...] = (
    # Covers the verbatim phrase and its re-spellings at other concentrations or
    # units ("Inhibition < 50 % @ 30 uM ...", "Inhibition < 50% at 1 uM ...").
    # The threshold is part of the prefix because "< 50%" is what makes it a
    # sub-threshold observation rather than a measured inhibition.
    Lexeme("inhibition < 50", "prefix", AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION,
           _Role.LOW_INHIBITION,
           "single-concentration sub-threshold screen observation (prefix match)"),
    # "inactive at 300 uM, about 10% block at 1mM. Original reference ..." — the
    # curator calls it inactive but states a measured percentage block at a
    # single concentration, so it is a screen observation, not an affinity.
    Lexeme("inactive at 300 um", "prefix", AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION,
           _Role.LOW_INHIBITION,
           "single-concentration sub-threshold screen observation stated after 'inactive at'"),
)

#: Word-exact activity tokens. Used only to decide whether an *unmatched* comment
#: is context or needs review — never to assign a class.
_ACTIVITY_TOKEN = re.compile(r"\b(active|inactive|activity|inhibition|agonist|antagonist)\b",
                             re.IGNORECASE)

#: Molar units, canonical spelling. A unit outside this set makes a concentration
#: ambiguous rather than silently unconvertible.
MOLAR_UNITS: dict[str, str] = {
    "m": "M", "mm": "mM", "um": "uM", "\u00b5m": "uM", "\u03bcm": "uM",
    "nm": "nM", "pm": "pM", "fm": "fM",
}

_CONC_AT = re.compile(r"@\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z\u00b5\u03bc]+)")
_CONC_AT_WORD = re.compile(r"\bat\s+([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z\u00b5\u03bc]+)",
                           re.IGNORECASE)
#: A stated percentage. Two forms occur in the cache and they mean different things:
#:
#: * ``threshold`` — ``< 50%`` bounds the observation ("we did not reach 50 %"), so it
#:   is a *criterion*, not a measurement. Treating it as a numeric result is exactly
#:   the error rule C exists to prevent.
#: * ``measured`` — ``10% block`` / ``37% inhibition`` reports what was observed.
#:
#: Both word orders occur ("Inhibition < 50%" and "10% block"), so both are matched.
_PCT_STATED = re.compile(
    r"<\s*(?P<bound_value>[0-9]+(?:\.[0-9]+)?)\s*%"
    r"|(?P<measured_value>[0-9]+(?:\.[0-9]+)?)\s*%\s*(?:inhibition|block|inh)",
    re.IGNORECASE,
)
#: A percentage threshold stated by the assay protocol itself.
_PROTOCOL_THRESHOLD = re.compile(r"\b[0-9]{1,3}\s*%")

#: Relational operators under which a finite value *is* a measurable quantity, so a
#: concurrent inactivity claim contradicts it. ``>``/``>=`` are excluded: a
#: censored lower bound is a consistent way to report "no activity up to here".
_CONFLICTING_RELATIONS = frozenset({"=", "<", "<=", "~", "", None})


def _text(value: Any) -> str:
    """Coerce a payload field to text without inventing content."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("value", "name", "label"):
            if isinstance(value.get(key), str):
                return value[key]
        return ""
    return str(value)


def _num(value: Any) -> float | None:
    """Finite float or ``None``. Non-numeric strings stay unmeasured."""
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _match(annotation: str) -> tuple[Lexeme | None, Basis]:
    """Match a raw annotation string against the table.

    Exact case-folded equality first, then the ordered prefix table. Returns
    ``(lexeme, basis)`` or ``(None, ABSENT|UNRECOGNISED)``.

    There is deliberately no substring branch: see the module docstring.
    """
    raw = _text(annotation).strip()
    if not raw:
        return None, Basis.ABSENT
    folded = raw.casefold()
    for lexeme in EXACT_LEXEMES:
        if folded == lexeme.folded:
            return lexeme, Basis.EXACT
    for lexeme in PREFIX_LEXEMES:
        if folded.startswith(lexeme.folded):
            return lexeme, Basis.PREFIX
    return None, Basis.UNRECOGNISED


def _stated_percent(text: str) -> tuple[str | None, float | None, str | None]:
    """First stated percentage in ``text`` as ``(kind, value, matched_text)``.

    ``kind`` is ``"threshold"`` for a bound (``< 50%``), ``"measured"`` for an
    observed percentage (``10% block``), or ``None`` when nothing is stated.
    """
    m = _PCT_STATED.search(text or "")
    if m is None:
        return None, None, None
    if m.group("bound_value") is not None:
        return "threshold", _num(m.group("bound_value")), m.group(0)
    return "measured", _num(m.group("measured_value")), m.group(0)


def parse_concentrations(annotation: str) -> list[tuple[float, str, str]]:
    """Extract stated molar concentrations from an annotation string.

    Returns ``[(value, canonical_unit, raw_token), ...]``. ``@ 10 uM`` is
    preferred; a bare ``at 300 uM`` is accepted when no ``@`` form is present.
    Ambiguity is reported by returning more than one entry, never by choosing one.
    """
    raw = _text(annotation)
    tokens: list[tuple[float, str, str]] = []
    for pattern in (_CONC_AT, _CONC_AT_WORD):
        for m in pattern.finditer(raw):
            value = _num(m.group(1))
            unit_key = m.group(2).casefold()
            canonical = MOLAR_UNITS.get(unit_key)
            if value is None or canonical is None:
                continue
            tokens.append((value, canonical, m.group(0)))
        if tokens:
            break
    # De-duplicate while preserving order: "@ 10 uM" also matches nothing in the
    # second pattern, but "at 10 uM" matches both in some spellings.
    seen: set[tuple[float, str]] = set()
    unique: list[tuple[float, str, str]] = []
    for value, unit, token in tokens:
        if (value, unit) in seen:
            continue
        seen.add((value, unit))
        unique.append((value, unit, token))
    return unique


def _format_concentration(value: float, unit: str) -> str:
    text = f"{value:g}"
    return f"{text}{unit}"


@dataclass(frozen=True)
class SourceFields:
    """Every source field, verbatim. This object is never mutated or inferred."""

    activity_comment: str | None = None
    text_value: str | None = None
    standard_text_value: str | None = None
    standard_value: Any = None
    standard_relation: str | None = None
    standard_units: str | None = None
    value: Any = None
    relation: str | None = None
    units: str | None = None
    assay_type: str | None = None
    assay_chembl_id: str | None = None
    assay_description: str | None = None
    standard_type: str | None = None
    target_organism: str | None = None
    target_chembl_id: str | None = None
    activity_id: Any = None
    bao_label: str | None = None
    document_chembl_id: str | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "SourceFields":
        def keep(key: str) -> Any:
            return record.get(key)

        def keep_text(key: str) -> str | None:
            value = record.get(key)
            if value is None:
                return None
            text = value if isinstance(value, str) else str(value)
            return text if text != "" else None

        return cls(
            activity_comment=keep_text("activity_comment"),
            text_value=keep_text("text_value"),
            standard_text_value=keep_text("standard_text_value"),
            standard_value=keep("standard_value"),
            standard_relation=keep_text("standard_relation"),
            standard_units=keep_text("standard_units"),
            value=keep("value"),
            relation=keep_text("relation"),
            units=keep_text("units"),
            assay_type=keep_text("assay_type"),
            assay_chembl_id=keep_text("assay_chembl_id"),
            assay_description=keep_text("assay_description"),
            standard_type=keep_text("standard_type"),
            target_organism=keep_text("target_organism"),
            target_chembl_id=keep_text("target_chembl_id"),
            activity_id=keep("activity_id"),
            bao_label=keep_text("bao_label"),
            document_chembl_id=keep_text("document_chembl_id"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_comment": self.activity_comment,
            "text_value": self.text_value,
            "standard_text_value": self.standard_text_value,
            "standard_value": self.standard_value,
            "standard_relation": self.standard_relation,
            "standard_units": self.standard_units,
            "value": self.value,
            "relation": self.relation,
            "units": self.units,
            "assay_type": self.assay_type,
            "assay_chembl_id": self.assay_chembl_id,
            "assay_description": self.assay_description,
            "standard_type": self.standard_type,
            "target_organism": self.target_organism,
            "target_chembl_id": self.target_chembl_id,
            "activity_id": self.activity_id,
            "bao_label": self.bao_label,
            "document_chembl_id": self.document_chembl_id,
        }


#: Task scopes a label can be consumed by.
TASK_GENERIC_BINARY = "generic_binary"
TASK_SINGLE_CONC_FUNCTIONAL = "single_concentration_functional_screening"
#: Assay-declared categorical outcomes (``text_value`` = Active / Not Active) with no numeric
#: measurement. A *different* task from generic binary: it predicts what the assay declared, not
#: a potency, and its two classes must be treated symmetrically.
TASK_CATEGORICAL_OUTCOME = "categorical_outcome"

#: Every task scope the eligibility framework knows about.
TASK_SCOPES: tuple[str, ...] = (
    TASK_GENERIC_BINARY,
    TASK_SINGLE_CONC_FUNCTIONAL,
    TASK_CATEGORICAL_OUTCOME,
)

#: Version of the eligibility rule registry. Bumping this invalidates every stored verdict, so a
#: record's ``eligibility_rule_id`` always identifies the rule that produced it.
ELIGIBILITY_RULE_VERSION = "elig-v1"

#: The exclusion reason required by the F4 decision: a categorical outcome the source declared in
#: ``text_value`` is not a quantitative measurement and must not enter the quantitative binary
#: cohort, in **either** direction.
CATEGORICAL_NOT_QUANTITATIVE = "categorical_outcome_not_eligible_for_quantitative_training"

#: Check identifiers, in evaluation order. The first failing check supplies
#: ``exclusion_reason``; all of them are reported in ``checks``.
CHECK_ORDER: tuple[str, ...] = (
    "source_primary_outcome_supports_reading",
    "assay_chembl_id_present",
    "concentration_unambiguous",
    "assay_protocol_supports_threshold",
    "task_explicit_single_concentration_functional_screen",
    "label_not_universal_inactivity",
)


@dataclass(frozen=True)
class LabelEligibility:
    """Computable training-eligibility verdict.

    ``eligible`` is true only when every check in ``CHECK_ORDER`` passed.
    ``exclusion_reason`` is the first failure in that order, so the value is
    deterministic across runs; ``exclusion_reasons`` carries all of them and
    ``checks`` / ``check_notes`` carry the evidence.
    """

    eligible: bool
    exclusion_reason: str | None
    task_scope: str
    checks: dict[str, bool] = field(default_factory=dict)
    check_notes: dict[str, str] = field(default_factory=dict)
    exclusion_reasons: tuple[str, ...] = ()
    #: Which rule produced this verdict, e.g. ``elig-v1/measured_active/generic_binary``.
    #: Versioned so a stored verdict can always be traced to the rule that made it.
    rule_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "exclusion_reason": self.exclusion_reason,
            "exclusion_reasons": list(self.exclusion_reasons),
            "task_scope": self.task_scope,
            "checks": dict(self.checks),
            "check_notes": dict(self.check_notes),
            "rule_id": self.rule_id,
        }


@dataclass(frozen=True)
class AnnotationResult:
    """Full classification of one activity record's annotation.

    Provenance contract: ``activity_comment_raw`` and every entry of ``source``
    are byte-for-byte what the payload held. Nothing downstream needs the
    original payload to reconstruct the input.
    """

    activity_comment_raw: str | None
    annotation_normalized: str | None
    annotation_class: AnnotationClass
    classification_basis: Basis
    rule: Rule
    label_eligibility: LabelEligibility
    exclusion_reason: str | None
    requires_review: bool
    taxonomy_version: str
    annotation_subclass: str | None
    matched_field: str | None
    matched_lexeme: str | None
    matched_reason: str | None
    source: SourceFields
    notes: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.label_eligibility.eligible

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_comment_raw": self.activity_comment_raw,
            "annotation_normalized": self.annotation_normalized,
            "annotation_class": self.annotation_class.value,
            "annotation_subclass": self.annotation_subclass,
            "classification_basis": self.classification_basis.value,
            "rule": self.rule.value,
            "label_eligibility": self.label_eligibility.to_dict(),
            "eligible": self.label_eligibility.eligible,
            "exclusion_reason": self.exclusion_reason,
            "requires_review": self.requires_review,
            "taxonomy_version": self.taxonomy_version,
            "matched_field": self.matched_field,
            "matched_lexeme": self.matched_lexeme,
            "matched_reason": self.matched_reason,
            "notes": list(self.notes),
            "source": self.source.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #

_INACTIVE_FAMILY = {
    AnnotationClass.SOURCE_DECLARED_INACTIVE,
}
_PRIMARY_FIELD_ORDER = ("text_value", "standard_text_value")


def _primary_outcome(source: SourceFields) -> tuple[Lexeme | None, Basis, str | None]:
    """The source's own categorical outcome, from the text fields.

    ``text_value`` is preferred; ``standard_text_value`` is its case-normalised
    twin and is consulted only when the former is empty. Both are preserved
    regardless, so a disagreement stays visible in ``source``.
    """
    for name in _PRIMARY_FIELD_ORDER:
        value = getattr(source, name)
        lexeme, basis = _match(value)
        if lexeme is not None:
            return lexeme, basis, name
    for name in _PRIMARY_FIELD_ORDER:
        if getattr(source, name):
            # Populated but not in the vocabulary: report the field, not a class.
            return None, Basis.UNRECOGNISED, name
    return None, Basis.ABSENT, None


def _subclass_for(chunk: int | None, concentration: str | None) -> str | None:
    if concentration is None:
        return None
    if chunk is None:
        return f"screen_negative_at_{concentration}"
    return f"screen_negative_below_{chunk}pct_at_{concentration}"


def _low_inhibition_eligibility(
    *,
    source: SourceFields,
    primary: Lexeme | None,
    concentrations: Sequence[tuple[float, str, str]],
    task_scope: str,
) -> LabelEligibility:
    """The six named checks for single-concentration screen observations."""
    checks: dict[str, bool] = {}
    notes: dict[str, str] = {}
    reasons: list[str] = []

    # 1. The source's own primary outcome must support the screen-level reading.
    if primary is None:
        checks[CHECK_ORDER[0]] = False
        notes[CHECK_ORDER[0]] = "no categorical outcome in text_value/standard_text_value"
        reasons.append("primary_outcome_absent")
    elif primary.role is _Role.INACTIVE:
        checks[CHECK_ORDER[0]] = True
        notes[CHECK_ORDER[0]] = f"source text field says {primary.text!r}"
    else:
        checks[CHECK_ORDER[0]] = False
        notes[CHECK_ORDER[0]] = (
            f"source text field says {primary.text!r}, which does not support a "
            "screen-negative reading"
        )
        reasons.append("primary_outcome_contradicts_screen_negative_reading")

    # 2. Assay identity must be present, or the label cannot be assay-specific.
    assay_id = (source.assay_chembl_id or "").strip()
    checks[CHECK_ORDER[1]] = bool(assay_id)
    notes[CHECK_ORDER[1]] = f"assay_chembl_id={assay_id!r}"
    if not assay_id:
        reasons.append("assay_chembl_id_absent")

    # 3. Concentration and units must be unambiguous at the annotation level.
    if len(concentrations) == 1:
        value, unit, token = concentrations[0]
        record_units = (source.standard_units or "").strip()
        conflict = bool(record_units) and record_units not in {"%"} and record_units != unit
        if value <= 0:
            checks[CHECK_ORDER[2]] = False
            notes[CHECK_ORDER[2]] = f"non-positive concentration {token!r}"
            reasons.append("concentration_non_positive")
        elif conflict:
            checks[CHECK_ORDER[2]] = False
            notes[CHECK_ORDER[2]] = (
                f"annotation states {token!r} but standard_units={record_units!r}"
            )
            reasons.append("concentration_conflicts_with_record_units")
        else:
            checks[CHECK_ORDER[2]] = True
            notes[CHECK_ORDER[2]] = (
                f"one concentration {value:g} {unit} from {token!r}; "
                f"standard_units={record_units or None!r}"
            )
    elif not concentrations:
        checks[CHECK_ORDER[2]] = False
        notes[CHECK_ORDER[2]] = "no molar concentration stated in the annotation"
        reasons.append("concentration_absent")
    else:
        checks[CHECK_ORDER[2]] = False
        notes[CHECK_ORDER[2]] = (
            "multiple concentrations stated "
            + ", ".join(token for _, _, token in concentrations)
        )
        reasons.append("concentration_ambiguous")

    # 4. Does the assay protocol itself support the stated threshold?
    #    Test: the annotation states a numeric percentage threshold, and the
    #    protocol text (assay_description) states a numeric percentage of its
    #    own. We cannot validate a threshold the protocol never mentions.
    description = (source.assay_description or "")
    pct_kind, annotation_pct, annotation_pct_text = _stated_percent(
        source.activity_comment or ""
    )
    protocol_threshold = _PROTOCOL_THRESHOLD.search(description)
    if pct_kind != "threshold":
        checks[CHECK_ORDER[3]] = False
        notes[CHECK_ORDER[3]] = "annotation states no numeric percentage threshold"
        reasons.append("no_threshold_in_annotation")
    elif protocol_threshold is None:
        checks[CHECK_ORDER[3]] = False
        notes[CHECK_ORDER[3]] = (
            "assay_description states no percentage threshold, so the annotation's "
            f"{annotation_pct_text!r} threshold cannot be corroborated from "
            "available fields"
        )
        reasons.append("protocol_threshold_not_stated")
    else:
        checks[CHECK_ORDER[3]] = True
        notes[CHECK_ORDER[3]] = (
            f"annotation {annotation_pct_text!r} vs protocol "
            f"{protocol_threshold.group(0)!r}"
        )

    # 5. The consuming task must be an explicit single-concentration functional
    #    screen, and the assay must actually be functional.
    assay_type = (source.assay_type or "").strip()
    task_ok = task_scope == TASK_SINGLE_CONC_FUNCTIONAL
    assay_ok = assay_type == "F"
    checks[CHECK_ORDER[4]] = task_ok and assay_ok
    if not task_ok:
        notes[CHECK_ORDER[4]] = f"task scope is {task_scope!r}, not a functional screen"
        reasons.append("task_not_declared_functional_screen")
    elif not assay_ok:
        notes[CHECK_ORDER[4]] = (
            f"assay_type={assay_type!r}; the record declares a "
            f"{'binding' if assay_type == 'B' else 'non-functional'} assay, so a "
            "functional-screening benchmark does not cover it"
        )
        reasons.append("assay_type_binding_not_functional")
    else:
        notes[CHECK_ORDER[4]] = f"task scope {task_scope!r} and assay_type={assay_type!r}"

    # 6. The label itself must not be represented as universal inactivity. This is
    #    a property of the emitted class, so it is true for this class by
    #    construction and false for the class this module refuses to emit here.
    checks[CHECK_ORDER[5]] = True
    notes[CHECK_ORDER[5]] = (
        "emitted class is low_inhibition_single_concentration, never "
        "source_declared_inactive, so no universal inactivity is asserted"
    )

    eligible = all(checks[name] for name in CHECK_ORDER)
    return LabelEligibility(
        eligible=eligible,
        exclusion_reason=None if eligible else reasons[0],
        exclusion_reasons=() if eligible else tuple(reasons),
        task_scope=task_scope,
        checks=checks,
        check_notes=notes,
    )


# One explicit eligibility decision per (annotation class, task scope).
#
# F4 (Phase 3.3): the previous implementation returned `eligible=True` with an empty `checks`
# dict for every class that was not in a seven-entry exclusion table. Measured: 60 of 62
# class/scope combinations ran no check at all, and 581 records whose only outcome was the text
# "Not Active" became quantitative training negatives while the *symmetric* positivity case
# (text "Active", no numeric value) was excluded as `no_numeric_measurement`.
#
# Every combination now appears here. A class/scope pair absent from this table is **ineligible**
# — `_verdict` refuses by default rather than permitting by default.

#: Exclusion reasons for classes that assert no usable outcome, whatever the scope.
_NO_OUTCOME: dict[AnnotationClass, str] = {
    AnnotationClass.CONFLICTING_EVIDENCE: "conflicting_source_fields",
    AnnotationClass.UNCLASSIFIED_REQUIRES_REVIEW: "annotation_not_recognised",
    AnnotationClass.INCONCLUSIVE: "source_states_inconclusive",
    AnnotationClass.NOT_DETERMINED: "source_states_not_determined",
    AnnotationClass.NOT_TESTED: "source_states_not_tested",
    AnnotationClass.NO_DATA: "no_annotation_present",
    AnnotationClass.CONTEXTUAL_COMMENT: "annotation_asserts_no_outcome",
}

#: Classes whose outcome is categorical in the source (`text_value`), not quantitative.
_CATEGORICAL_CLASSES = frozenset(
    {AnnotationClass.MEASURED_ACTIVE, AnnotationClass.SOURCE_DECLARED_INACTIVE}
)


def _has_numeric(source: "SourceFields") -> bool:
    return _num(source.standard_value) is not None


def _rule_id(annotation_class: Any, task_scope: str) -> str:
    """Traceable rule identity. Accepts an unrecognised value so it can be *refused*, not crash."""
    name = getattr(annotation_class, "value", None)
    if not isinstance(name, str):
        name = f"unregistered:{annotation_class!r}"
    return f"{ELIGIBILITY_RULE_VERSION}/{name}/{task_scope}"


def _eligibility_for(
    annotation_class: AnnotationClass,
    *,
    task_scope: str,
    source: "SourceFields",
    reason: str,
    basis: Basis | None = None,
    notes: Sequence[str] = (),
    checks: Mapping[str, bool] | None = None,
) -> "LabelEligibility":
    """The single eligibility decision. Every path through it is explicit.

    Ordering: no-outcome classes first (they are ineligible in every scope); then the
    categorical/quantitative split; then the single-concentration family, whose six-check
    verdict is computed by `_low_inhibition_eligibility` and only reaches here for the classes
    that are not that family.
    """
    rule_id = _rule_id(annotation_class, task_scope)
    given_checks = dict(checks or {})

    if annotation_class in _NO_OUTCOME:
        exclusion = _NO_OUTCOME[annotation_class]
        if annotation_class is AnnotationClass.NO_DATA and basis is not Basis.ABSENT:
            exclusion = "source_states_no_data"
        return LabelEligibility(
            eligible=False,
            exclusion_reason=exclusion,
            exclusion_reasons=(exclusion,),
            task_scope=task_scope,
            checks=given_checks,
            check_notes={"basis": reason},
            rule_id=rule_id,
        )

    if annotation_class in _CATEGORICAL_CLASSES:
        has_value = _has_numeric(source)
        if task_scope == TASK_GENERIC_BINARY:
            # The F4 decision. A categorical outcome is not a measurement, so it cannot join a
            # cohort whose other side is quantitative — and the rule is applied in BOTH
            # directions so neither class is advantaged.
            if not has_value:
                return LabelEligibility(
                    eligible=False,
                    exclusion_reason=CATEGORICAL_NOT_QUANTITATIVE,
                    exclusion_reasons=(CATEGORICAL_NOT_QUANTITATIVE,),
                    task_scope=task_scope,
                    checks={"numeric_measurement_present": False},
                    check_notes={
                        "basis": reason,
                        "why": (
                            "the source declared a categorical outcome with no numeric "
                            "measurement; a text outcome is not a quantitative label and must "
                            "not enter a cohort whose positive class is quantitative"
                        ),
                    },
                    rule_id=rule_id,
                )
            return LabelEligibility(
                eligible=True,
                exclusion_reason=None,
                exclusion_reasons=(),
                task_scope=task_scope,
                checks={"numeric_measurement_present": True},
                check_notes={"basis": reason},
                rule_id=rule_id,
            )

        if task_scope == TASK_CATEGORICAL_OUTCOME:
            # Symmetric: both classes need a declared text outcome, no numeric value, and a
            # named assay. Cohort-level symmetry (both classes present in one assay) is a
            # property of the cohort, checked by `categorical_cohort_report`, not per record.
            has_text = bool(
                _text(source.text_value).strip() or _text(source.standard_text_value).strip()
            )
            has_assay = bool(_text(source.assay_chembl_id).strip())
            ok = has_text and not has_value and has_assay
            reasons: list[str] = []
            if not has_text:
                reasons.append("no_primary_text_outcome")
            if has_value:
                reasons.append("record_carries_a_numeric_measurement")
            if not has_assay:
                reasons.append("assay_not_identified")
            return LabelEligibility(
                eligible=ok,
                exclusion_reason=None if ok else reasons[0],
                exclusion_reasons=() if ok else tuple(reasons),
                task_scope=task_scope,
                checks={
                    "primary_text_outcome_present": has_text,
                    "numeric_value_absent": not has_value,
                    "assay_identified": has_assay,
                },
                check_notes={"basis": reason},
                rule_id=rule_id,
            )

        # Categorical classes cannot satisfy the single-concentration functional scope.
        return LabelEligibility(
            eligible=False,
            exclusion_reason="scope_does_not_apply_to_categorical_outcome",
            exclusion_reasons=("scope_does_not_apply_to_categorical_outcome",),
            task_scope=task_scope,
            checks=given_checks,
            check_notes={"basis": reason},
            rule_id=rule_id,
        )

    if annotation_class is AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION:
        # Reachable only when the caller did not go through the six-check verdict; refuse
        # rather than default to eligible.
        return LabelEligibility(
            eligible=False,
            exclusion_reason="single_concentration_requires_its_own_six_checks",
            exclusion_reasons=("single_concentration_requires_its_own_six_checks",),
            task_scope=task_scope,
            checks=given_checks,
            check_notes={"basis": reason},
            rule_id=rule_id,
        )

    # Unknown or future class: refuse. Never fail open.
    return LabelEligibility(
        eligible=False,
        exclusion_reason="annotation_class_not_registered_for_eligibility",
        exclusion_reasons=("annotation_class_not_registered_for_eligibility",),
        task_scope=task_scope,
        checks=given_checks,
        check_notes={"basis": reason},
        rule_id=rule_id,
    )


def _verdict(
    annotation_class: AnnotationClass,
    *,
    task_scope: str,
    reason: str,
    basis: Basis | None = None,
    notes: Sequence[str] = (),
    checks: Mapping[str, bool] | None = None,
    source: "SourceFields | None" = None,
) -> "LabelEligibility":
    """Compatibility shim: routes every caller through the explicit registry."""
    from dataclasses import replace as _replace

    if source is None:
        # No source reached the caller, so no positive eligibility can be established. A
        # categorical class with no source cannot prove it has a numeric measurement.
        source = SourceFields()
    return _eligibility_for(
        annotation_class,
        task_scope=task_scope,
        source=source,
        reason=reason,
        basis=basis,
        notes=notes,
        checks=checks,
    )


def classify_annotation(
    record: Mapping[str, Any],
    *,
    task_scope: str = TASK_GENERIC_BINARY,
) -> AnnotationResult:
    """Classify one raw ChEMBL activity record's annotation.

    ``record`` is a payload dict as served by the ChEMBL API and cached under
    ``data/cache/chembl_activities/``. Nothing is written; the result carries a
    verbatim copy of every source field it consulted.

    ``task_scope`` selects which consumption the eligibility verdict describes.
    It defaults to ``"generic_binary"``, under which a single-concentration
    screen observation is never eligible.
    """
    source = SourceFields.from_record(record)
    comment = source.activity_comment
    lexeme, comment_basis = _match(comment)
    primary, primary_basis, primary_field = _primary_outcome(source)

    value = _num(source.standard_value)
    relation = source.standard_relation if source.standard_relation is not None else None
    pct_kind, pct_value, pct_text = _stated_percent(comment or "")
    threshold_pct = pct_value if pct_kind == "threshold" else None
    measured_pct = pct_value if pct_kind == "measured" else None
    concentrations = parse_concentrations(comment or "")

    notes: list[str] = []
    matched_text: str | None = None
    if comment is not None and value is None:
        notes.append("no standard_value: the record carries an annotation but no measurement")
    if source.standard_type and value is None:
        notes.append(
            f"standard_type={source.standard_type!r} with a null standard_value: the "
            "endpoint label names a potency measurement the payload does not contain"
        )

    # ---- low-inhibition / single-concentration family (rules A-D) ----------
    if lexeme is not None and lexeme.role is _Role.LOW_INHIBITION:
        concentration_label = (
            _format_concentration(concentrations[0][0], concentrations[0][1])
            if len(concentrations) == 1
            else None
        )
        threshold = threshold_pct
        subclass = _subclass_for(
            int(threshold) if threshold is not None and threshold.is_integer() else None,
            concentration_label,
        )

        has_primary = primary is not None
        # A threshold ("< 50%") is a criterion; a measured percentage ("10% block")
        # is an observation. Only the latter makes a numeric result available.
        has_numeric = value is not None or measured_pct is not None

        if has_primary and primary.role is _Role.ACTIVE:
            rule = Rule.D
            annotation_class = AnnotationClass.CONFLICTING_EVIDENCE
            notes.append(
                f"primary outcome {primary.text!r} in {primary_field} contradicts the "
                "sub-threshold statement in activity_comment; both preserved"
            )
        elif has_numeric and value is not None:
            # A real numeric measurement exists alongside the screen phrasing.
            rule = Rule.C
            annotation_class = AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
            notes.append(
                "numeric measurement preserved with its relation and units; it is a "
                "percentage-inhibition readout, not a binding affinity"
            )
            if has_primary:
                notes.append(
                    f"primary outcome {primary.text!r} preserved from {primary_field}"
                )
        elif has_numeric:
            # Only a comment-internal percentage: preserve it, infer nothing.
            rule = Rule.C
            annotation_class = AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
            notes.append(
                "the only numeric percentage lives in activity_comment; it is preserved "
                "verbatim and not promoted to standard_value"
            )
        elif has_primary and primary.role is _Role.INACTIVE:
            rule = Rule.A
            annotation_class = AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
            notes.append(
                f"source-declared screen-level outcome {primary.text!r} preserved from "
                f"{primary_field}; classified as a single-concentration observation, "
                "not as universal inactivity"
            )
        else:
            rule = Rule.B
            annotation_class = AnnotationClass.LOW_INHIBITION_SINGLE_CONCENTRATION
            notes.append(
                "phrase appears in activity_comment only; no categorical outcome is "
                "fabricated and no experimentally confirmed inactive label is assigned"
            )

        if annotation_class is AnnotationClass.CONFLICTING_EVIDENCE:
            eligibility = _verdict(
                annotation_class,
                task_scope=task_scope,
                reason=(
                    "the source's categorical outcome and its sub-threshold comment "
                    "disagree; neither reading is preferred"
                ),
            )
        else:
            eligibility = _low_inhibition_eligibility(
                source=source,
                primary=primary,
                concentrations=concentrations,
                task_scope=task_scope,
            )
        requires_review = rule in (Rule.B, Rule.C, Rule.D)

        return AnnotationResult(
            activity_comment_raw=comment,
            annotation_normalized=_text(comment).strip().casefold() or None,
            annotation_class=annotation_class,
            classification_basis=comment_basis,
            rule=rule,
            label_eligibility=eligibility,
            exclusion_reason=eligibility.exclusion_reason,
            requires_review=requires_review,
            taxonomy_version=TAXONOMY_VERSION,
            annotation_subclass=subclass,
            matched_field="activity_comment",
            matched_lexeme=lexeme.text,
            matched_reason=lexeme.reason,
            source=source,
            notes=tuple(notes),
        )

    # ---- everything else ---------------------------------------------------
    if lexeme is not None:
        basis = comment_basis
        matched_field = "activity_comment"
        matched_text = comment
    elif primary is not None:
        lexeme, basis, matched_field = primary, primary_basis, primary_field
        matched_text = getattr(source, primary_field or "activity_comment")
    else:
        # No class-producing lexeme. The basis describes the comment as found, so
        # an unrecognised annotation is never reported as absent.
        basis = comment_basis
        matched_field = primary_field
        matched_text = comment if comment_basis is not Basis.ABSENT else None
        if basis is Basis.UNRECOGNISED:
            if _ACTIVITY_TOKEN.search(comment or ""):
                annotation_class = AnnotationClass.UNCLASSIFIED_REQUIRES_REVIEW
                reason = (
                    "annotation mentions activity but matches no documented exact value "
                    "or prefix; a human must decide"
                )
                requires_review = True
            else:
                annotation_class = AnnotationClass.CONTEXTUAL_COMMENT
                reason = (
                    "free-text annotation that asserts nothing about this record's outcome"
                )
                requires_review = False
        else:
            annotation_class = AnnotationClass.NO_DATA
            reason = "no activity_comment and no categorical text outcome in the record"
            requires_review = False
        eligibility = _verdict(
            annotation_class, task_scope=task_scope, reason=reason, basis=basis, source=source
        )
        return AnnotationResult(
            activity_comment_raw=comment,
            annotation_normalized=_text(matched_text).strip().casefold() or None,
            annotation_class=annotation_class,
            classification_basis=basis,
            rule=Rule.NONE,
            label_eligibility=eligibility,
            exclusion_reason=eligibility.exclusion_reason,
            requires_review=requires_review,
            taxonomy_version=TAXONOMY_VERSION,
            annotation_subclass=None,
            matched_field=matched_field,
            matched_lexeme=None,
            matched_reason=reason,
            source=source,
            notes=tuple(notes),
        )

    # A lexeme matched (from the comment, or from the primary text field).
    annotation_class = lexeme.annotation_class
    rule = Rule.NONE
    requires_review = False

    if lexeme.role is _Role.ACTIVE:
        if value is None:
            notes.append(
                "comment asserts activity without a numeric standard_value; the class "
                "records the source claim, not a measurement this module computed"
            )
    elif lexeme.role is _Role.INACTIVE:
        # Rule D: a finite, exactly-relationed value cannot coexist with an
        # inactivity claim. Both are preserved; neither is preferred.
        contradictory_relation = relation in _CONFLICTING_RELATIONS
        if value is not None and contradictory_relation:
            annotation_class = AnnotationClass.CONFLICTING_EVIDENCE
            rule = Rule.D
            requires_review = True
            notes.append(
                f"activity_comment states inactivity while standard_value={source.standard_value!r} "
                f"with standard_relation={relation!r}; relation is preserved verbatim and "
                "not rewritten"
            )
        elif value is not None:
            notes.append(
                f"inactivity claim with censoring relation {relation!r} and value "
                f"{source.standard_value!r}: a bound is a consistent way to report "
                "no activity up to that concentration"
            )
        if primary is not None and primary.role is _Role.ACTIVE:
            annotation_class = AnnotationClass.CONFLICTING_EVIDENCE
            rule = Rule.D
            requires_review = True
            notes.append(
                f"primary outcome {primary.text!r} in {primary_field} contradicts the "
                "inactivity comment; both preserved"
            )

    if annotation_class is AnnotationClass.CONFLICTING_EVIDENCE:
        reason = "source fields disagree about the outcome"
    else:
        reason = lexeme.reason

    eligibility = _verdict(
        annotation_class, task_scope=task_scope, reason=reason, basis=basis, source=source
    )

    return AnnotationResult(
        activity_comment_raw=comment,
        annotation_normalized=_text(matched_text).strip().casefold() or None,
        annotation_class=annotation_class,
        classification_basis=basis,
        rule=rule,
        label_eligibility=eligibility,
        exclusion_reason=eligibility.exclusion_reason,
        requires_review=requires_review,
        taxonomy_version=TAXONOMY_VERSION,
        annotation_subclass=None,
        matched_field=matched_field,
        matched_lexeme=lexeme.text,
        matched_reason=lexeme.reason,
        source=source,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------- #
# Inventory helpers (shared by the audit script and the tests)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class InventoryRow:
    """One line of the annotation inventory."""

    annotation: str | None
    annotation_class: str
    rule: str
    basis: str
    count: int
    eligible_generic: bool
    eligible_functional_screen: bool
    requires_review: bool
    exclusion_reason: str | None
    taxonomy_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotation": self.annotation,
            "annotation_class": self.annotation_class,
            "rule": self.rule,
            "basis": self.basis,
            "count": self.count,
            "eligible_generic_binary": self.eligible_generic,
            "eligible_functional_screen": self.eligible_functional_screen,
            "requires_review": self.requires_review,
            "exclusion_reason": self.exclusion_reason,
            "taxonomy_version": self.taxonomy_version,
        }


def build_inventory_from_results(
    pairs: Iterable[tuple[AnnotationResult, AnnotationResult]],
) -> list[InventoryRow]:
    """Group already-computed ``(generic, functional)`` result pairs into rows.

    Split out from :func:`build_inventory` so a caller that has already classified
    a large corpus does not pay for a second and third pass.
    """
    buckets: dict[tuple[str | None, str, str, str], dict[str, Any]] = {}
    for generic, functional in pairs:
        key = (
            generic.activity_comment_raw,
            generic.annotation_class.value,
            generic.rule.value,
            generic.classification_basis.value,
        )
        bucket = buckets.get(key)
        if bucket is None:
            bucket = {
                "count": 0,
                "eligible_generic": generic.label_eligibility.eligible,
                "eligible_functional": functional.label_eligibility.eligible,
                "requires_review": generic.requires_review,
                "exclusion_reason": generic.exclusion_reason,
            }
            buckets[key] = bucket
        bucket["count"] += 1
        bucket["requires_review"] = bucket["requires_review"] or generic.requires_review

    rows = [
        InventoryRow(
            annotation=annotation,
            annotation_class=cls,
            rule=rule,
            basis=basis,
            count=int(b["count"]),
            eligible_generic=bool(b["eligible_generic"]),
            eligible_functional_screen=bool(b["eligible_functional"]),
            requires_review=bool(b["requires_review"]),
            exclusion_reason=b["exclusion_reason"],
            taxonomy_version=TAXONOMY_VERSION,
        )
        for (annotation, cls, rule, basis), b in buckets.items()
    ]
    rows.sort(key=lambda r: (-r.count, (r.annotation or "").casefold()))
    return rows


def build_inventory(records: Iterable[Mapping[str, Any]]) -> list[InventoryRow]:
    """Group records by (annotation, class, rule, basis) and count them.

    Both task scopes are evaluated per record so the same table answers "may this
    enter generic binary training?" and "may this enter an assay-specific
    functional-screening benchmark?" without a second pass.
    """
    return build_inventory_from_results(
        (
            classify_annotation(record, task_scope=TASK_GENERIC_BINARY),
            classify_annotation(record, task_scope=TASK_SINGLE_CONC_FUNCTIONAL),
        )
        for record in records
    )


__all__ = [
    "AnnotationClass",
    "AnnotationResult",
    "Basis",
    "CHECK_ORDER",
    "EXACT_LEXEMES",
    "InventoryRow",
    "LabelEligibility",
    "Lexeme",
    "MOLAR_UNITS",
    "PREFIX_LEXEMES",
    "Rule",
    "SourceFields",
    "TAXONOMY_VERSION",
    "TASK_GENERIC_BINARY",
    "TASK_SINGLE_CONC_FUNCTIONAL",
    "U3_COMMENT",
    "build_inventory",
    "build_inventory_from_results",
    "classify_annotation",
    "parse_concentrations",
]

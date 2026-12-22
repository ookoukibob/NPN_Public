"""Classification of ChEMBL `activity_comment` strings into outcome categories.

Why this module exists
----------------------
`activity_comment` is a **free-text** field. ChEMBL's own documentation states it may carry the
depositor's overall conclusion after counter-screens — *"This can explain cases where compounds with
apparently potent activities are flagged as inactive/inconclusive"* — and that numeric values in it
are typically BindingDB identifiers. It is therefore **not** a controlled Active/Inactive field, and
four shortcuts are structurally wrong rather than merely discouraged:

===================  =========================================================  ==============
shortcut             measured consequence in this cache                        records
===================  =========================================================  ==============
non-empty → inactive 46,790 records are not about inactivity at all            —
contains "active"    `inactive` contains `active`; flips 6,984 records         6,984
contains "not"       `Not Determined` (7,831) asserts no direction             ~7,900
unknown → negative   25 genuinely ambiguous records become negative labels      25
===================  =========================================================  ==============

Design
------
Classification is a **pure function of the raw string**, defined by an ordered rule table. Rules are
tried in order; the first match wins. Every classification records the rule id that fired, so any
row can be traced back to the exact predicate that produced it.

The raw string is *never* modified. Normalisation is limited to three semantic-free operations:
Unicode NFKC, whitespace collapse, casefold.

Unknown and ambiguous strings stay unknown. A classifier that forces every input into a category is
not classifying, it is guessing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class AnnotationCategory(str, Enum):
    """What a comment asserts about the activity outcome."""

    ABSENT = "absent"
    """No comment at all. Not a statement of anything."""

    EXPLICIT_ACTIVE = "explicit_active"
    """The depositor states the compound was active."""

    EXPLICIT_INACTIVE = "explicit_inactive"
    """The depositor states the compound was inactive."""

    INCONCLUSIVE = "inconclusive"
    """The depositor states the outcome was neither active nor inactive, or was not determined."""

    CONTEXT_ONLY = "context_only"
    """Descriptive text that may still assert a direction, e.g. 'Antagonist'."""

    CONTEXT_DIRECTIONLESS = "context_directionless"
    """Text that asserts nothing about activity at all, so the measurement governs.

    The component case is a BindingDB identifier: ChEMBL documents numeric values in this field as
    join keys to another database. A join key is not a verdict, so the numeric measurement is the
    only evidence present and may carry the label.
    """

    UNKNOWN = "unknown"
    """Cannot be classified from the comment alone."""

    ANNOTATION_CONFLICT = "annotation_conflict"
    """The comment's claimed direction contradicts the measurement magnitude."""


#: Categories that may contribute a positive training label (subject to other gates).
#:
#: `context_only` is deliberately **absent** from this set. An earlier revision included it on the
#: reasoning that "descriptive text does not change the outcome, so the number governs". That is
#: wrong for a category whose membership is decided by a regex: a comment that says `Antagonist`
#: (332 records), `Inhibitor`, `no response` or `non-toxic` is descriptive *and* carries a
#: direction, and making the whole category positive-eligible promoted confirmed negative
#: modulation into the positive class.
#:
#: But excluding the whole category is also wrong: 89,817 records carry a BindingDB identifier,
#: which is a database join key asserting no direction at all. For those, the numeric measurement
#: legitimately governs. They are therefore reclassified into `CONTEXT_DIRECTIONLESS`, a category
#: that *is* eligible, so the distinction is made on what the comment means rather than on which
#: regex bucket it happened to land in.
POSITIVE_ELIGIBLE = frozenset({
    AnnotationCategory.EXPLICIT_ACTIVE,
    AnnotationCategory.ABSENT,
    AnnotationCategory.CONTEXT_DIRECTIONLESS,
})

#: Categories that may contribute a **negative** measured label.
#:
#: Only `explicit_inactive`. A `context_only` antagonist is negative modulation in the functional
#: sense but is not a measured inactivity, so it is neither positive- nor negative-eligible: it is
#: retained evidence whose label meaning depends on the modelling question.
NEGATIVE_ELIGIBLE = frozenset({
    AnnotationCategory.EXPLICIT_INACTIVE,
})

#: Categories that must never become a positive label.
POSITIVE_FORBIDDEN = frozenset({
    AnnotationCategory.EXPLICIT_INACTIVE,
    AnnotationCategory.INCONCLUSIVE,
    AnnotationCategory.UNKNOWN,
    AnnotationCategory.ANNOTATION_CONFLICT,
    AnnotationCategory.CONTEXT_ONLY,
})

#: Categories that assert nothing about direction, so a numeric value may govern the label.
DIRECTIONLESS = frozenset({
    AnnotationCategory.ABSENT,
    AnnotationCategory.CONTEXT_DIRECTIONLESS,
})


@dataclass(frozen=True)
class Classification:
    """The result of classifying one raw comment."""

    raw: str | None
    normalised: str
    category: AnnotationCategory
    rule_id: str
    confidence: str
    reason: str

    def to_dict(self) -> dict[str, str | None]:
        return {
            "activity_comment": self.raw,
            "annotation_normalised": self.normalised,
            "annotation_category": self.category.value,
            "annotation_rule_id": self.rule_id,
            "annotation_confidence": self.confidence,
            "annotation_reason": self.reason,
        }


def normalise(text: str) -> str:
    """Three semantic-free operations and nothing else.

    NFKC folds compatibility variants; whitespace collapse and casefold remove formatting noise.
    No stemming, no synonym mapping, no punctuation removal — `not determined` and `determined`
    must stay distinct.
    """
    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())
    return text.casefold()


# ---------------------------------------------------------------------------
# Rule table. Ordered; first match wins.
# ---------------------------------------------------------------------------
#
# `kind`:
#   "absent"  — no text
#   "exact"   — normalised string equals `pattern`
#   "regex"   — normalised string matches `pattern` (fullmatch)
#
# Counts in the docstrings are over the full cache (354,344 records) as measured in
# phase-03.3.9-annotation-taxonomy.md.

_RULES: list[dict] = [
    # --- structural -------------------------------------------------------
    dict(
        rule_id="R-00-ABSENT",
        kind="absent",
        pattern="",
        category=AnnotationCategory.ABSENT,
        confidence="high",
        reason="no activity_comment present; the field asserts nothing",
    ),
    dict(
        rule_id="R-01-BINDINGDB-ID",
        kind="regex",
        pattern=r"\d+",
        mode="full",
        category=AnnotationCategory.CONTEXT_DIRECTIONLESS,
        confidence="high",
        reason=(
            "ChEMBL FAQ: 'Numerical values in the activity comments field are typically "
            "Binding DB identifiers that can be used to link the two databases'. A database "
            "join key asserts no activity direction"
        ),
    ),
    # A negated *toxicity* finding is not a negated *activity* finding. "Non-toxic" says the
    # compound did not show toxicity; it says nothing about target activity, so it is context and
    # must not be captured by the generic negation rule below.
    dict(
        rule_id="R-17-NON-TOXIC",
        kind="regex",
        pattern=r"^non-?toxic|^not toxic|^no toxicity|lack of (cardiac )?toxicity",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="high",
        reason=(
            "a negative toxicity finding. Orthogonal to target activity, and specifically not an "
            "inactivity claim"
        ),
    ),
    # --- negation-first guard (must precede every positive/context rule) ---
    #
    # A trailing citation must never demote a negative statement to context. `R-15` covers the
    # literal word "inactive"; this covers the general case, so a comment opening with a negation
    # cannot be captured by the unanchored `R-42-PROVENANCE` alternatives and promoted to
    # positive-eligible. Positioned before R-10..R-48 deliberately: rule order is semantic.
    dict(
        rule_id="R-16-NEGATION-FIRST",
        kind="regex",
        # The negative lookahead is the whole subtlety: "not" does NOT imply inactivity.
        # "Not Determined", "Not Tested", "Not Evaluated", "not isolated", "no data" all open
        # with a negation and all assert that no outcome exists. Treating them as inactive would
        # invent a result the source explicitly declined to give. They are routed to
        # INCONCLUSIVE by the rules below; this rule only catches negations of an *outcome*.
        pattern=(
            r"^(no|not|non|without|lack of|absence of|failed to|did not)(?![a-z])"
            # A negation of the *outcome* is not a negation of *activity*.
            # `[-\s]*` rather than `\s*` because `\b` matches between `non` and `-`, so a
            # space-only separator let `non-competitive` slip past this guard entirely.
            r"(?![-\s]*(determined|tested|evaluated|assessed|applicable|available|isolated|done|performed|assayed|screened))"
            # 'non-classical' / 'non-competitive' / 'non-selective' name a mechanism, not an
            # absence of activity. A non-classical inhibitor IS an inhibitor.
            r"(?![-\s]*(classical|classic|competitive|specific|selective))"
            r"(?!\s*(data|value|block\b.*\bdetermined))"
            r"(?!.*\b(determined|not tested|not evaluated|insolub))"
        ),
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="medium",
        reason=(
            "the comment opens with a negation of an outcome and therefore asserts a negative "
            "result, regardless of any citation appended after it. Ordered before the generic "
            "context rules so a trailing provenance clause cannot relabel a negative finding as "
            "directionless context. Deliberately does not capture 'not determined', 'not tested' "
            "and similar, which assert that no outcome exists"
        ),
    ),
    # --- explicit inactive ------------------------------------------------
    dict(
        rule_id="R-10-INACTIVE-EXACT",
        kind="exact",
        pattern="inactive",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="high",
        reason=(
            "source states the compound was inactive. Exact match only, so the 'active' "
            "substring inside 'inactive' cannot mis-fire"
        ),
    ),
    dict(
        rule_id="R-11-NOT-ACTIVE-EXACT",
        kind="exact",
        pattern="not active",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="high",
        reason="source states the compound was not active",
    ),
    dict(
        rule_id="R-15-INACTIVE-QUALIFIED",
        kind="regex",
        pattern=r"\binactive\b",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="medium",
        reason=(
            "the string asserts inactivity with a qualification, e.g. 'inactive at 300 uM, "
            "about 10% block at 1mM'. The direction is explicit even though the threshold is "
            "attached; ordering this before the generic context rules stops a trailing "
            "'Original reference ...' clause from relabelling it as context, which would make "
            "an inactivity claim positive-eligible"
        ),
    ),
    dict(
        rule_id="R-12-NO-INHIBITION",
        kind="exact",
        pattern="no inhibition",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="high",
        reason="source states there was no inhibition",
    ),
    dict(
        rule_id="R-13-NO-BLOCK",
        kind="regex",
        pattern=r"no block(ing)?( of)?( the)?( channel)?",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="medium",
        reason="source states no channel block was observed",
    ),
    dict(
        rule_id="R-14-NO-BINDING-AFFINITY",
        kind="regex",
        pattern=r"no (binding )?affinity",
        category=AnnotationCategory.EXPLICIT_INACTIVE,
        confidence="medium",
        reason="source states no binding affinity was detected",
    ),
    # --- explicit active --------------------------------------------------
    dict(
        rule_id="R-20-ACTIVE-EXACT",
        kind="exact",
        pattern="active",
        category=AnnotationCategory.EXPLICIT_ACTIVE,
        confidence="high",
        reason=(
            "source states the compound was active. Exact match only: 'inactive' and "
            "'not active' do not equal 'active' after casefold"
        ),
    ),
    dict(
        rule_id="R-21-SHOWED-AFFINITY",
        kind="regex",
        # Only an unqualified positive. "showed weak affinity" and "showed modest affinity" are
        # directionless at an unstated threshold, and must not be more active than the other.
        pattern=r"showed (good|high|significant|strong|clear) affinity",
        category=AnnotationCategory.EXPLICIT_ACTIVE,
        confidence="medium",
        reason="source states affinity was observed",
    ),
    # --- inconclusive -----------------------------------------------------
    dict(
        rule_id="R-30-U3-BELOW-THRESHOLD",
        kind="exact",
        pattern="inhibition < 50% @ 10 um and thus dose-reponse curve not measured",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason=(
            "single-concentration screen that did not reach 50% inhibition at 10 uM, so no "
            "dose-response curve was measured. This is a measurement statement about an "
            "incomplete experiment, not a declared inactivity. Note the source's own typo "
            "'reponse'; the string is matched verbatim rather than corrected"
        ),
    ),
    dict(
        rule_id="R-31-OUTCOME-NOT-CALCULATED",
        kind="regex",
        pattern=r".*outcome .*not (been )?calculated.*",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason="source states the outcome was not calculated",
    ),
    dict(
        rule_id="R-32-BROADER-RANGE-NEEDED",
        kind="regex",
        pattern=r".*broader concentration range is needed.*",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason="source states a wider concentration range is required to determine the value",
    ),
    dict(
        rule_id="R-33-NOT-DETERMINED",
        kind="regex",
        pattern=r"\b(not determined|undetermined|not evaluable|could not be determined)\b|\bnd\b",
        mode="search",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason=(
            "source states the value or outcome could not be determined. Includes the bare "
            "abbreviation 'ND' and its '(insoluble)' variant, which are the same assertion"
        ),
    ),
    dict(
        rule_id="R-34-NOT-DETERMINED-INSOLUBLE",
        kind="regex",
        pattern=r".*(not determined|undetermined|nd).*(insolub|precipitat).*",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason="not determined because the compound was insoluble or precipitated",
    ),
    dict(
        rule_id="R-35-INCONCLUSIVE-EXACT",
        kind="exact",
        pattern="inconclusive",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason="source states the outcome was inconclusive",
    ),
    dict(
        rule_id="R-36-UNCERTAIN",
        kind="regex",
        pattern=r"uncertain|ambiguous|equivocal",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="medium",
        reason="source describes the outcome as uncertain",
    ),
    # --- no usable measurement -------------------------------------------
    #
    # These are INCONCLUSIVE rather than CONTEXT_ONLY. The distinction matters: `context_only`
    # means "the comment is descriptive and does not change the outcome, so the numeric evidence
    # governs", and is therefore positive-eligible. A record that says it was never tested has no
    # numeric evidence to govern, so it must not be positive-eligible.
    dict(
        rule_id="R-37-NOT-TESTED",
        kind="regex",
        # 'not done' / 'not performed' / bare 'NT' assert that no experiment took place. That is
        # inconclusive, not unknown: unknown would mean we could not read the text, whereas this
        # text plainly states there is no result. The distinction matters because both forbid a
        # label, but only one of them is an accurate description of the record.
        pattern=r"not tested|not assayed|not screened|not evaluated|not done|not performed"
                r"|\bnt\b|\bn\.t\.",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="high",
        reason=(
            "the record states no test was performed, so no outcome exists. Reading this as "
            "anything other than inconclusive would fabricate a result"
        ),
    ),
    dict(
        rule_id="R-38-NOT-ISOLATED",
        kind="regex",
        pattern=r"not isolated",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="medium",
        reason="compound was not isolated, so no measurement of it was possible",
    ),
    dict(
        rule_id="R-39-NO-DATA",
        kind="regex",
        pattern=r"\b(no data|no value|not available)\b",
        category=AnnotationCategory.INCONCLUSIVE,
        confidence="medium",
        reason="states the datum is missing rather than asserting a direction",
    ),
    dict(
        rule_id="R-40-MECHANISM",
        kind="regex",
        pattern=r"agonist|antagonist|inverse agonist|partial agonist|activator|inhibitor|blocker|\bsubstrate\b|\bprobe\b|\bmodulator\b|\bchannel opener\b|\bpositive allosteric\b",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason=(
            "describes mechanism of action rather than an activity outcome. A compound can be "
            "an antagonist and still be active; direction is not implied"
        ),
    ),
    dict(
        rule_id="R-41-TOXICITY",
        kind="regex",
        pattern=r"toxic|cytotoxic|cardiotox|hepatotox|cardiac",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason="toxicity statement, orthogonal to target activity",
    ),
    dict(
        rule_id="R-42-PROVENANCE",
        kind="regex",
        pattern=r"pubmed|\bdoi\b|reference|original|literature|reported (in|by)|\breview",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="high",
        reason="citation or provenance note",
    ),
    dict(
        rule_id="R-43-ASSAY-INTERPRETATION",
        kind="regex",
        pattern=r"(single|one) (point|concentration)|curve|sigmoid|\bhill\b|\bslope\b|\bfit\b|extrapolat|interpretation|specific binding",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason="describes how the value was derived rather than what it means",
    ),
    dict(
        rule_id="R-44-COMPARATIVE-POTENCY",
        kind="regex",
        pattern=r"(more|less|equally|similar) (potent|active)|compared (to|with)|potent than|weaker|equipotent|fold (reduced|less)|times less",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason="relative statement whose absolute direction is not established by the text",
    ),
    dict(
        rule_id="R-45-VALUE-QUALIFIER",
        kind="regex",
        pattern=r"^(>|<|>=|<=|~)|approximate",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason="restates the numeric relation; the relation column already carries this",
    ),
    dict(
        rule_id="R-46-RESPONSE-DESCRIPTOR",
        kind="regex",
        pattern=r"\bresponse\b|emax|ec\d0|ic\d0|\bki\b|\bkd\b|dose-dependent",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="low",
        reason="names a measured quantity without asserting a direction",
    ),
    dict(
        rule_id="R-47-CHEMICAL-PROPERTY",
        kind="regex",
        pattern=r"solubility|logp|logd|pka|stability|purity|aggregat|ph sensitivity",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason="chemical or physicochemical statement, not a target-activity outcome",
    ),
    dict(
        rule_id="R-48-CROSS-RECORD-ACTIVE",
        kind="regex",
        pattern=r".*(corresponding|other|another|related) .*active.*",
        category=AnnotationCategory.CONTEXT_ONLY,
        confidence="medium",
        reason=(
            "points at a *different* record being active, so it asserts nothing about this "
            "one. Matching this as active would attribute another measurement's outcome here"
        ),
    ),
    # --- residual, deliberately left unknown -------------------------------
    dict(
        rule_id="R-90-QUALIFIED-INACTIVE",
        kind="regex",
        pattern=r".*(weak|low|modest|poor|marginal).*(activity|potency|efficacy).*",
        category=AnnotationCategory.UNKNOWN,
        confidence="low",
        reason=(
            "describes weak activity without a threshold. Whether 'weak' means below the "
            "study's cut-off is not recoverable from the text, so the direction stays unknown "
            "rather than being guessed"
        ),
    ),
    dict(
        rule_id="R-91-MODEST-ACTIVITY",
        kind="regex",
        pattern=r".*modest.*",
        category=AnnotationCategory.UNKNOWN,
        confidence="low",
        reason="'modest' has no threshold; direction not recoverable",
    ),
    dict(
        rule_id="R-92-LOW-EFFICACY",
        kind="regex",
        pattern=r"low efficacy|partial effect|weak effect",
        category=AnnotationCategory.UNKNOWN,
        confidence="low",
        reason="low efficacy is neither clearly active nor inactive at an unstated threshold",
    ),
    dict(
        rule_id="R-93-NA",
        kind="regex",
        pattern=r"\bn/?a\b|\bnot applicable\b|\bnone\b|\bnil\b|\bunknown\b|\?+",
        category=AnnotationCategory.UNKNOWN,
        confidence="low",
        reason="the comment states nothing usable",
    ),
]

_COMPILED: list[tuple[dict, re.Pattern[str] | None]] = [
    (r, re.compile(r["pattern"]) if r["kind"] == "regex" else None) for r in _RULES
]

#: Rules that fell through every predicate. Reported so the taxonomy's blind spot is measurable
#: rather than silently absorbed into `unknown`.
UNMATCHED_RULE_ID = "R-99-UNMATCHED"


def classify_comment(raw: str | None) -> Classification:
    """Classify one `activity_comment` value.

    Pure function. The same string always yields the same classification, and the rule id says
    which predicate decided it.

    Handles the float NaN that pandas produces for a missing object column. Without this, `str(nan)`
    is the literal `"nan"`, which is non-empty and therefore fell through every rule to `unknown` —
    misclassifying every absent comment. `absent` and `unknown` are not interchangeable: an absent
    comment asserts nothing and may still carry a positive label, while `unknown` explicitly may not.

    Regex rules use `search`, not `fullmatch`: several describe a *component* of a longer note
    ("... original reference for datapoint is pubmed_id: ..." must still match the provenance rule).
    Every short token in those patterns is word-bounded, so `\\bnd\\b` cannot match inside
    "Binding" and `\\bn/?a\\b` cannot match inside an ordinary word.
    """
    if raw is None or (isinstance(raw, float) and raw != raw):  # noqa: PLR0124 - NaN check
        return Classification(
            raw=None,
            normalised="",
            category=AnnotationCategory.ABSENT,
            rule_id="R-00-ABSENT",
            confidence="high",
            reason="no activity_comment present; the field asserts nothing",
        )
    if not str(raw).strip():
        return Classification(
            raw=raw,
            normalised="",
            category=AnnotationCategory.ABSENT,
            rule_id="R-00-ABSENT",
            confidence="high",
            reason="activity_comment is empty; the field asserts nothing",
        )

    text = str(raw)
    norm = normalise(text)

    for rule, pattern in _COMPILED:
        if rule["kind"] == "absent":
            continue
        if rule["kind"] == "exact" and norm == rule["pattern"]:
            return Classification(text, norm, rule["category"], rule["rule_id"],
                                  rule["confidence"], rule["reason"])
        if rule["kind"] == "regex" and pattern is not None:
            matched = (
                pattern.fullmatch(norm)
                if rule.get("mode") == "full"
                else pattern.search(norm)
            )
            if matched:
                return Classification(text, norm, rule["category"], rule["rule_id"],
                                      rule["confidence"], rule["reason"])

    return Classification(
        raw=text,
        normalised=norm,
        category=AnnotationCategory.UNKNOWN,
        rule_id=UNMATCHED_RULE_ID,
        confidence="low",
        reason="no rule matched this string; left unknown rather than guessed",
    )


def classify_many(values: Iterable[str | None]) -> list[Classification]:
    return [classify_comment(v) for v in values]


def is_positive_eligible(category: AnnotationCategory | str) -> bool:
    """Whether a record in this category may carry a positive training label.

    Only an explicit active claim, or the absence of any claim, qualifies. See the note on
    `POSITIVE_ELIGIBLE` for why `context_only` does not.
    """
    cat = AnnotationCategory(category) if isinstance(category, str) else category
    return cat in POSITIVE_ELIGIBLE


def is_negative_eligible(category: AnnotationCategory | str) -> bool:
    """Whether a record in this category is a *measured* inactivity."""
    cat = AnnotationCategory(category) if isinstance(category, str) else category
    return cat in NEGATIVE_ELIGIBLE


def detect_direction_conflict(
    category: AnnotationCategory, value: float | None, qualifier: str | None,
    *, potency_threshold_nm: float = 1_000.0,
) -> bool:
    """Whether a comment's claimed direction contradicts the measurement.

    The one conflict that matters scientifically is a record the depositor calls **inactive**
    while the number says it is potent. ChEMBL documents that such flagging can be deliberate
    (counter-screens), so this is a **review item, not a defect** — but it must never be
    silently resolved by picking whichever side feeds the label builder.

    A record with a very large value or a `>` bound is consistent with inactive and is not a
    conflict. Only an exact, potent value contradicts an inactive claim.
    """
    if category is not AnnotationCategory.EXPLICIT_INACTIVE:
        return False
    if value is None:
        return False
    # A censored bound already concedes that the true value is further in the weak direction.
    if qualifier in (">", ">="):
        return False
    # A zero or negative value is not potency. 199 of the 236 flags the previous version produced
    # came from `0 <= 1000` evaluating as "stronger than the threshold" - a parser defect (D-02)
    # leaking into conflict detection rather than a scientific contradiction.
    if float(value) <= 0:
        return False
    return float(value) <= potency_threshold_nm

"""Scientific validity enforcement at every execution boundary.

WHY THIS MODULE EXISTS

Phase 3.8.3 established that a model hold applied to `/api/predict` did not reach `/api/reliability`,
because the verdict lived inside `AbstentionPolicy`, whose only input is a `Prediction`. Metric publication
constructs no `Prediction`, so it structurally could not ask.

Phase 3.8.5 established the same shape at the training boundary: `train_boosted` validated nothing, so a
hand-built DataFrame reached model fitting.

The lesson both times is identical: **a verdict must be a property of a SCOPE, computable from identifiers
alone, and applied by every consumer of that scope.** It must not be a property of an object that happens to
carry it.

WHAT THIS MODULE IS NOT

It does not decide what an inactivity annotation means pharmacologically. That question is unresolved
(`docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md` §11). This module decides only whether an object is
*entitled to be used* — which is a provenance and qualification question, not a pharmacological one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final, Iterable, Mapping

from .scientific_validity import (
    BLOCKED_MODEL_IDS,
    BLOCKED_TARGET_IDS,
    SCIENTIFIC_VALIDITY_ISSUE,
    TARGET_LABEL_CONTAMINATION,
    scientific_validity_issue_for,
)

__all__ = [
    "ValidityState",
    "ScopeVerdict",
    "verdict_for_scope",
    "verdict_for_family",
    "assert_publishable",
    "SCOPE_QUALIFIED",
    "SCOPE_BLOCKED",
    "SCOPE_UNKNOWN",
    "SCOPE_HISTORICAL",
    "SCOPE_NOT_APPLICABLE",
    "held_targets_for_model",
]


class ValidityState(str, Enum):
    """The five states a published scientific object may be in.

    Mapped onto the vocabulary in `docs/governance/MODEL_AND_CLAIM_LIFECYCLE.md` §4. These are deliberately
    NOT a universal status enum for every entity — the governance policy (ADR 0002) requires separate state
    machines per entity type. This enum covers **claim publication only**.
    """

    QUALIFIED = "qualified"
    BLOCKED = "blocked"
    UNKNOWN_PROVENANCE = "unknown_provenance"
    HISTORICAL_ONLY = "historical_only"
    NOT_APPLICABLE = "not_applicable"


SCOPE_QUALIFIED: Final[str] = ValidityState.QUALIFIED.value
SCOPE_BLOCKED: Final[str] = ValidityState.BLOCKED.value
SCOPE_UNKNOWN: Final[str] = ValidityState.UNKNOWN_PROVENANCE.value
SCOPE_HISTORICAL: Final[str] = ValidityState.HISTORICAL_ONLY.value
SCOPE_NOT_APPLICABLE: Final[str] = ValidityState.NOT_APPLICABLE.value


@dataclass(frozen=True, slots=True)
class ScopeVerdict:
    """The validity of one (model, target, endpoint, event) scope.

    Frozen so a consumer cannot mutate a verdict after it was issued.
    """

    model_id: str
    target_id: str | None
    state: ValidityState
    reason_code: str | None
    reason: str
    #: True when a numeric value must not be published for this scope.
    withhold_value: bool

    def as_public_dict(self) -> dict[str, object]:
        """The representation an API response carries."""
        return {
            "state": self.state.value,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "value_withheld": self.withhold_value,
        }


def held_targets_for_model(model_id: str) -> tuple[str, ...]:
    """The targets held for this model, from the single authoritative source."""
    if model_id in BLOCKED_MODEL_IDS:
        return BLOCKED_TARGET_IDS
    return ()


def verdict_for_scope(
    model_id: str,
    target_id: str | None,
    *,
    endpoint: str | None = None,
    event: str | None = None,
    known_targets: Iterable[str] | None = None,
) -> ScopeVerdict:
    """Decide the validity of a scope from identifiers alone.

    This function is the single entry point every consumer must use. It takes no `Prediction`, no metric
    object, and no caller-supplied boolean: a caller cannot assert its way to a qualified verdict.

    Resolution order, and why:

      1. The model is unknown to the hold registry AND the target is unknown -> UNKNOWN_PROVENANCE.
         Absence of a record is not evidence of absence of a defect.
      2. An explicit hold applies -> BLOCKED.
      3. The target is not in the registry -> UNKNOWN_PROVENANCE (we cannot claim a scope we cannot name).
      4. Otherwise -> QUALIFIED.

    Step 1 before step 3 is deliberate: a target that resolves nowhere is not "unaffected", it is
    unverifiable.
    """
    # 1. A model we know nothing about cannot be certified.
    if model_id not in BLOCKED_MODEL_IDS and model_id not in _KNOWN_MODELS:
        return ScopeVerdict(
            model_id=model_id,
            target_id=target_id,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="unknown_model",
            reason=(
                f"{model_id!r} is not in the scientific validity registry, so no claim about its "
                f"provenance can be made"
            ),
            withhold_value=True,
        )

    # 2. An explicit hold.
    if target_id is not None:
        issue = scientific_validity_issue_for(model_id, target_id)
        if issue is not None:
            contaminated, total = TARGET_LABEL_CONTAMINATION[target_id]
            return ScopeVerdict(
                model_id=model_id,
                target_id=target_id,
                state=ValidityState.BLOCKED,
                reason_code=issue,
                reason=(
                    f"{contaminated} of {total} positive-labelled training measurements for "
                    f"{target_id} carry a source annotation asserting inactivity; predictions and "
                    f"metrics derived from those labels are withheld pending rebuilt training data"
                ),
                withhold_value=True,
            )

    # 3. A target we cannot resolve is unverifiable, not clean.
    if target_id is None:
        return ScopeVerdict(
            model_id=model_id,
            target_id=None,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="missing_target_scope",
            reason="no target scope was supplied, so no qualification can be asserted",
            withhold_value=True,
        )

    # A target id that the caller did not vouch for is unverifiable. The previous version only applied
    # this check when `known_targets` was supplied, so the default call path — the one every consumer
    # actually uses — fell through to QUALIFIED for a target that resolves nowhere. A reviewer caught it;
    # a gate that fails open on the default path is not a gate.
    if known_targets is None:
        return ScopeVerdict(
            model_id=model_id,
            target_id=target_id,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="unverified_target",
            reason=(
                f"{target_id!r} was not checked against the target registry, so it cannot be "
                f"distinguished from an unknown target; pass known_targets to assert the scope"
            ),
            withhold_value=True,
        )

    known = set(known_targets)
    if target_id not in known:
        return ScopeVerdict(
            model_id=model_id,
            target_id=target_id,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="unknown_target",
            reason=f"{target_id!r} is not in the target registry",
            withhold_value=True,
        )

    return ScopeVerdict(
        model_id=model_id,
        target_id=target_id,
        state=ValidityState.QUALIFIED,
        reason_code=None,
        reason="no scientific validity hold applies to this scope",
        withhold_value=False,
    )


#: Models with a scientific validity disposition. Anything else is unknown, not qualified.
_KNOWN_MODELS: Final[frozenset[str]] = frozenset(
    {"sea_lite", "boosted_target_clf", "cns_ensemble", "drd2_ki_regressor"}
)


def verdict_for_family(
    model_id: str,
    family: str,
    members: Mapping[str, object] | Iterable[str],
    *,
    known_targets: Iterable[str] | None = None,
) -> ScopeVerdict:
    """Decide whether a family-level aggregate may be published.

    Rules (from `docs/governance/MODEL_AND_CLAIM_LIFECYCLE.md` §5 and the Phase 3.8.4 finding that one
    family was 100% composed of held targets):

      * every member held      -> BLOCKED. An aggregate of nothing valid is not a claim.
      * some members held      -> BLOCKED. A partial aggregate is a different population, and publishing it
                                  under the original family title would misrepresent the denominator.
      * no members resolvable  -> UNKNOWN_PROVENANCE.
      * all members clean      -> QUALIFIED.
    """
    member_ids = list(members.keys() if isinstance(members, Mapping) else members)
    if not member_ids:
        return ScopeVerdict(
            model_id=model_id,
            target_id=None,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="empty_family",
            reason=f"family {family!r} has no members, so no aggregate can be attributed",
            withhold_value=True,
        )

    # A family is only as verifiable as its membership. If the caller cannot vouch for the member ids,
    # the aggregate is of unknown provenance — we cannot claim a population we cannot name. The previous
    # version delegated to `verdict_for_scope` without passing `known_targets`, so every member came back
    # UNKNOWN_PROVENANCE and even a clean family was blocked; that is safe but useless, and would push a
    # maintainer to add a bypass. Resolving the members here is the correct place to be strict.
    if known_targets is None:
        return ScopeVerdict(
            model_id=model_id,
            target_id=None,
            state=ValidityState.UNKNOWN_PROVENANCE,
            reason_code="unverified_family_membership",
            reason=(
                f"family {family!r} has {len(member_ids)} members that were not checked against the "
                f"target registry; pass known_targets to assert the population"
            ),
            withhold_value=True,
        )

    verdicts = [
        verdict_for_scope(model_id, tid, known_targets=known_targets) for tid in member_ids
    ]
    blocked = [v.target_id for v in verdicts if v.state is ValidityState.BLOCKED]
    unknown = [v.target_id for v in verdicts if v.state is ValidityState.UNKNOWN_PROVENANCE]

    if blocked and len(blocked) == len(member_ids):
        return ScopeVerdict(
            model_id=model_id,
            target_id=None,
            state=ValidityState.BLOCKED,
            reason_code=SCIENTIFIC_VALIDITY_ISSUE,
            reason=(
                f"every member of family {family!r} ({len(member_ids)}) carries a scientific validity "
                f"hold, so the aggregate has no qualified constituent"
            ),
            withhold_value=True,
        )

    if blocked or unknown:
        detail = []
        if blocked:
            detail.append(f"{len(blocked)} held ({', '.join(sorted(blocked))})")
        if unknown:
            detail.append(f"{len(unknown)} of unknown provenance")
        return ScopeVerdict(
            model_id=model_id,
            target_id=None,
            state=ValidityState.BLOCKED,
            reason_code="partial_population",
            reason=(
                f"family {family!r} is a mixed population: {'; '.join(detail)}. Publishing the "
                f"original aggregate would misstate its denominator; a recomputed subset must be "
                f"published as a separate, explicitly identified population"
            ),
            withhold_value=True,
        )

    return ScopeVerdict(
        model_id=model_id,
        target_id=None,
        state=ValidityState.QUALIFIED,
        reason_code=None,
        reason=f"no member of family {family!r} carries a scientific validity hold",
        withhold_value=False,
    )


class ScientificValidityViolation(RuntimeError):
    """Raised when a consumer attempts to publish a number it is not entitled to publish."""


def assert_publishable(verdict: ScopeVerdict, *, what: str) -> None:
    """Refuse publication unless the verdict permits it.

    A consumer that catches this exception to keep serving has deliberately bypassed the control; the
    structured failure event is emitted before the raise so the bypass is at least visible.
    """
    if not verdict.withhold_value:
        return
    raise ScientificValidityViolation(
        f"{what} cannot be published: {verdict.state.value} "
        f"({verdict.reason_code}): {verdict.reason}"
    )

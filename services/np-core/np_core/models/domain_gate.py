"""The domain gate — three facts that must never be collapsed into one.

Why this module exists
----------------------
`Prediction.in_domain` is a tri-state boolean that was being read as three different
questions at once:

1. **What did the domain observe?** — `in_domain` / `marginal` / `out_of_domain` / unknown.
2. **Were the thresholds behind that observation validated?** — a separate field on
   `DomainThresholds`, which the boolean silently discarded.
3. **May the ensemble therefore refuse to publish?** — a policy decision that depends on
   both facts above.

`EnsembleMetaModel.combine` used `context["applicability_in_domain"] is False` to answer
question 3, so `marginal` (which is `False`) triggered ensemble abstention even though
`AbstentionPolicy` defaults `abstain_on_marginal=False`, and an `unvalidated`
`out_of_domain` triggered it even though the single-model policy only warns there. The base
model presented a number and the ensemble refused to — one layer up, about the same molecule,
from the same evidence.

Phase 3.1 measured the obvious-looking "fix" (making `marginal` in-domain) and it loosened
the safety gate: published ensemble scores went from 1 to 6 of 120 pairs. So the collapse is
undone here in the opposite direction: a *narrower* predicate, not a permissive one.

The invariant
-------------
``domain_gate_eligible(tier, validation_status)`` is the **only** place that decides whether
the domain alone may withhold a number. Exactly one row of its table is `True`:
``out_of_domain`` observed against ``validated`` thresholds.

Everything else — `in_domain`, `marginal`, `unknown`, a missing tier, an unvalidated or
provisional or unknown status, an unrecognised string, a non-string value — is `False`.
There is no default that could be mistaken for validated, and no code path returns `True`
without an explicit ``"validated"`` token. **Never fail open.**

Aggregation
-----------
``aggregate_domain_gate`` combines per-model inputs, and the two axes aggregate in opposite
directions on purpose:

* **Eligibility is a disjunction.** Each model's thresholds are its own, measured on its own
  population. If any model reports `out_of_domain` against *validated* thresholds, that
  model's exclusion stands on its own; a second model's unvalidated thresholds do not
  weaken the first model's measurement, and the first model's validation does not transfer
  to the second.
* **Validation status is a minimum.** The aggregate reports the weakest status among the
  models that contributed a tier, because a caller reading one status for the ensemble must
  not be told "validated" when part of the verdict came from an unvalidated rule.
  Aggregation never upgrades.

The pair ``eligible=True, validation_status="unvalidated"`` is therefore **not a bug**: it
says "one model's validated exclusion is enough to withhold, and not every contributor was
validated". The `reason` field spells that out, and `contributing_models` keeps every
per-model triple so a reviewer can see which model drove the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

__all__ = [
    "DomainGateInput",
    "DomainGateVerdict",
    "domain_gate_eligible",
    "aggregate_domain_gate",
    "normalize_tier",
    "normalize_validation_status",
    "TIER_IN",
    "TIER_MARGINAL",
    "TIER_OUT",
    "TIER_UNKNOWN",
    "TIERS",
    "TIER_SEVERITY",
    "VALIDATION_VALIDATED",
    "VALIDATION_PROVISIONAL",
    "VALIDATION_UNVALIDATED",
    "VALIDATION_UNKNOWN",
    "VALIDATION_STATUSES",
    "VALIDATION_STRENGTH",
    "RULE_NO_INFORMATION",
    "RULE_NO_MODEL_REPORTED",
    "RULE_MIXED_TARGETS",
    "RULE_VALIDATED_EXCLUSION",
    "RULE_OUT_NOT_VALIDATED",
    "RULE_NO_EXCLUSION",
]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

#: The observation. Unchanged Phase 3.1 semantics — `marginal` is a distinct observation and
#: is NOT in-domain.
TIER_IN = "in_domain"
TIER_MARGINAL = "marginal"
TIER_OUT = "out_of_domain"
TIER_UNKNOWN = "unknown"

TIERS: tuple[str, ...] = (TIER_IN, TIER_MARGINAL, TIER_OUT, TIER_UNKNOWN)

#: Severity used to pick the worst observation. Higher is worse.
#:
#: `unknown` outranks `in_domain` because "we could not tell" is *not evidence of being
#: inside*; ranking it equal to `in_domain` would let a missing measurement be averaged into
#: an inside verdict. `out_of_domain` outranks `marginal` because an exclusion is the
#: stronger claim.
TIER_SEVERITY: dict[str, int] = {
    TIER_IN: 0,
    TIER_UNKNOWN: 1,
    TIER_MARGINAL: 2,
    TIER_OUT: 3,
}

#: Whether the thresholds behind a tier were validated.
VALIDATION_VALIDATED = "validated"
VALIDATION_PROVISIONAL = "provisional"
VALIDATION_UNVALIDATED = "unvalidated"
VALIDATION_UNKNOWN = "unknown"

VALIDATION_STATUSES: tuple[str, ...] = (
    VALIDATION_VALIDATED,
    VALIDATION_PROVISIONAL,
    VALIDATION_UNVALIDATED,
    VALIDATION_UNKNOWN,
)

#: Strength used to pick the weakest status. Higher is stronger; the aggregate is the minimum.
#:
#: `unknown` sits below `unvalidated` because an artifact that never recorded a status is not
#: even known to be a declared non-validation — it is simply missing.
VALIDATION_STRENGTH: dict[str, int] = {
    VALIDATION_UNKNOWN: 0,
    VALIDATION_UNVALIDATED: 1,
    VALIDATION_PROVISIONAL: 2,
    VALIDATION_VALIDATED: 3,
}

#: Which aggregation rule fired. The string is part of the audit surface: a caller that logs
#: `rule` can tell "no domain was reported" from "the domain was reported and refused".
RULE_NO_INFORMATION = "no_domain_information"
RULE_NO_MODEL_REPORTED = "no_model_reported_a_domain"
RULE_MIXED_TARGETS = "mixed_target_ids"
RULE_VALIDATED_EXCLUSION = "validated_out_of_domain_exclusion"
RULE_OUT_NOT_VALIDATED = "out_of_domain_not_validated"
RULE_NO_EXCLUSION = "no_exclusionary_tier"


# ---------------------------------------------------------------------------
# Normalisation — unrecognised input is *unknown*, never a pass
# ---------------------------------------------------------------------------


def normalize_tier(value: Any) -> str:
    """Map any stored tier to one of the four tiers callers may branch on.

    A missing value, a non-string (``True``, ``0``, a list) and any unrecognised string all
    become ``"unknown"``.

    Surrounding whitespace and case are folded, matching
    `domain_tiers.normalize_validation_status`, so the same claim spelled ``"Out_Of_Domain"``
    is not silently reclassified as *no observation*. Without the fold, a mis-cased token
    would read as ``unknown`` — which is not eligible — and that is the loosening direction
    for this gate, because a real exclusion would stop withholding. Folding can only make the
    gate stricter or equal: the eligibility predicate still demands the explicit
    ``validated`` token, and nothing becomes eligible that was not written as an exclusion.
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TIER_SEVERITY:
            return text
    return TIER_UNKNOWN


def normalize_validation_status(value: Any) -> str:
    """Map any stored validation status to one of the four values callers may branch on.

    ``None``, ``""``, a non-string and unrecognised strings become ``"unknown"``, which is
    never ``"validated"``. Whitespace and case are folded for the reason given in
    `normalize_tier`; in particular ``"Validated"`` is the same claim as ``"validated"``, and
    reading it as ``unknown`` would let a validated exclusion stop withholding.
    """
    if isinstance(value, str):
        text = value.strip().lower()
        if text in VALIDATION_STRENGTH:
            return text
    return VALIDATION_UNKNOWN


# ---------------------------------------------------------------------------
# The predicate
# ---------------------------------------------------------------------------


def domain_gate_eligible(tier: str | None, validation_status: str | None) -> bool:
    """Whether the domain observation alone may justify withholding a score.

    THE single predicate. Callers must not re-derive this from a boolean:

    | tier           | validation_status        | eligible |
    | -------------- | ------------------------ | -------- |
    | `in_domain`    | any                      | False    |
    | `marginal`     | any (validated included) | False    |
    | `out_of_domain`| `validated`              | **True** |
    | `out_of_domain`| `provisional`            | False    |
    | `out_of_domain`| `unvalidated`            | False    |
    | `out_of_domain`| `unknown` / `None`       | False    |
    | `unknown`      | any                      | False    |
    | `None`         | any                      | False    |

    `marginal` is not eligible at the level of the domain but is separately configurable in
    `AbstentionPolicy(abstain_on_marginal=True)`; that is a policy choice made with the tier
    in hand, not a fact about the domain. Keeping it out of this predicate is what stops the
    Phase 3.1 mistake (marginal → in-domain) from being reintroduced as an "equivalence".
    """
    return (
        normalize_tier(tier) == TIER_OUT
        and normalize_validation_status(validation_status) == VALIDATION_VALIDATED
    )


# ---------------------------------------------------------------------------
# Inputs and verdicts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainGateInput:
    """One model's domain report for one target, in the three separated facts.

    ``tier=None`` means *this model reported no domain at all* — an uncovered target, an
    adapter written before tiers existed, or an artifact with no domain attached. That is
    distinct from ``tier="unknown"``, which means a domain was attached and it could not
    reach a conclusion. Neither is eligible; the difference is preserved because a reviewer
    needs to know which one happened.
    """

    target_id: str
    model_id: str
    tier: str | None
    validation_status: str | None
    #: Where the thresholds came from (``DomainThresholds.source``). Two models judging with
    #: different threshold sets is normal and is recorded rather than reconciled: the
    #: aggregate says which sets were in play instead of pretending they were one rule.
    thresholds_source: str | None = None


@dataclass(frozen=True)
class DomainGateVerdict:
    """The aggregated answer: may the domain withhold a number, and on whose authority."""

    #: May the domain observation alone justify withholding a score?
    eligible: bool
    #: Aggregated observation: the worst tier any model reported (``"unknown"`` if none did).
    tier: str
    #: Aggregated validation status: the weakest among models that contributed a tier.
    validation_status: str
    #: Human-readable account of the verdict, including why an eligible verdict is eligible
    #: when the aggregate status is not `validated`.
    reason: str | None
    #: Per-model ``{tier, validation_status, eligible, ...}``. Never merged away: this is how
    #: a caller sees which model drove the verdict.
    contributing_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Which aggregation rule fired (one of the ``RULE_*`` constants).
    rule: str = RULE_NO_INFORMATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "tier": self.tier,
            "validation_status": self.validation_status,
            "reason": self.reason,
            "rule": self.rule,
            "contributing_models": {
                k: dict(v) for k, v in self.contributing_models.items()
            },
        }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _per_model_record(entry: DomainGateInput) -> dict[str, Any]:
    tier = normalize_tier(entry.tier)
    status = normalize_validation_status(entry.validation_status)
    return {
        # The normalised values a caller branches on:
        "tier": tier,
        "validation_status": status,
        "eligible": domain_gate_eligible(entry.tier, entry.validation_status),
        # The values as reported, so a normalisation that discarded something is visible:
        "reported_tier": entry.tier,
        "reported_validation_status": entry.validation_status,
        "reported": entry.tier is not None,
        "thresholds_source": entry.thresholds_source,
    }


def _merge_duplicate(previous: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Resolve two inputs for the same model id without ever loosening the verdict.

    Two reports for one model is a caller defect. The merge takes the worse observation, the
    weaker status, and the disjunction of eligibility — i.e. it refuses if either report
    refused. Silently keeping the last one would make the verdict depend on input order.
    """
    worse_tier = (
        previous["tier"]
        if TIER_SEVERITY[previous["tier"]] >= TIER_SEVERITY[new["tier"]]
        else new["tier"]
    )
    weaker = (
        previous["validation_status"]
        if VALIDATION_STRENGTH[previous["validation_status"]]
        <= VALIDATION_STRENGTH[new["validation_status"]]
        else new["validation_status"]
    )
    merged = dict(previous)
    merged.update(
        {
            "tier": worse_tier,
            "validation_status": weaker,
            "eligible": previous["eligible"] or new["eligible"],
            "reported": previous["reported"] or new["reported"],
            "thresholds_source": previous["thresholds_source"] or new["thresholds_source"],
            "duplicate_reports": int(previous.get("duplicate_reports", 1)) + 1,
        }
    )
    if new["reported_tier"] is not None:
        merged["reported_tier"] = new["reported_tier"]
        merged["reported_validation_status"] = new["reported_validation_status"]
    return merged


def _describe_sources(sources: list[str]) -> str:
    joined = ", ".join(repr(s) for s in sources)
    return f"the models judged with different threshold sets ({joined})"


def aggregate_domain_gate(inputs: Sequence[DomainGateInput]) -> DomainGateVerdict:
    """Combine per-model inputs into one verdict, conservatively and deterministically.

    Deterministic: the verdict does not depend on input order — eligibility is a disjunction,
    the tier a maximum of a total order, the status a minimum of a total order.

    Conservative in both directions that matter:

    * an eligible verdict needs one model's explicit validated exclusion, never a majority;
    * a `validation_status` of ``"validated"`` needs *every* contributing model to be
      validated, never one of them.
    """
    entries = list(inputs)

    # 1. Absence is not evidence.
    if not entries:
        return DomainGateVerdict(
            eligible=False,
            tier=TIER_UNKNOWN,
            validation_status=VALIDATION_UNKNOWN,
            reason=(
                "no model supplied domain information, so nothing about the domain can "
                "justify withholding a score; absence of an observation is not an "
                "observation of being inside the domain"
            ),
            contributing_models={},
            rule=RULE_NO_INFORMATION,
        )

    # 2. A verdict aggregated across targets describes no target.
    targets = {str(e.target_id) for e in entries}
    if len(targets) > 1:
        listing = ", ".join(sorted(targets))
        return DomainGateVerdict(
            eligible=False,
            tier=TIER_UNKNOWN,
            validation_status=VALIDATION_UNKNOWN,
            reason=(
                f"inputs for {len(targets)} different targets ({listing}) were aggregated "
                "together; a domain verdict is per-target and a cross-target aggregate would "
                "mix observations about different molecules"
            ),
            # Keyed by target and model: the same model appears once per target, and
            # collapsing those rows would hide the mixing that caused this refusal.
            contributing_models={
                f"{e.target_id}::{e.model_id}": _per_model_record(e) for e in entries
            },
            rule=RULE_MIXED_TARGETS,
        )

    # 3. Per-model records, never merged away.
    contributing: dict[str, dict[str, Any]] = {}
    for entry in entries:
        record = _per_model_record(entry)
        model_id = str(entry.model_id)
        if model_id in contributing:
            contributing[model_id] = _merge_duplicate(contributing[model_id], record)
        else:
            contributing[model_id] = record

    reported = {mid: r for mid, r in contributing.items() if r["reported"]}

    # 4. Models that reported nothing contribute nothing.
    if not reported:
        return DomainGateVerdict(
            eligible=False,
            tier=TIER_UNKNOWN,
            validation_status=VALIDATION_UNKNOWN,
            reason=(
                f"none of the {len(contributing)} model(s) reported a domain tier for this "
                "target, so there is no domain observation to act on; a model with no domain "
                "is not a model that found the molecule inside it"
            ),
            contributing_models=contributing,
            rule=RULE_NO_MODEL_REPORTED,
        )

    # 5. Eligibility: disjunction over models. Each model's thresholds are its own.
    eligible_models = sorted(mid for mid, r in contributing.items() if r["eligible"])

    # 6. Tier: worst observation among models that reported one.
    worst_tier = max(
        (r["tier"] for r in reported.values()), key=lambda t: TIER_SEVERITY[t]
    )
    tier_drivers = sorted(mid for mid, r in reported.items() if r["tier"] == worst_tier)

    # 7. Status: weakest among models that contributed a tier. Never upgrades.
    weakest_status = min(
        (r["validation_status"] for r in reported.values()),
        key=lambda s: VALIDATION_STRENGTH[s],
    )
    weakest_drivers = sorted(
        mid for mid, r in reported.items() if r["validation_status"] == weakest_status
    )

    sources = sorted(
        {r["thresholds_source"] for r in reported.values() if r["thresholds_source"]}
    )
    source_note = (
        "; " + _describe_sources(sources) + " — each verdict keeps its own provenance"
        if len(sources) > 1
        else ""
    )

    non_eligible_reported = sorted(
        mid for mid, r in reported.items() if not r["eligible"]
    )

    # 8. The reason is the audit trail. It must explain an eligible verdict whose aggregate
    #    status is not `validated`, because that pair is intentional, not a contradiction.
    if eligible_models:
        names = ", ".join(eligible_models)
        reason = (
            f"{names} reported out_of_domain against thresholds whose validation_status is "
            f"'validated'; that model's exclusion alone justifies withholding the score "
            f"(aggregated tier {worst_tier!r}, rule {RULE_VALIDATED_EXCLUSION!r})"
        )
        if weakest_status != VALIDATION_VALIDATED:
            others = ", ".join(
                mid
                for mid in non_eligible_reported
                if contributing[mid]["validation_status"] != VALIDATION_VALIDATED
            )
            reason += (
                f"; the aggregated validation_status is {weakest_status!r} because "
                f"{others or 'other models'} contributed a tier from thresholds that are "
                f"{weakest_status!r} — that status does not transfer to {names}, and "
                f"{names}'s validated status does not transfer to them. Eligibility is a "
                "disjunction, validation is a minimum"
            )
        reason += source_note
        rule = RULE_VALIDATED_EXCLUSION
        eligible = True
    elif worst_tier == TIER_OUT:
        drivers = ", ".join(tier_drivers)
        reason = (
            f"{drivers} reported out_of_domain, but the aggregated validation_status is "
            f"{weakest_status!r} (weakest among "
            f"{', '.join(weakest_drivers)}), not 'validated'. An exclusion from thresholds "
            "with no measured error rate is a warning, not grounds to withhold the number "
            "— the same rule the single-model policy applies"
        )
        reason += source_note
        rule = RULE_OUT_NOT_VALIDATED
        eligible = False
    elif worst_tier == TIER_MARGINAL:
        reason = (
            f"the worst reported tier is marginal (from {', '.join(tier_drivers)}); marginal "
            "is a warning, not an exclusion, and AbstentionPolicy.abstain_on_marginal "
            "defaults to False. Withholding here would refuse a score the single-model "
            "policy presents"
        )
        reason += source_note
        rule = RULE_NO_EXCLUSION
        eligible = False
    else:
        reason = (
            f"the worst reported tier is {worst_tier!r} (from {', '.join(tier_drivers)}); no "
            "model excluded the molecule from a validated domain"
        )
        reason += source_note
        rule = RULE_NO_EXCLUSION
        eligible = False

    duplicates = sorted(mid for mid, r in contributing.items() if r.get("duplicate_reports"))
    if duplicates:
        reason += (
            f"; duplicate reports for {', '.join(duplicates)} were merged conservatively "
            "(worse tier, weaker status, eligibility by disjunction)"
        )

    return DomainGateVerdict(
        eligible=eligible,
        tier=worst_tier,
        validation_status=weakest_status,
        reason=reason,
        contributing_models=contributing,
        rule=rule,
    )

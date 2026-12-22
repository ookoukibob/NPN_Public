"""Structured abstention: the request path decides whether to answer, and says why not.

The problem this solves
----------------------
A model that returns a number for everything is not more useful than one that declines — it is
less useful, because the caller cannot tell a considered prediction from an extrapolation. But
"abstention" is only meaningful if it is **structured**: a caller needs to distinguish

* "this target is not in my training scope" (buy more data, or use another model)
* "this compound is outside my chemical domain" (the prediction would be an extrapolation)
* "I have a score but it is not calibrated for the question you are asking"
* "the computation failed" (a defect, retry or report)

and act differently on each. A bare `None` collapses all four.

Enforcement
-----------
`AbstentionPolicy.evaluate` is called by the API route before a prediction is returned, and
`Prediction.abstained` is set from it. A prediction that abstains has `score=None` in the
response even when the model produced a number internally — the number is retained in
`diagnostics` so it can be inspected, but it is not presented as a prediction.

That asymmetry matters: dropping the score entirely loses information, and keeping it visible
as a "prediction" defeats the abstention. Keeping it in diagnostics does neither.

What abstention is *not* allowed to be
-------------------------------------
Abstention is a claim that the platform knows the number would mislead. That claim needs the
same evidence as any other. The domain thresholds shipped with this project are marked
provisional, and the validation set behind them is confounded
(`docs/validation/model-reliability-and-applicability.md` §2.3): out-of-domain AUC came out
*higher* than in-domain AUC because the negative scheme places inactives far from ligands by
construction, so the tier stratifies by class rather than by reliability. Withholding a score
on a rule with no measured error rate replaces a number the caller could weigh with a silence
they cannot. So the domain rule withholds only when its own `validation_status` is
``"validated"``; otherwise the tier is presented as `detail["domain_warning"]` alongside the
score. Every other reason — unsupported target, too few positives, uncalibrated output,
endpoint, incompatibility, execution failure, invalid input — is unconditional, because those
are facts about the request, not judgements from an unvalidated threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = [
    "AbstentionReason",
    "Abstention",
    "AbstentionPolicy",
    "POLICY_VERSION",
]

POLICY_VERSION = "abstain-v1"


class AbstentionReason(str, Enum):
    """Why a prediction was withheld. Each maps to a different remedy."""

    #: The model has no fitted model for this target.
    UNSUPPORTED_TARGET = "unsupported_target"
    #: The target has a model but too few positives for the estimate to be stable.
    INSUFFICIENT_TRAINING_DATA = "insufficient_training_data"
    #: The compound is outside the applicability domain.
    OUT_OF_DOMAIN = "out_of_domain"
    #: The output exists but its probability semantics do not match the requested question.
    UNCALIBRATED_OUTPUT = "uncalibrated_output"
    #: The requested endpoint is not what this model estimates.
    UNSUPPORTED_ENDPOINT = "unsupported_endpoint"
    #: The model artifact is missing, incompatible, or its feature width disagrees.
    MODEL_INCOMPATIBLE = "model_incompatible"
    SCIENTIFIC_VALIDITY_BLOCKED = "scientific_validity_blocked"
    #: The computation raised. A defect, not a limitation.
    EXECUTION_FAILURE = "execution_failure"
    #: The structure could not be parsed or standardised.
    INVALID_INPUT = "invalid_input"


@dataclass
class Abstention:
    """One decision, with the evidence behind it."""

    abstained: bool
    reason: AbstentionReason | None
    message: str
    #: Which rule fired, so the policy is auditable rather than opaque.
    rule: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "abstained": self.abstained,
            "reason": self.reason.value if self.reason else None,
            "message": self.message,
            "rule": self.rule,
            "detail": dict(self.detail),
            "policy_version": POLICY_VERSION,
        }


@dataclass(frozen=True)
class AbstentionPolicy:
    """The thresholds at which the platform declines to present a number.

    Defaults are deliberately conservative and stated: a target with fewer than
    ``min_positives`` training positives gets a score only if the caller asks for one
    explicitly.

    ``abstain_on_out_of_domain`` is a *permission*, not a rule that fires on its own: an
    out-of-domain compound's score is withheld only when the domain thresholds carrying that
    verdict are themselves ``validation_status="validated"``. Until then the verdict travels
    with the prediction as ``detail["domain_warning"]`` and the score is presented, because
    withholding on an unvalidated rule reports a limitation the project has not measured.
    """

    #: Below this many training positives the probability estimate is unstable.
    min_positives: int = 50
    #: Whether an out-of-domain compound's score may be withheld — conditional on the domain
    #: thresholds being validated. Unvalidated thresholds warn instead.
    abstain_on_out_of_domain: bool = True
    #: Whether a marginal-domain compound's score is withheld. Default False: marginal is a
    #: warning, not a refusal, and the tier travels with the prediction either way.
    abstain_on_marginal: bool = False
    #: Whether an uncalibrated probability is withheld.
    abstain_on_uncalibrated: bool = True
    #: Whether a target without a fitted model is reported as abstention (always) — this
    #: exists so the behaviour is testable rather than implicit.
    abstain_on_unsupported_target: bool = True

    def evaluate(
        self,
        *,
        available: bool,
        score: float | None,
        in_domain: bool | None,
        domain_tier: str | None = None,
        domain_validation_status: str | None = None,
        n_positives: int | None = None,
        calibrated: bool | None = None,
        endpoint_ok: bool = True,
        model_compatible: bool = True,
        model_incompatibility: str | None = None,
        scientific_validity_issue: str | None = None,
        execution_error: str | None = None,
        invalid_input: str | None = None,
    ) -> Abstention:
        """Decide whether to present the score.

        Order matters: a failure is reported as a failure even if the target is also
        unsupported, because the caller needs to know something broke. Incompatibility comes
        next, because an artifact whose feature width disagrees with the server cannot be
        asked anything at all.

        Domain abstention is **conditional on the domain rule having been validated**. A
        threshold set that has not been validated against held-out data has no measured error
        rate to point at, so withholding a score on the strength of it substitutes an
        unexamined rule for a stated limitation. When the status is anything other than
        ``"validated"`` — including ``None``, which means unknown — the score is presented and
        ``detail["domain_warning"]`` says why the domain verdict should not be trusted.
        """
        domain_detail = {
            "domain_tier": domain_tier,
            "domain_validation_status": domain_validation_status,
            "domain_warning": None,
        }

        if invalid_input:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.INVALID_INPUT,
                message="the structure could not be parsed or standardised",
                rule="invalid_input",
                detail={"error": invalid_input, **domain_detail},
            )
        if execution_error:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.EXECUTION_FAILURE,
                message="the model raised while computing this prediction",
                rule="execution_failure",
                detail={"error": execution_error, **domain_detail},
            )
        if not model_compatible:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.MODEL_INCOMPATIBLE,
                message=(
                    "the model artifact is missing, or its feature definition disagrees with "
                    "the serving code, so no prediction from it can be trusted"
                ),
                rule="model_incompatible",
                detail={"detail": model_incompatibility, **domain_detail},
            )
        if scientific_validity_issue:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.SCIENTIFIC_VALIDITY_BLOCKED,
                message=(
                    "a documented target-specific label-integrity finding applies to this "
                    "model output; the score is withheld pending corrected evidence, rebuilt "
                    "training data, and independent validation"
                ),
                rule="scientific_validity_blocked",
                detail={"scientific_validity_issue": scientific_validity_issue, **domain_detail},
            )
        if not endpoint_ok:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.UNSUPPORTED_ENDPOINT,
                message=(
                    "the requested endpoint is not what this model estimates; a score from a "
                    "different endpoint is not an answer to this question"
                ),
                rule="unsupported_endpoint",
                detail=dict(domain_detail),
            )
        if not available or score is None:
            if self.abstain_on_unsupported_target:
                return Abstention(
                    abstained=True,
                    reason=AbstentionReason.UNSUPPORTED_TARGET,
                    message=(
                        "no model is fitted for this target. This is a coverage gap, not a "
                        "prediction of inactivity"
                    ),
                    rule="unsupported_target",
                    detail={"n_positives": n_positives, **domain_detail},
                )
        if (
            n_positives is not None
            and n_positives < self.min_positives
            and self.abstain_on_unsupported_target
        ):
            return Abstention(
                abstained=True,
                reason=AbstentionReason.INSUFFICIENT_TRAINING_DATA,
                message=(
                    f"only {n_positives} training positives; below the policy minimum of "
                    f"{self.min_positives}, the probability estimate is not stable enough to "
                    "present"
                ),
                rule="insufficient_training_data",
                detail={
                    "n_positives": n_positives,
                    "min_positives": self.min_positives,
                    **domain_detail,
                },
            )
        if self.abstain_on_uncalibrated and calibrated is False:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.UNCALIBRATED_OUTPUT,
                message=(
                    "the model produced a score but no calibration was fitted for this target, "
                    "so it is a raw model output rather than a probability"
                ),
                rule="uncalibrated_output",
                detail=dict(domain_detail),
            )

        warning = self._domain_verdict(
            domain_tier=domain_tier,
            domain_validation_status=domain_validation_status,
        )
        if warning is not None and warning["abstain"]:
            return Abstention(
                abstained=True,
                reason=AbstentionReason.OUT_OF_DOMAIN,
                message=warning["message"],
                rule=warning["rule"],
                detail={**domain_detail, **warning["detail"]},
            )

        return Abstention(
            abstained=False,
            reason=None,
            message="prediction presented",
            rule=None,
            detail={
                **domain_detail,
                "domain_warning": warning["message"] if warning is not None else None,
                **(warning["detail"] if warning is not None else {}),
                "domain_abstention_withheld": (
                    warning is not None and not warning["detail"]["domain_rule_validated"]
                ),
            },
        )

    def _domain_verdict(
        self, *, domain_tier: str | None, domain_validation_status: str | None
    ) -> dict[str, Any] | None:
        """Decide what the domain tier means for this request.

        Returns ``None`` when the tier carries no consequence at all, otherwise a dict with
        ``abstain`` (bool), ``rule``, ``message``, ``detail`` and the normalised ``status``.

        Only an explicit ``"validated"`` may withhold a score. ``"provisional"``,
        ``"unvalidated"``, ``None`` and any unrecognised value all warn and present.
        """
        from .domain_tiers import (
            TIER_IN,
            TIER_MARGINAL,
            TIER_OUT,
            TIER_UNKNOWN,
            VALIDATION_VALIDATED,
            normalize_validation_status,
        )

        if domain_tier is None:
            return None

        status = normalize_validation_status(domain_validation_status)
        validated = status == VALIDATION_VALIDATED

        if domain_tier == TIER_OUT:
            if not self.abstain_on_out_of_domain:
                return None
            if validated:
                return {
                    "abstain": True,
                    "rule": "out_of_domain",
                    "status": status,
                    "message": (
                        "the compound is outside the applicability domain: the model's output "
                        "here is an extrapolation and is not presented as a prediction"
                    ),
                    "detail": {"domain_rule_validated": True},
                }
            return {
                "abstain": False,
                "rule": None,
                "status": status,
                "message": (
                    "the compound is outside the applicability domain by a threshold set whose "
                    f"validation status is {status!r}, not 'validated'. The score is presented "
                    "with that caveat: the domain rule has no measured error rate behind it, so "
                    "it is not grounds for withholding the number"
                ),
                "detail": {"domain_rule_validated": False},
            }

        if domain_tier == TIER_MARGINAL:
            if self.abstain_on_marginal:
                return {
                    "abstain": True,
                    "rule": "marginal_domain",
                    "status": status,
                    "message": "the compound is at the edge of the applicability domain",
                    "detail": {"domain_rule_validated": validated},
                }
            return {
                "abstain": False,
                "rule": None,
                "status": status,
                "message": (
                    "the compound is at the edge of the applicability domain; the score is "
                    "presented as a warning rather than a refusal"
                ),
                "detail": {"domain_rule_validated": validated},
            }

        if domain_tier == TIER_UNKNOWN:
            # Unknown is never in-domain. It also is not out-of-domain: no signal could be
            # computed, so there is nothing to abstain on — but the caller must not read it
            # as a clean bill of health either.
            return {
                "abstain": False,
                "rule": None,
                "status": status,
                "message": (
                    "the applicability domain could not be determined (a required signal is "
                    "missing). This is not evidence that the compound is in domain"
                ),
                "detail": {"domain_rule_validated": validated, "domain_known": False},
            }

        if domain_tier == TIER_IN:
            return None

        # An unrecognised tier is a defect in the caller, not a clean result.
        return {
            "abstain": False,
            "rule": None,
            "status": status,
            "message": (
                f"unrecognised domain tier {domain_tier!r}; treated as undetermined, not as "
                "in-domain"
            ),
            "detail": {"domain_rule_validated": validated, "domain_known": False},
        }


DEFAULT_POLICY = AbstentionPolicy()

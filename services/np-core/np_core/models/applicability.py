"""Applicability domain — the question "should you trust this prediction at all?".

Three independent estimates, because they fail in different ways:

``similarity``
    Max Tanimoto to the model's training compounds. Simple, interpretable, and the
    one a chemist can check by eye. Blind to activity cliffs.

``descriptor``
    Mahalanobis-style distance in the standardized descriptor space using the
    training distribution's mean and covariance (ridge-regularised). Catches
    molecules that are chemically plain but physically implausible for the training
    set (e.g. a 900 Da, logP 9 compound for a CNS model).

``confidence``
    The model's own predictive uncertainty where available (ensemble spread,
    conformal width). High disagreement means "outside the region where this model
    has been validated", even when the molecule looks familiar.

The combined verdict is deliberately conservative: `in_domain` requires that no
check *fails*, and each check's raw value is always returned so a reviewer can
overrule a threshold they disagree with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass
class DomainCheck:
    name: str
    value: float | None
    threshold: float | None
    verdict: Literal["pass", "borderline", "fail", "unavailable"]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": None if self.value is None else round(float(self.value), 6),
            "threshold": self.threshold,
            "verdict": self.verdict,
            "rationale": self.rationale,
        }


#: The four states an applicability assessment can be in (R4, Phase 3.2.2).
#:
#: Before this existed, three genuinely different situations all surfaced as `None`, and a caller
#: could not tell them apart:
#:
#: ``not_computed``
#:     No domain subsystem was attached to any contributing model. Nobody asked the domain
#:     question. This is **not** a verdict and must never be read as "safe" or "unsafe".
#:
#: ``unavailable``
#:     A domain subsystem was attached, but the signals it needs were missing — an absent
#:     ligand reference, an unparseable structure, a descriptor failure. The question was asked
#:     and could not be answered.
#:
#: ``unknown``
#:     The domain ran and returned a tier it could not resolve. An observation exists; it simply
#:     does not place the compound.
#:
#: ``assessed``
#:     A tier was established. `worst_tier` carries it.
#:
#: ``unknown`` outranks `in_domain` in aggregation, so an unresolved model can never be absorbed
#: into a clean pass. `unavailable` and `not_computed` never gain a tier.
ASSESSMENT_NOT_COMPUTED = "not_computed"
ASSESSMENT_UNAVAILABLE = "unavailable"
ASSESSMENT_UNKNOWN = "unknown"
ASSESSMENT_ASSESSED = "assessed"
ASSESSMENT_STATUSES = (
    ASSESSMENT_NOT_COMPUTED,
    ASSESSMENT_UNAVAILABLE,
    ASSESSMENT_UNKNOWN,
    ASSESSMENT_ASSESSED,
)


@dataclass
class ApplicabilityAssessment:
    """The cross-model applicability verdict, plus the three facts it rests on.

    ``in_domain`` is retained and keeps its Phase 3.1 meaning, because profile summaries and
    the policy read it. It is **no longer consumed by the ensemble**: one boolean could not
    carry "what the domain observed", "whether that observation was validated" and "whether
    the ensemble may withhold", and the ensemble was reading `False` (which `marginal` also
    is) as grounds for abstention that `AbstentionPolicy` does not use.

    The structured fields below separate the three facts:

    ``worst_tier``
        The worst observation across models (``out_of_domain`` > ``marginal`` > ``unknown`` >
        ``in_domain``). ``None`` when no model reported a tier at all — which is different
        from ``"unknown"``, a domain that was attached and could not conclude.

    ``validation_status``
        The **weakest** status among the models that contributed a tier. Aggregation never
        upgrades: one validated model does not make the ensemble's thresholds validated.

    ``gate_eligible``
        From `domain_gate_eligible`: may the domain alone justify withholding? True only for
        a `validated` `out_of_domain` observation. This is what the ensemble reads.

    ``per_model``
        Every contributing model's ``(tier, validation_status, eligible)``. Kept because a
        caller must be able to see which model drove a verdict, and because merging them away
        is how one model's validated status ends up attributed to another.
    """

    checks: list[DomainCheck]
    in_domain: bool | None
    summary: str
    failed_checks: list[str] = field(default_factory=list)
    #: Worst observed tier across checks/models; `None` when nothing was observed.
    worst_tier: str | None = None
    #: Weakest validation status among contributing models; `None` when nothing contributed.
    validation_status: str | None = None
    #: Whether the domain observation alone may justify withholding a score.
    gate_eligible: bool = False
    #: Per-model `(tier, validation_status, eligible, …)`, never merged away.
    per_model: dict[str, dict] = field(default_factory=dict)
    #: Why this assessment exists at all — see `ASSESSMENT_STATUSES` (R4, Phase 3.2.2).
    assessment_status: str = "not_computed"
    #: Human-readable reason for `assessment_status`, when it is not `assessed`.
    status_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "in_domain": self.in_domain,
            "failed_checks": list(self.failed_checks),
            "summary": self.summary,
            "worst_tier": self.worst_tier,
            "validation_status": self.validation_status,
            "gate_eligible": self.gate_eligible,
            "per_model": {k: dict(v) for k, v in self.per_model.items()},
            # R4: the state this assessment is in, so a client can tell "no objection" from
            # "nobody asked" from "asked and failed". `in_domain is None` alone cannot.
            "assessment_status": self.assessment_status,
            "assessment_status_reason": self.status_reason,
        }


class SimilarityDomain:
    """Max Tanimoto to the training set."""

    def __init__(self, train_matrix: np.ndarray, *, pass_at: float = 0.45,
                 borderline_at: float = 0.30, label: str = "ecfp4"):
        self.matrix = train_matrix
        self.pass_at = pass_at
        self.borderline_at = borderline_at
        self.label = label

    def check(self, query: np.ndarray) -> DomainCheck:
        from ..chem.similarity import bulk_tanimoto

        sims = bulk_tanimoto(query, self.matrix)
        if sims.size == 0:
            return DomainCheck("similarity", None, self.pass_at, "unavailable",
                               "no training fingerprints available")
        max_sim = float(sims.max())
        if max_sim >= self.pass_at:
            verdict = "pass"
        elif max_sim >= self.borderline_at:
            verdict = "borderline"
        else:
            verdict = "fail"
        return DomainCheck(
            "similarity", max_sim, self.pass_at, verdict,
            f"max {self.label} Tanimoto to training compounds is {max_sim:.3f} "
            f"(pass ≥ {self.pass_at}, borderline ≥ {self.borderline_at})",
        )


class DescriptorDomain:
    """Mahalanobis-style distance in standardized descriptor space."""

    def __init__(self, train_descriptors: np.ndarray, *, pass_at: float = 6.0,
                 borderline_at: float = 4.0):
        self.mean = train_descriptors.mean(axis=0)
        std = train_descriptors.std(axis=0, ddof=1)
        self.std = np.where(std < 1e-9, 1.0, std)
        Z = (train_descriptors - self.mean) / self.std
        cov = np.cov(Z, rowvar=False)
        # Ridge regularisation: the descriptor set is collinear by construction
        # (mw and exact_mass are near-identical, for example).
        cov += np.eye(cov.shape[0]) * 1e-3
        self.inv_cov = np.linalg.pinv(cov)
        self.pass_at = pass_at
        self.borderline_at = borderline_at

    def check(self, descriptor_vector: np.ndarray) -> DomainCheck:
        z = (descriptor_vector - self.mean) / self.std
        d2 = float(z @ self.inv_cov @ z)
        d = float(np.sqrt(max(d2, 0.0)))
        if d <= self.borderline_at:
            verdict = "pass"
        elif d <= self.pass_at:
            verdict = "borderline"
        else:
            verdict = "fail"
        return DomainCheck(
            "descriptor_distance", d, self.pass_at, verdict,
            f"Mahalanobis distance {d:.2f} in standardized descriptor space "
            f"(pass ≤ {self.borderline_at}, borderline ≤ {self.pass_at}); "
            "collinearity is handled by ridge regularisation, so the absolute value "
            "is comparable only within this model",
        )


class EnsembleDisagreementDomain:
    """Cross-model spread — a model-independent signal of being off-map."""

    def __init__(self, *, pass_at: float = 0.15, borderline_at: float = 0.25):
        self.pass_at = pass_at
        self.borderline_at = borderline_at

    def check(self, scores: list[float]) -> DomainCheck:
        if len(scores) < 2:
            return DomainCheck("model_disagreement", None, self.pass_at, "unavailable",
                               "fewer than two models contributed a comparable score")
        spread = float(np.std(scores, ddof=1))
        if spread <= self.pass_at:
            verdict = "pass"
        elif spread <= self.borderline_at:
            verdict = "borderline"
        else:
            verdict = "fail"
        return DomainCheck(
            "model_disagreement", spread, self.pass_at, verdict,
            f"standard deviation of {len(scores)} model scores is {spread:.3f}; "
            "models that disagree this much have not been jointly validated on this region",
        )


def derive_applicability(predictions: Any) -> ApplicabilityAssessment | None:
    """Derive an applicability verdict from base models' own domain reports.

    **This is the single implementation.** It previously existed twice — once in
    `profile.builder` (returning `borderline` → in-domain) and once in `api.main`
    (returning `fail` → out-of-domain) — so one response could say "inside the
    applicability domain" and "outside the applicability domain of the base models" at
    the same time, about the same target. Two derivations of one fact is one too many.

    The verdict is conservative: **any** base model reporting out-of-domain means the
    combined estimate would rest partly on an extrapolation, so the domain is failed. The
    domain check's `value` is `None` when no distance was measured, because a fabricated
    number would be indistinguishable from a measurement.
    """
    from .domain_gate import TIER_UNKNOWN, aggregate_domain_gate  # local import avoids a cycle

    if isinstance(predictions, dict):
        items = [p for p in predictions.values() if p is not None]
    else:
        items = list(predictions)

    avail = [p for p in items if getattr(p, "available", True)]

    # **The gate is computed before the boolean filter, not after.**
    #
    # Phase 3.2's first integration returned `None` as soon as no prediction carried a non-null
    # `in_domain`, which meant a model that reported `tier="out_of_domain"` against validated
    # thresholds — but left the Phase 3.1 boolean `None`, as any adapter written before that
    # boolean existed would — never reached the gate at all. The ensemble then saw
    # `applicability_in_domain=None`, which is not `False`, and presented. An unknown domain
    # being treated as safe was the D1 finding this phase exists to close; filtering on the
    # boolean before asking the gate reopened it through the other door.
    #
    # The assessment may still be `None` when no model expressed an opinion in *any* channel.
    # The gate is returned regardless, so `_ensemble_for` always has a real verdict.
    reported = [p for p in avail if getattr(p, "in_domain", None) is not None]
    if not reported:
        gate = domain_gate_for(predictions)
        tier = getattr(gate, "tier", None)
        rule = getattr(gate, "rule", None)

        # R4 (Phase 3.2.2): distinguish "nobody asked" from "asked and could not answer".
        #
        # Before this, all three returned `None`, so a caller could not tell an unattached
        # domain from a failed one, and both read as "no objection". Two independent facts
        # decide which happened: whether any model attached a `domain_detail` at all, and
        # whether the aggregate actually had an input (its rule says so directly).
        any_detail = any(
            getattr(p, "domain_detail", None) is not None for p in avail
        )
        # Two rules mean "no usable tier": zero inputs, or inputs that reported no domain.
        no_input = rule in ("no_domain_information", "no_model_reported_a_domain")
        if no_input and not getattr(gate, "eligible", False):
            if not any_detail:
                # No model carries a domain at all. There is nothing to assess and inventing
                # a verdict here would be exactly the fabrication the phase forbids.
                return None
            # A domain was attached and produced nothing usable.
            return ApplicabilityAssessment(
                checks=[
                    DomainCheck(
                        "base_model_domain", None, None, "unavailable",
                        "a domain was attached but reported no tier; the assessment could not "
                        "be made",
                    )
                ],
                in_domain=None,
                summary="applicability could not be assessed: the attached domain reported no tier",
                assessment_status=ASSESSMENT_UNAVAILABLE,
                status_reason="domain attached, no tier reported",
            )

        is_unknown = tier == TIER_UNKNOWN and not no_input
        # A structured observation exists even though no boolean does: build an assessment from
        # the gate alone so the payload can state the tier and the eligibility.
        assessment = ApplicabilityAssessment(
            checks=[
                DomainCheck(
                    "base_model_domain",
                    None,
                    None,
                    (
                        "fail"
                        if getattr(gate, "eligible", False)
                        else ("unavailable" if is_unknown else "inconclusive")
                    ),
                    (
                        "domain verdict derived from the structured gate; no model supplied the "
                        "Phase 3.1 boolean, which is deprecated"
                    ),
                )
            ],
            in_domain=None if not getattr(gate, "eligible", False) else False,
            summary=(
                "the domain ran but could not place this molecule"
                if is_unknown
                else "domain verdict derived from the structured gate"
            ),
            assessment_status=(
                ASSESSMENT_UNKNOWN if is_unknown else ASSESSMENT_ASSESSED
            ),
            status_reason=(
                "the domain signals cannot establish a tier"
                if is_unknown
                else None
            ),
        )
        return attach_domain_gate(assessment, gate)

    out = [p for p in reported if p.in_domain is False]
    if len(out) == len(reported):
        check = DomainCheck(
            "base_model_domain", None, None, "fail",
            "every base model with coverage reported this molecule outside its "
            "applicability domain",
        )
    elif out:
        names = ", ".join(sorted({p.model_id for p in out}))
        check = DomainCheck(
            "base_model_domain", None, None, "fail",
            f"outside the applicability domain of {names}; a combined estimate would rest "
            "on an extrapolation",
        )
    else:
        check = DomainCheck(
            "base_model_domain", None, None, "pass",
            "every base model with coverage reported this molecule inside its "
            "applicability domain",
        )
    assessment = assess_applicability([check])
    return attach_domain_gate(assessment, aggregate_domain_gate(_domain_gate_inputs(avail)))


def _domain_gate_inputs(predictions: list[Any]) -> list[Any]:
    """Build one `DomainGateInput` per model, reading the three facts separately.

    The values come from where the adapters actually write them:

    * ``tier`` from ``prediction.domain_detail["tier"]`` (written by `DomainVerdict.to_dict()`);
    * ``validation_status`` from ``domain_detail["thresholds"]["validation_status"]``;
    * ``thresholds_source`` from ``domain_detail["thresholds"]["source"]``.

    A model that wrote no tier — an uncovered target, an adapter with no domain attached, an
    artifact from before tiers existed — contributes ``tier=None`` and is **still passed
    through**, so the verdict can distinguish "no model reported a domain" from "no models".
    Dropping it here would make those two states indistinguishable to the caller.

    ``prediction.in_domain`` is deliberately not consulted: a boolean cannot distinguish
    `marginal` from an unvalidated `out_of_domain`, so it cannot be used to reconstruct a
    tier. That collapse is what this phase removes.
    """
    from .domain_gate import DomainGateInput

    built: list[DomainGateInput] = []
    for p in predictions:
        detail = getattr(p, "domain_detail", None)
        if not isinstance(detail, dict):
            detail = {}
        thresholds = detail.get("thresholds")
        if not isinstance(thresholds, dict):
            thresholds = {}
        tier = detail.get("tier")
        status = thresholds.get("validation_status")
        if status is None:
            # Older payloads recorded the status beside the tier as well as inside
            # `thresholds`; these are the same field, so either location is the same fact.
            # A status present in neither stays absent — it is never backfilled.
            status = detail.get("validation_status")
        source = thresholds.get("source")
        built.append(
            DomainGateInput(
                target_id=str(getattr(p, "target_id", "") or ""),
                model_id=str(getattr(p, "model_id", "") or ""),
                # A non-string tier is *corrupt*, not absent. Coercing it to `None` says "this
                # model reported nothing", which contributes nothing to the aggregate — so a
                # corrupt artifact plus an in_domain neighbour aggregated to `in_domain`, the
                # exact positive claim the phase forbids. `normalize_tier` maps anything
                # unrecognised to `unknown`, which ranks above `in_domain`.
                tier=tier if tier is not None else None,
                validation_status=status if isinstance(status, str) else status,
                thresholds_source=source if isinstance(source, str) else None,
            )
        )
    return built


def domain_gate_for(predictions: Any) -> Any:
    """The ensemble-facing gate for a set of predictions, in one call.

    `api.main` needs the gate alongside the assessment, and it must be the *same* gate the
    assessment carries — two calls would be two chances to disagree about one molecule.
    """
    from .domain_gate import aggregate_domain_gate

    if isinstance(predictions, dict):
        items = [p for p in predictions.values() if p is not None]
    else:
        items = list(predictions)
    avail = [p for p in items if getattr(p, "available", True)]
    return aggregate_domain_gate(_domain_gate_inputs(avail))


def attach_domain_gate(
    assessment: ApplicabilityAssessment, gate: Any
) -> ApplicabilityAssessment:
    """Copy a `DomainGateVerdict` onto an assessment's three structured fields.

    Separate from `derive_applicability` because `assess_applicability` also builds
    assessments from caller-supplied `DomainCheck`s — a real Tanimoto or Mahalanobis
    measurement — with no per-model domain reports behind them. Those callers have a verdict
    but no gate inputs, and the honest gate there is `gate_eligible=False` with
    `worst_tier=None`: the checks failed, but no model reported a *validated* exclusion, and
    inventing one from a failed check is exactly the conflation this phase removes.
    """
    assessment.worst_tier = gate.tier if getattr(gate, "tier", None) is not None else None
    assessment.validation_status = getattr(gate, "validation_status", None)
    assessment.gate_eligible = bool(getattr(gate, "eligible", False))
    assessment.per_model = {
        str(k): dict(v) for k, v in (getattr(gate, "contributing_models", None) or {}).items()
    }
    return assessment


def assess_applicability(checks: list[DomainCheck]) -> ApplicabilityAssessment:
    """Combine checks conservatively: any failure means out-of-domain."""
    available = [c for c in checks if c.verdict != "unavailable"]
    failed = [c.name for c in available if c.verdict == "fail"]
    borderline = [c.name for c in available if c.verdict == "borderline"]
    if not available:
        return ApplicabilityAssessment(
            checks, None,
            "applicability could not be assessed: no check produced a value",
        )
    if failed:
        return ApplicabilityAssessment(
            checks, False,
            f"outside the applicability domain ({', '.join(failed)} failed); "
            "the prediction is an extrapolation and must be treated as such",
            failed,
            assessment_status=ASSESSMENT_ASSESSED,
        )
    if borderline:
        return ApplicabilityAssessment(
            checks, True,
            f"inside the applicability domain but borderline on {', '.join(borderline)}; "
            "treat the estimate as less reliable than a fully in-domain prediction",
            assessment_status=ASSESSMENT_ASSESSED,
        )
    if not checks:
        # No check was supplied. That is "not computed", not "inside the domain".
        return ApplicabilityAssessment(
            checks, None,
            "no applicability check was supplied, so nothing was assessed",
            assessment_status=ASSESSMENT_NOT_COMPUTED,
            status_reason="no checks",
        )
    return ApplicabilityAssessment(
        checks, True,
        "inside the applicability domain on all checks",
        assessment_status=ASSESSMENT_ASSESSED,
    )

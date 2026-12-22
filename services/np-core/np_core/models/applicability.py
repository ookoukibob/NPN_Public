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


@dataclass
class ApplicabilityAssessment:
    checks: list[DomainCheck]
    in_domain: bool | None
    summary: str
    failed_checks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "in_domain": self.in_domain,
            "failed_checks": list(self.failed_checks),
            "summary": self.summary,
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
    from .base import Prediction as _Prediction  # local import avoids a cycle

    if isinstance(predictions, dict):
        items = [p for p in predictions.values() if p is not None]
    else:
        items = list(predictions)

    avail = [p for p in items if getattr(p, "available", True)]
    reported = [p for p in avail if getattr(p, "in_domain", None) is not None]
    if not reported:
        return None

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
    return assess_applicability([check])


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
        )
    if borderline:
        return ApplicabilityAssessment(
            checks, True,
            f"inside the applicability domain but borderline on {', '.join(borderline)}; "
            "treat the estimate as less reliable than a fully in-domain prediction",
        )
    return ApplicabilityAssessment(checks, True, "inside the applicability domain on all checks")

"""Uncertainty estimation: several mechanisms, kept distinct, compared honestly.

Three different questions hide behind the word "uncertainty"
-------------------------------------------------------------
1. **Epistemic** — how much would the prediction move if the model were fitted differently?
   Estimated by disagreement across seeds or folds. It shrinks with more data, and it is the
   only one of the three that more training data actually fixes.
2. **Empirical prediction error** — how far has this kind of prediction historically sat from
   the truth? Estimated from residuals on held-out data. It does *not* shrink with more data
   once the model has converged.
3. **Applicability limitation** — is this compound inside the region where any of the above was
   measured at all? This is not a number; it is a domain question, and reporting it as a
   ±value is a category error.

A single "uncertainty" float conflates all three. This module keeps them separate and names
which mechanism produced each number, so a caller can tell whether the answer is "the model is
unsure" or "the model has never seen anything like this".

What is deliberately **not** implemented
----------------------------------------
* **No uncertainty for an unsupported target.** A model with no fitted model has no
  distribution to be uncertain about. Returning 1.0 or 0.0 would both be fabrications; the
  answer is `None` plus the abstention reason.
* **No ensemble spread from a single model.** Spread requires at least two members; with one
  the value is `None`, not 0.0. A zero would read as perfect agreement.
* **No composite of unrelated quantities.** `compare_uncertainty_methods` will not correlate
  a scalar aggregate against per-compound error, and nothing here adds an empirical residual
  spread to a sample-size heuristic. Two numbers that measure different things do not become
  one number by being combined.
* **No claim that a method predicts error unless it was measured.** Every method that cannot
  be evaluated is reported as `not_evaluable` with a reason code, never as a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

__all__ = [
    "UncertaintyKind",
    "UncertaintyEstimate",
    "seed_ensemble_spread",
    "bootstrap_prediction_spread",
    "conformal_interval",
    "similarity_uncertainty",
    "compare_uncertainty_methods",
]


class UncertaintyKind:
    """Named mechanisms. The name travels with the number."""

    SEED_ENSEMBLE = "seed_ensemble_sd"
    BOOTSTRAP = "bootstrap_sd"
    CONFORMAL = "conformal_width"
    CALIBRATION_RESIDUAL = "isotonic_residual_sd"
    LABEL_COUNT = "1/sqrt(n_positives)"
    SIMILARITY = "similarity_based"
    DISAGREEMENT = "cross_model_disagreement"


@dataclass
class UncertaintyEstimate:
    """One uncertainty number, with the mechanism that produced it and its meaning."""

    value: float | None
    kind: str
    epistemic: bool
    interpretation: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "kind": self.kind,
            "epistemic": self.epistemic,
            "interpretation": self.interpretation,
            "detail": dict(self.detail),
        }


def seed_ensemble_spread(
    predict_fn: Callable[[int], np.ndarray],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> UncertaintyEstimate:
    """Refit across seeds and measure the spread of the resulting predictions.

    This is the only mechanism here that estimates **epistemic** uncertainty directly: if the
    spread is large, the model's answer depends on which local optimum it found, and more data
    or a more stable fit would change it.
    """
    predictions = []
    for seed in seeds:
        try:
            predictions.append(np.asarray(predict_fn(seed), dtype=float))
        except Exception as exc:  # recorded, not swallowed
            return UncertaintyEstimate(
                value=None,
                kind=UncertaintyKind.SEED_ENSEMBLE,
                epistemic=True,
                interpretation="seed ensemble could not be fitted",
                detail={"error": f"{type(exc).__name__}: {exc}", "n_seeds_succeeded": len(predictions)},
            )
    if len(predictions) < 2:
        return UncertaintyEstimate(
            value=None,
            kind=UncertaintyKind.SEED_ENSEMBLE,
            epistemic=True,
            interpretation=(
                "fewer than two seeds produced a prediction; spread is undefined and must not "
                "be reported as 0.0, which would read as perfect agreement"
            ),
            detail={"n_seeds_succeeded": len(predictions)},
        )
    stack = np.vstack(predictions)
    return UncertaintyEstimate(
        value=float(np.mean(np.std(stack, axis=0, ddof=1))),
        kind=UncertaintyKind.SEED_ENSEMBLE,
        epistemic=True,
        interpretation=(
            "mean standard deviation of predictions across refits with different random seeds. "
            "Large means the answer depends on the fit, not on the data"
        ),
        detail={"n_seeds": len(predictions)},
    )


def bootstrap_prediction_spread(
    predict_fn: Callable[[np.random.Generator], np.ndarray],
    *,
    n_boot: int = 50,
    seed: int = 0,
) -> UncertaintyEstimate:
    """Spread of predictions across models fitted to bootstrap resamples of the training data."""
    rng = np.random.default_rng(seed)
    predictions = []
    for _ in range(n_boot):
        try:
            predictions.append(np.asarray(predict_fn(rng), dtype=float))
        except Exception:
            continue
    if len(predictions) < 10:
        return UncertaintyEstimate(
            value=None,
            kind=UncertaintyKind.BOOTSTRAP,
            epistemic=True,
            interpretation="too few successful bootstrap fits to estimate spread",
            detail={"n_succeeded": len(predictions)},
        )
    stack = np.vstack(predictions)
    return UncertaintyEstimate(
        value=float(np.mean(np.std(stack, axis=0, ddof=1))),
        kind=UncertaintyKind.BOOTSTRAP,
        epistemic=True,
        interpretation=(
            "spread across models fitted to bootstrap resamples; captures sensitivity to which "
            "training compounds were included"
        ),
        detail={"n_boot_succeeded": len(predictions)},
    )


def conformal_interval(
    y_calibration: np.ndarray,
    y_pred_calibration: np.ndarray,
    point_prediction: float,
    *,
    alpha: float = 0.1,
) -> UncertaintyEstimate:
    """Split-conformal interval half-width from calibration residuals.

    The interval is *promised* at ``1 - alpha`` and its empirical coverage is measured
    elsewhere; this function returns only the width. A width without a coverage check is a
    claim, not a guarantee.
    """
    residual = np.abs(np.asarray(y_calibration, float) - np.asarray(y_pred_calibration, float))
    if residual.size < 10:
        return UncertaintyEstimate(
            value=None,
            kind=UncertaintyKind.CONFORMAL,
            epistemic=False,
            interpretation="too few calibration residuals for a conformal quantile",
            detail={"n_calibration": int(residual.size)},
        )
    level = min(1.0, float(np.ceil((1 - alpha) * (residual.size + 1)) / residual.size))
    width = float(np.quantile(residual, level))
    return UncertaintyEstimate(
        value=width,
        kind=UncertaintyKind.CONFORMAL,
        epistemic=False,
        interpretation=(
            f"half-width of a {1 - alpha:.0%} split-conformal interval; it is a statement about "
            "the historical error distribution, not about this particular molecule"
        ),
        detail={
            "alpha": alpha,
            "n_calibration": int(residual.size),
            "interval": [point_prediction - width, point_prediction + width],
        },
    )


def similarity_uncertainty(
    max_similarity: float | None, *, reference_similarity: float | None = None
) -> UncertaintyEstimate:
    """A similarity-based proxy: far from training data means less trustworthy.

    Reported as a *limitation* signal, not as a confidence interval. It says "the model has
    not been validated here", which is a different claim from "the error is ±0.2".
    """
    if max_similarity is None:
        return UncertaintyEstimate(
            value=None,
            kind=UncertaintyKind.SIMILARITY,
            epistemic=False,
            interpretation="no similarity to training data could be computed",
        )
    gap = None
    if reference_similarity is not None:
        gap = float(max(reference_similarity - max_similarity, 0.0))
    return UncertaintyEstimate(
        value=gap,
        kind=UncertaintyKind.SIMILARITY,
        epistemic=False,
        interpretation=(
            "distance below the reference similarity where the model was validated. This is an "
            "applicability limitation, not a prediction interval: it does not say how wrong the "
            "number is, it says the number should not be relied on"
        ),
        detail={"max_similarity": max_similarity, "reference_similarity": reference_similarity},
    )


def compare_uncertainty_methods(
    estimates: dict[str, UncertaintyEstimate],
    *,
    observed_error: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarise several mechanisms side by side, and test which predicts error.

    A method is only useful if compounds it flags as uncertain actually have larger errors.
    When ``observed_error`` is supplied, the rank correlation between each method's value and
    the absolute error is computed — that is the property that matters, and it is measurable
    rather than assertable.

    What "per-compound" requires
    ----------------------------
    Correlating against error requires a value **per row of ``observed_error``**. A scalar —
    e.g. ``0.2545`` reported for every compound scored against a target — cannot be
    correlated with anything: it has no variance, so its rank correlation is undefined, and
    any summary that presented it as an error predictor would be presenting a target-level
    constant as a per-compound measurement.

    The previous version detected that case and wrote a ``reason`` string into the same
    ``error_correlation`` row that a successful method occupies, with ``spearman: None``. A
    caller doing ``corr[name]["spearman"]`` could not distinguish "measured, no relationship"
    from "never measured", and the row's mere presence read as evaluation. The refusal is now
    explicit and separately addressable:

    * ``evaluable`` — whether *anything* was measured at all;
    * ``evaluation_status`` — ``"measured"`` or an explicit ``"not_evaluable: ..."``;
    * ``not_evaluable`` — every refused method, with a machine-readable ``reason_code``;
    * the refused row in ``error_correlation`` carries ``evaluable: False`` and the same
      ``reason_code``, so a caller inspecting either structure sees the refusal.

    Refusal reasons: ``no_value``, ``scalar_not_per_compound``, ``misaligned``,
    ``non_finite``, ``degenerate_constant``. A constant vector is refused because it has no
    ranking — a "correlation" with it does not exist rather than being zero.
    """
    from scipy.stats import spearmanr

    rows = {name: est.to_dict() for name, est in estimates.items()}
    correlations: dict[str, Any] = {}
    not_evaluable: dict[str, Any] = {}
    if observed_error is not None:
        error = np.abs(np.asarray(observed_error, dtype=float))
        if error.ndim != 1:
            raise ValueError(
                "observed_error must be a 1-D array of per-row errors; got shape "
                f"{error.shape}. A pooled or per-target aggregate cannot be correlated with "
                "per-compound uncertainty values."
            )
        for name, est in estimates.items():
            refusal = _correlation_refusal(est, error)
            if refusal is not None:
                not_evaluable[name] = refusal
                correlations[name] = {
                    "spearman": None,
                    "evaluable": False,
                    "reason_code": refusal["reason_code"],
                    "reason": refusal["reason"],
                }
                continue
            values = np.asarray(est.value, dtype=float).ravel()
            rho = spearmanr(values, error).statistic
            correlations[name] = {
                "spearman": None if not np.isfinite(rho) else float(rho),
                "n": int(values.size),
                "evaluable": True,
                "per_compound": True,
            }

    epistemic = [n for n, e in estimates.items() if e.epistemic and e.value is not None]
    evaluable = any(c.get("evaluable") for c in correlations.values())
    return {
        "methods": rows,
        "epistemic_methods": epistemic,
        "error_correlation": correlations,
        "not_evaluable": not_evaluable,
        "evaluable": evaluable,
        "evaluation_status": (
            "measured"
            if evaluable
            else (
                "not_evaluable: no method supplied a per-compound vector aligned with "
                "observed_error"
                if observed_error is not None
                else "not_evaluable: no observed_error supplied, so nothing was measured"
            )
        ),
        "note": (
            "epistemic and empirical uncertainty answer different questions and must not be "
            "added together or averaged. A similarity gap is an applicability limitation and is "
            "not an uncertainty at all. A method is only a validated error predictor when it "
            "appears under `error_correlation` with `evaluable: True` and a finite spearman "
            "against genuinely held-out error; anything else is listed under `not_evaluable`."
        ),
    }


def _correlation_refusal(
    est: UncertaintyEstimate, error: np.ndarray
) -> dict[str, Any] | None:
    """Why this estimate cannot be correlated with ``error``, or ``None`` if it can.

    The scalar case is named separately because it is the one that was silently
    misrepresented: a target-level constant is not a per-compound error predictor, and the
    distinction has to be visible in the return value rather than in a docstring.
    """
    if est.value is None:
        return {
            "reason_code": "no_value",
            "reason": "the method produced no value, so there is nothing to correlate",
        }
    value = np.asarray(est.value, dtype=float)
    if value.ndim == 0:
        return {
            "reason_code": "scalar_not_per_compound",
            "reason": (
                f"scalar estimate ({float(value):.6g}) is a single aggregate, not a "
                "per-compound vector; it has no variance across rows and cannot predict "
                "per-compound error. Supply one value per row of observed_error."
            ),
            "value": float(value),
        }
    flat = value.ravel()
    if flat.size != error.size:
        return {
            "reason_code": "misaligned",
            "reason": (
                f"{flat.size} uncertainty values against {error.size} observed errors; the "
                "rows must be the same compounds in the same order"
            ),
            "n_values": int(flat.size),
            "n_error": int(error.size),
        }
    if not np.all(np.isfinite(flat)):
        return {
            "reason_code": "non_finite",
            "reason": "the vector contains non-finite values",
        }
    if np.unique(flat).size < 2:
        return {
            "reason_code": "degenerate_constant",
            "reason": (
                "every row has the same uncertainty value, so the vector has no ranking and "
                "a rank correlation with error does not exist"
            ),
            "value": float(flat[0]),
        }
    return None

"""Metrics, calibration and uncertainty — with the caveats that make them honest.

Rules encoded here
------------------
* Classification metrics are computed only when both classes are present;
  otherwise the metric is `None`, never 0.0 or 1.0.
* PR-AUC is reported alongside ROC-AUC because DTI datasets are extremely
  imbalanced and ROC-AUC is flattering under imbalance.
* `precision_at_k` and `recall_at_fixed_precision` are the metrics a target-fishing
  user actually experiences — they answer "what do I see in the top of the list".
* BEDROC (Truchon & Bayly 2007) with the same alpha convention is reported for
  early-recognition ranking quality; enrichment factor alone is not enough.
* Calibration is measured (ECE, Brier, reliability curve), not asserted.
* Conformal prediction intervals are computed with a *split* conformal scheme on
  the validation set, and coverage is reported on test — the number the interval
  promises is then checked, not assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Average precision (area under the precision–recall curve)."""
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def threshold_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        return {
            "threshold": threshold,
            "precision": None,
            "recall": None,
            "f1": None,
            "confusion": None,
            "n": int(len(y_true)),
            "note": "single-class truth: threshold metrics undefined",
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "n": int(len(y_true)),
    }


def _distinct_enough(y_score: np.ndarray, *, minimum: int = 2) -> bool:
    """Whether a score vector carries enough information to rank at all.

    A constant score vector produces an arbitrary ordering from `argsort`, and every
    rank-based metric then reports whatever that arbitrary order happens to give —
    including BEDROC = 1.0 for a completely uninformative model. That was observed on
    the target-cold split, where every score collapsed to the null and BEDROC reported a
    perfect early-recognition result for a model with ROC-AUC 0.500.

    Rank metrics must therefore refuse to score a degenerate vector rather than score it
    misleadingly.
    """
    scores = np.asarray(y_score, dtype=float)
    if scores.size == 0:
        return False
    return np.unique(scores).size >= minimum


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    if len(y_true) == 0 or not _distinct_enough(y_score):
        return None
    k = min(k, len(y_true))
    order = np.argsort(-np.asarray(y_score), kind="stable")[:k]
    return float(y_true[order].sum() / k)


def recall_at_fixed_precision(
    y_true: np.ndarray, y_score: np.ndarray, target_precision: float = 0.9
) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0 or not _distinct_enough(y_score):
        return None
    order = np.argsort(-np.asarray(y_score), kind="stable")
    ordered = y_true[order]
    cum_tp = np.cumsum(ordered)
    precision = cum_tp / np.arange(1, len(ordered) + 1)
    ok = np.where(precision >= target_precision)[0]
    if ok.size == 0:
        return None
    k = ok[-1] + 1
    return float(cum_tp[k - 1] / y_true.sum())


def enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, fraction: float = 0.01) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)
    if n == 0 or y_true.sum() == 0 or not _distinct_enough(y_score):
        return None
    top = max(1, int(math.ceil(fraction * n)))
    order = np.argsort(-np.asarray(y_score), kind="stable")[:top]
    hits = int(y_true[order].sum())
    return (hits / top) / (y_true.sum() / n)


def bedroc_bounds(n_act: int, n: int, alpha: float = 20.0) -> tuple[float, float]:
    """The RIE of the best and worst possible ranking, in closed form.

    Truchon & Bayly give these analytically, and the closed form is preferable to
    taking the extremes of a discrete weight vector because it does not depend on
    how the ranks happen to be spaced:

        RIE_max = (1 - exp(-alpha * r)) / (r * (1 - exp(-alpha)))
        RIE_min = (1 - exp( alpha * r)) / (r * (1 - exp( alpha)))

    with ``r = n_act / n``. RIE_max is the ranking with every active first; RIE_min
    the ranking with every active last. Both are verified against RDKit's
    ``CalcBEDROC`` in the test suite.

    Note that **RIE_min is not zero** (it is ~1e-7 at r = 0.01 and 9e-5 at
    r = 0.5). That is why chance BEDROC is not zero either — see
    :func:`bedroc_chance`.
    """
    if n <= 0 or n_act <= 0 or n_act > n:
        raise ValueError("need 0 < n_act <= n")
    r = n_act / n
    rie_max = -math.expm1(-alpha * r) / (r * -math.expm1(-alpha))
    rie_min = -math.expm1(alpha * r) / (r * -math.expm1(alpha))
    return rie_min, rie_max


def bedroc_chance(n_act: int, n: int, alpha: float = 20.0) -> float:
    """The BEDROC a ranking with no information scores, i.e. E[RIE] = 1.

    This is **not zero**, and the difference is large enough to reverse conclusions.
    It runs from ~0.055 at an active fraction of 0.01 to ~0.82 at 0.82:

        f = 0.01 → 0.055      f = 0.10 → 0.116
        f = 0.05 → 0.079      f = 0.20 → 0.204      f = 0.50 → 0.500

    A BEDROC of 0.30 on a set that is 82 % active is therefore *far worse than
    chance*, while the same 0.30 on a 1 % active set is a strong early-recognition
    result. Reporting BEDROC without its chance baseline is uninterpretable, so
    :func:`bedroc_detail` always returns both.
    """
    rie_min, rie_max = bedroc_bounds(n_act, n, alpha)
    return (1.0 - rie_min) / (rie_max - rie_min)


def _tie_averaged_weights(score: np.ndarray, alpha: float) -> tuple[np.ndarray, int]:
    """Rank weights with ties averaged, plus the number of tied groups.

    ``argsort`` imposes an arbitrary order on tied scores, and the metric then
    reports whatever that order happens to produce. Measured on a 200-row set with a
    40-way tie at the top, the spread across tie orders was **0.29 BEDROC units** —
    the same model scored anywhere from 0.11 to 0.40 depending on numpy's
    tie-breaking.

    Averaging the weight within each tied block removes the dependence entirely: it
    is the expected value over all consistent orderings, computed exactly rather
    than by sampling. A fully constant score vector then returns the chance value,
    which is the correct statement about a model with no ranking information — not
    ``None``, and certainly not the 1.0 that naive argsort produced.
    """
    n = len(score)
    order = np.argsort(-score, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1)
    weights = np.exp(-alpha * ranks / n)

    _, inverse = np.unique(score, return_inverse=True)
    n_groups = int(inverse.max()) + 1 if n else 0
    if n_groups == n:
        return weights, 0

    averaged = np.empty(n, dtype=np.float64)
    for group in range(n_groups):
        mask = inverse == group
        if mask.sum() > 1:
            averaged[mask] = weights[mask].mean()
        else:
            averaged[mask] = weights[mask]
    return averaged, int((np.bincount(inverse) > 1).sum())


def bedroc_detail(
    y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0
) -> dict[str, Any]:
    """BEDROC with everything needed to interpret it.

    Returns the standard score plus the raw RIE, both bounds, the chance baseline and
    a tie count — because a BEDROC number on its own is not interpretable. A caller
    that reports only ``bedroc`` is reporting a number whose meaning depends on the
    active fraction it was computed at.
    """
    y = np.asarray(y_true).astype(int)
    score = np.asarray(y_score, dtype=float)
    n = len(y)
    n_act = int(y.sum())
    out: dict[str, Any] = {
        "n": n,
        "n_active": n_act,
        "active_fraction": round(n_act / n, 6) if n else None,
        "alpha": alpha,
        "bedroc": None,
        "rie": None,
        "rie_min": None,
        "rie_max": None,
        "chance_bedroc": None,
        "tied_groups": None,
        "undefined_reason": None,
    }
    if n == 0:
        out["undefined_reason"] = "empty input"
        return out
    if n_act == 0:
        out["undefined_reason"] = "no actives: RIE is undefined"
        return out
    if n_act == n:
        # Every row is active, so every ranking is both best and worst. RDKit returns
        # 1.0 here; there is no information in the metric, so it is reported as
        # undefined rather than as a perfect result.
        out["undefined_reason"] = "all rows are active: BEDROC carries no information"
        return out

    weights, tied = _tie_averaged_weights(score, alpha)
    total_w = float(np.exp(-alpha * np.arange(1, n + 1) / n).sum())
    baseline = n_act * total_w / n
    rie = float(weights[y == 1].sum()) / baseline
    rie_min, rie_max = bedroc_bounds(n_act, n, alpha)
    chance = (1.0 - rie_min) / (rie_max - rie_min)

    out.update(
        {
            "rie": rie,
            "rie_min": rie_min,
            "rie_max": rie_max,
            "chance_bedroc": chance,
            "tied_groups": tied,
        }
    )

    if np.unique(score).size < 2:
        # A fully constant vector has no ranking at all. Tie-averaging makes the
        # value computable (it is the chance value), but returning it would let a
        # model with zero ranking information report a number that reads like a
        # measurement. Phase 1 removed exactly that artefact — BEDROC 1.0 for a
        # constant vector — so the refusal is kept, with the chance value still
        # reported so a reader can see what was declined.
        out["undefined_reason"] = (
            "constant score vector: no ranking exists. chance_bedroc is the value an "
            "uninformative ranking would score, and is not the model's result"
        )
        return out

    if rie_max - rie_min <= 1e-12:
        out["undefined_reason"] = "degenerate bounds"
        return out
    out["bedroc"] = float((rie - rie_min) / (rie_max - rie_min))
    return out


def bedroc(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0) -> float | None:
    """BEDROC (Truchon & Bayly 2007) — early-recognition ranking quality.

    The standard definition:

        w(r)    = exp(-alpha * r / N)              r = 1..N, rank 1 is best
        W       = sum of w over all ranks
        S       = sum of w over the actives' ranks
        RIE     = S / (n_act * W / N)              E[RIE] = 1 for an uninformative ranking
        BEDROC  = (RIE - RIE_min) / (RIE_max - RIE_min)

    **This function previously used ``(RIE - 1) / (RIE_max - 1)``, which is not the
    standard normalisation and is wrong in a specific, consequential way.** Because
    RIE legitimately falls below 1 for a worse-than-chance ranking, the old formula
    produced negative values — and a negative BEDROC is impossible under the
    standard definition, since RIE_min is by construction the *worst possible*
    ranking. The Phase 2 report's "BEDROC −0.413" was therefore not a BEDROC at all;
    it was a mis-normalised RIE.

    Under the corrected definition the useful reference point is
    :func:`bedroc_chance`, which is **not zero** (0.055 at an active fraction of
    0.01, 0.204 at 0.20). Compare against that, not against 0.

    alpha = 20 puts most of the weight in the top ~8 % of the list.

    Returns ``None`` when no ranking exists: no actives, all rows active, or a
    constant score vector. Ties among *otherwise distinct* scores are averaged rather
    than broken arbitrarily, so the result does not depend on numpy's tie-breaking.
    Use :func:`bedroc_detail` to see the bounds and the chance baseline alongside.
    """
    return bedroc_detail(y_true, y_score, alpha)["bedroc"]


def bootstrap_ci(
    metric_fn,
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float | None]:
    """Percentile bootstrap CI. Returns None bounds when resamples degenerate."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = metric_fn(np.asarray(y_true)[idx], np.asarray(y_score)[idx])
        if v is not None and np.isfinite(v):
            values.append(float(v))
    if len(values) < max(10, n_boot // 5):
        return {"low": None, "high": None, "n_valid_resamples": len(values)}
    lo = float(np.quantile(values, alpha / 2))
    hi = float(np.quantile(values, 1 - alpha / 2))
    return {"low": lo, "high": hi, "mean": float(np.mean(values)), "n_valid_resamples": len(values)}


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return {"n": int(len(y_true)), "note": "fewer than two points"}
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else None,
        "spearman": None,
        "pearson": None,
    }
    if len(np.unique(y_true)) > 1:
        out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
        out["pearson"] = float(pearsonr(y_true, y_pred).statistic)
    return out


def stratify_errors(
    y_true: np.ndarray, y_pred: np.ndarray, strata: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Per-stratum regression metrics — where a model actually fails."""
    strata_arr = np.asarray(strata)
    out: dict[str, dict[str, Any]] = {}
    for s in sorted(set(strata_arr.tolist())):
        mask = strata_arr == s
        out[str(s)] = regression_metrics(np.asarray(y_true)[mask], np.asarray(y_pred)[mask])
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        return {"ece": None, "bins": []}
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    detail = []
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        frac = float(mask.mean())
        ece += frac * abs(acc - conf)
        detail.append({"bin": b, "n": int(mask.sum()), "mean_confidence": conf,
                       "observed_rate": acc, "gap": acc - conf})
    return {"ece": float(ece), "bins": detail, "n_bins": n_bins}


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    from sklearn.metrics import brier_score_loss

    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    return float(brier_score_loss(y_true, y_prob))


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    return expected_calibration_error(y_true, y_prob, n_bins)["bins"]


class TemperatureScaler:
    """Temperature scaling calibrated on a held-out set, with the fitted T stored.

    Implemented with a 1-D grid + refine rather than gradient descent so it has no
    torch dependency and is deterministic across environments.
    """

    def __init__(self) -> None:
        self.temperature: float | None = None
        self.fitted_n: int = 0

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        eps = 1e-7
        p = np.clip(p, eps, 1 - eps)
        return np.log(p / (1 - p))

    @staticmethod
    def _nll(y: np.ndarray, logits: np.ndarray) -> float:
        p = 1 / (1 + np.exp(-logits))
        eps = 1e-12
        p = np.clip(p, eps, 1 - eps)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> "TemperatureScaler":
        y = np.asarray(y_true).astype(float)
        z = self._logit(np.asarray(y_prob, dtype=float))
        grid = np.concatenate([np.linspace(0.2, 5.0, 49)])
        best_t, best_loss = 1.0, float("inf")
        for t in grid:
            loss = self._nll(y, z / t)
            if loss < best_loss:
                best_t, best_loss = float(t), loss
        self.temperature = best_t
        self.fitted_n = int(len(y))
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        if self.temperature is None:
            raise RuntimeError("TemperatureScaler must be fitted before transform")
        z = self._logit(np.asarray(y_prob, dtype=float))
        return 1 / (1 + np.exp(-z / self.temperature))

    def to_dict(self) -> dict[str, Any]:
        return {"method": "temperature_scaling", "temperature": self.temperature,
                "fitted_n": self.fitted_n}


class SplitConformalRegressor:
    """Split-conformal prediction intervals for affinity regression.

    The interval width is the empirical quantile of absolute residuals on the
    calibration set; coverage on test is then *measured*, never promised.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.quantile: float | None = None
        self.n_calibration = 0

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> "SplitConformalRegressor":
        resid = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
        if resid.size == 0:
            raise ValueError("no calibration residuals")
        level = min(1.0, math.ceil((1 - self.alpha) * (resid.size + 1)) / resid.size)
        self.quantile = float(np.quantile(resid, level))
        self.n_calibration = int(resid.size)
        return self

    def interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.quantile is None:
            raise RuntimeError("SplitConformalRegressor must be calibrated first")
        y_pred = np.asarray(y_pred, float)
        return y_pred - self.quantile, y_pred + self.quantile

    def coverage(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        lo, hi = self.interval(y_pred)
        y = np.asarray(y_true, float)
        covered = (y >= lo) & (y <= hi)
        return {
            "target_coverage": 1 - self.alpha,
            "empirical_coverage": float(covered.mean()),
            "mean_width": float((hi - lo).mean()),
            "n": int(len(y)),
            "quantile": self.quantile,
            "n_calibration": self.n_calibration,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"method": "split_conformal", "alpha": self.alpha,
                "quantile": self.quantile, "n_calibration": self.n_calibration}


@dataclass
class MetricBundle:
    """A complete, self-describing evaluation result."""

    task: str
    metrics: dict[str, Any]
    n: int
    notes: list[str] = field(default_factory=list)
    strata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "n": self.n,
            "metrics": self.metrics,
            "strata": self.strata,
            "notes": self.notes,
        }

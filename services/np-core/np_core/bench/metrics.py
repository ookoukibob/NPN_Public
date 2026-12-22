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


def bedroc(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0) -> float | None:
    """BEDROC (Truchon & Bayly 2007) — early-recognition ranking quality.

    Definition used (and the reason the earlier draft was wrong):

        w(r)    = exp(-alpha * r / N)                  r = 1..N, 1 = best rank
        W       = sum over all ranks of w(r)
        S       = sum of w over the actives' ranks
        RIE     = S / (n_act * W / N)                  so random ranking → RIE = 1
        RIE_max = S_max / (n_act * W / N)              actives occupy ranks 1..n_act
        BEDROC  = (RIE - 1) / (RIE_max - 1)

    This normalisation makes random ranking exactly 0 and a perfect ranking exactly
    1, which is what makes BEDROC comparable across datasets with different active
    fractions. alpha = 20 puts most of the weight in the top ~8 % of the list.
    """
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    n_act = int(y_true.sum())
    if n == 0 or n_act == 0 or n_act == n:
        return None
    if not _distinct_enough(score):
        # A constant score has no ranking; any BEDROC computed from `argsort` would be
        # an artifact of tie-breaking, not a measurement.
        return None
    order = np.argsort(-score, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1)
    w = np.exp(-alpha * ranks / n)
    total_w = float(w.sum())
    if total_w <= 0:
        return None
    s = float(w[y_true == 1].sum())
    baseline = n_act * total_w / n
    rie = s / baseline
    # Perfect ranking: the n_act highest-weight positions.
    s_max = float(np.sort(w)[-n_act:].sum())
    rie_max = s_max / baseline
    if rie_max - 1.0 <= 1e-12:
        return None
    return float((rie - 1.0) / (rie_max - 1.0))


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

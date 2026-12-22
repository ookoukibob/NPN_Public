"""Per-target evaluation with cluster-aware uncertainty.

Why pooling is the wrong primary analysis
-----------------------------------------
The external evaluation pooled 4 029 rows from 22 targets into one ROC-AUC. That number
answers "if I drew a random potent/weak pair from the whole collection, how often does the
model order it correctly" — a question nobody asks, because a target-fishing user works one
target at a time.

Pooling is also *statistically* wrong here for a specific reason: each target has its own
model and its own isotonic calibrator, so the scores are not on a common scale. A pooled
AUC silently mixes 22 differently-calibrated score distributions, and a target whose
calibrator happens to sit high contributes mostly high ranks. The pooled number is therefore
partly a measurement of calibrator offsets.

What this module does instead
-----------------------------
* Metrics are computed **per target**, with the sample sizes and class counts that make
  them interpretable.
* The headline is a **macro average over eligible targets**, with the inclusion rule stated
  and the excluded targets listed — never silently dropped.
* Uncertainty uses a **two-level cluster bootstrap**: targets are resampled as clusters
  (because rows within a target are not independent — same model, same ligand set, often
  the same paper), and compounds are resampled within target (because one compound
  contributes several rows). Resampling rows independently, which the earlier code did,
  understates the interval because it treats 1 500 correlated rows as 1 500 independent
  observations.
* The top-1 % cutoff is reported with the **actual number of compounds it selects** and an
  interval, because "EF@1 %" on 15 compounds is a different claim from EF@1 % on 1 500.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .metrics import (
    bedroc,
    bedroc_chance,
    bedroc_detail,
    enrichment_factor,
    pr_auc,
    precision_at_k,
    roc_auc,
)

__all__ = [
    "MIN_TARGET_ROWS",
    "MIN_TARGET_ACTIVES",
    "MIN_TARGET_WEAK",
    "MIN_ROWS_FOR_ENRICHMENT",
    "evaluate_per_target",
    "macro_average",
    "cluster_bootstrap",
    "bootstrap_top_fraction",
    "top_fraction_count",
]

#: A target is eligible for the macro average only if it has at least this many scored
#: rows, this many confirmed actives, and this many weak binders. Below that, ROC-AUC and
#: PR-AUC are dominated by which handful of compounds happened to land in the test set.
MIN_TARGET_ROWS = 20
MIN_TARGET_ACTIVES = 5
MIN_TARGET_WEAK = 3

#: Minimum number of rows a top-fraction cutoff must select before the enrichment factor
#: carries any information.
#:
#: This is not a cosmetic guard. At the per-target sample sizes in the PDSP evaluation
#: (22–96 scored rows), ``ceil(0.01 * n) == 1``: the top 1 % is **a single compound**, so
#: EF@1 % can only take two values — 0 or ``1 / active_fraction`` — and it is decided by
#: whichever molecule the model happened to rank first. Measured on the Phase 2.1 run, both
#: models produced an *identical* macro EF@1 % of 1.2624, because both put an active on top.
#: That is a property of the cutoff, not a result.
MIN_ROWS_FOR_ENRICHMENT = 5


def _target_metrics(
    rows: pd.DataFrame, scores: np.ndarray, *, alpha: float = 20.0
) -> dict[str, Any]:
    """All metrics for one target, including why each is or is not defined."""
    y = rows["confirmed_active"].to_numpy().astype(int)
    s = np.asarray(scores, dtype=float)
    n = len(y)
    n_act = int(y.sum())
    n_weak = int(n - n_act)

    out: dict[str, Any] = {
        "n_rows": int(n),
        "n_compounds": int(rows["compound_key"].nunique()),
        "n_confirmed_active": n_act,
        "n_weak_binder": n_weak,
        "active_fraction": round(n_act / n, 6) if n else None,
        "roc_auc": None,
        "pr_auc": None,
        "bedroc": None,
        "bedroc_chance": None,
        "bedroc_above_chance": None,
        "ef_1pct": None,
        "ef_5pct": None,
        "precision_at_10": None,
        "ranking_valid": False,
        "undefined_reasons": [],
        "metric_notes": [],
    }

    if n == 0:
        out["undefined_reasons"].append("no rows")
        return out
    if n_act == 0 or n_weak == 0:
        out["undefined_reasons"].append(
            "single class: "
            + ("no confirmed actives" if n_act == 0 else "no weak binders")
            + ", so a discriminating metric is undefined"
        )
        return out
    if np.unique(s).size < 2:
        out["undefined_reasons"].append("constant score vector: no ranking exists")
        return out

    out["ranking_valid"] = True
    out["roc_auc"] = roc_auc(y, s)
    out["pr_auc"] = pr_auc(y, s)

    detail = bedroc_detail(y, s, alpha)
    out["bedroc"] = detail["bedroc"]
    out["bedroc_chance"] = detail["chance_bedroc"]
    if detail["bedroc"] is not None and detail["chance_bedroc"] is not None:
        out["bedroc_above_chance"] = detail["bedroc"] - detail["chance_bedroc"]

    out["ef_1pct"] = enrichment_factor(y, s, 0.01)
    out["ef_5pct"] = enrichment_factor(y, s, 0.05)
    out["precision_at_10"] = precision_at_k(y, s, 10)
    out["top_1pct_compounds"] = top_fraction_count(n, 0.01)
    out["top_5pct_compounds"] = top_fraction_count(n, 0.05)

    # Enrichment factors are only informative when the cutoff selects more than a couple of
    # rows. At k = 1 they reduce to "did the single top-ranked compound happen to be an
    # active", which is a coin flip dressed as a metric. Noted in `metric_notes` rather than
    # `undefined_reasons`, because it does not make the target ineligible for the AUC
    # averages — it makes one metric unavailable on that target.
    if out["top_1pct_compounds"] < MIN_ROWS_FOR_ENRICHMENT:
        out["ef_1pct"] = None
        out["metric_notes"].append(
            f"EF@1% undefined: the cutoff selects {out['top_1pct_compounds']} row(s), "
            f"below MIN_ROWS_FOR_ENRICHMENT ({MIN_ROWS_FOR_ENRICHMENT})"
        )
    if out["top_5pct_compounds"] < MIN_ROWS_FOR_ENRICHMENT:
        out["ef_5pct"] = None

    # A target that clears the row count but not the class counts still has a valid
    # ranking; it is simply too small to macro-average. Say so rather than dropping it.
    if n < MIN_TARGET_ROWS:
        out["undefined_reasons"].append(f"below MIN_TARGET_ROWS ({MIN_TARGET_ROWS})")
    if n_act < MIN_TARGET_ACTIVES:
        out["undefined_reasons"].append(f"below MIN_TARGET_ACTIVES ({MIN_TARGET_ACTIVES})")
    if n_weak < MIN_TARGET_WEAK:
        out["undefined_reasons"].append(f"below MIN_TARGET_WEAK ({MIN_TARGET_WEAK})")
    out["eligible_for_macro"] = not out["undefined_reasons"]
    return out


def top_fraction_count(n: int, fraction: float) -> int:
    """How many rows a top-`fraction` cutoff actually selects.

    ``enrichment_factor`` uses ``ceil(fraction * n)`` with a floor of 1. Reported
    separately because "EF@1 %" on a small target is computed on a handful of compounds and
    the number of them is what determines the resolution: each slot moves EF by
    ``1 / (k * active_fraction)``.
    """
    if n <= 0:
        return 0
    return max(1, int(math.ceil(fraction * n)))


def evaluate_per_target(
    frame: pd.DataFrame,
    scores: np.ndarray | pd.Series,
    *,
    target_column: str = "target_id",
    alpha: float = 20.0,
) -> dict[str, dict[str, Any]]:
    """Per-target metrics for every target present in `frame`."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(frame):
        raise ValueError(f"got {len(scores)} scores for {len(frame)} rows")
    out: dict[str, dict[str, Any]] = {}
    for target_id, group in frame.groupby(target_column, sort=True):
        idx = group.index.to_numpy()
        position = frame.index.get_indexer(idx)
        out[str(target_id)] = _target_metrics(group, scores[position], alpha=alpha)
    return out


def macro_average(per_target: dict[str, dict[str, Any]], metric: str) -> dict[str, Any]:
    """Macro average over eligible targets, with the inclusion rule made explicit.

    The average is unweighted: each eligible target counts once, regardless of how many
    rows it contributed. That is the right choice for "how does this model perform on a
    target", and it is deliberately *not* the same as the pooled number — the gap between
    the two is itself informative (it shows how much the pooled figure is driven by the
    largest targets).
    """
    eligible = {t: m for t, m in per_target.items() if m.get("eligible_for_macro")}
    excluded = {
        t: m.get("undefined_reasons", []) for t, m in per_target.items()
        if not m.get("eligible_for_macro")
    }
    values = [
        m[metric] for m in eligible.values()
        if m.get(metric) is not None and np.isfinite(m[metric])
    ]
    return {
        "metric": metric,
        "macro_mean": float(np.mean(values)) if values else None,
        "macro_median": float(np.median(values)) if values else None,
        "macro_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "macro_min": float(np.min(values)) if values else None,
        "macro_max": float(np.max(values)) if values else None,
        "n_eligible_targets": len(eligible),
        "n_targets_with_metric": len(values),
        "n_excluded_targets": len(excluded),
        "inclusion_rule": (
            f"targets with >= {MIN_TARGET_ROWS} scored rows, >= {MIN_TARGET_ACTIVES} "
            f"confirmed actives and >= {MIN_TARGET_WEAK} weak binders"
        ),
        "excluded": excluded,
        "eligible_targets": sorted(eligible),
    }


def _resample_indices(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    *,
    target_column: str = "target_id",
    compound_column: str = "compound_key",
) -> np.ndarray:
    """Two-level cluster resample: targets, then compounds within target.

    Rows inside a target share a model, a ligand set and often a source paper; rows for
    one compound share its structure. Neither is independent, so resampling rows directly
    would treat 1 500 correlated observations as 1 500 independent ones and report an
    interval that is far too narrow.
    """
    groups = list(frame.groupby(target_column, sort=False))
    if not groups:
        return np.array([], dtype=int)

    chosen = rng.integers(0, len(groups), len(groups))
    out: list[int] = []
    positions = frame.index
    for pick in chosen:
        _, group = groups[pick]
        compounds = group.groupby(compound_column, sort=False)
        comp_keys = list(compounds.groups)
        if not comp_keys:
            continue
        comp_pick = rng.integers(0, len(comp_keys), len(comp_keys))
        for c in comp_pick:
            sub = compounds.get_group(comp_keys[c])
            out.extend(positions.get_indexer(sub.index).tolist())
    return np.asarray(out, dtype=int)


def cluster_bootstrap(
    frame: pd.DataFrame,
    scores: np.ndarray | pd.Series,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
    target_column: str = "target_id",
    compound_column: str = "compound_key",
    label_column: str = "confirmed_active",
) -> dict[str, Any]:
    """Cluster-aware percentile bootstrap for a pooled metric.

    Returns the point estimate, the interval, and the number of resamples that were
    usable — a degenerate resample (one class, constant scores) yields no metric and is
    counted rather than imputed.
    """
    scores_arr = np.asarray(scores, dtype=float)
    y_all = frame[label_column].to_numpy().astype(int)
    point = metric_fn(y_all, scores_arr)

    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        idx = _resample_indices(frame, rng, target_column=target_column,
                                compound_column=compound_column)
        if idx.size == 0:
            continue
        value = metric_fn(y_all[idx], scores_arr[idx])
        if value is not None and np.isfinite(value):
            values.append(float(value))

    if len(values) < max(10, n_boot // 5):
        return {
            "point": point,
            "low": None,
            "high": None,
            "n_valid_resamples": len(values),
            "method": "two-level cluster bootstrap (targets, then compounds)",
            "note": "too few usable resamples: interval not reported",
        }
    return {
        "point": point,
        "low": float(np.quantile(values, alpha / 2)),
        "high": float(np.quantile(values, 1 - alpha / 2)),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "n_valid_resamples": len(values),
        "n_boot": n_boot,
        "method": "two-level cluster bootstrap (targets, then compounds)",
        "level": 1 - alpha,
    }


def bootstrap_top_fraction(
    frame: pd.DataFrame,
    scores: np.ndarray | pd.Series,
    *,
    fraction: float = 0.01,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
    target_column: str = "target_id",
    compound_column: str = "compound_key",
    label_column: str = "confirmed_active",
) -> dict[str, Any]:
    """How many *compounds* the top-`fraction` cutoff selects, and how sure that is.

    The user-facing question behind EF@1 % is "how many compounds do I screen, and how many
    of them are potent". The first half of that is a count, and its uncertainty comes from
    the resampling of the evaluation frame — not from the model.
    """
    scores_arr = np.asarray(scores, dtype=float)
    y_all = frame[label_column].to_numpy().astype(int)
    k = top_fraction_count(len(y_all), fraction)

    def _selected(y: np.ndarray, s: np.ndarray) -> float | None:
        if len(y) == 0 or np.unique(s).size < 2:
            return None
        kk = top_fraction_count(len(y), fraction)
        order = np.argsort(-s, kind="stable")[:kk]
        return float(y[order].sum())

    point = _selected(y_all, scores_arr)

    rng = np.random.default_rng(seed)
    hits: list[float] = []
    for _ in range(n_boot):
        idx = _resample_indices(frame, rng, target_column=target_column,
                                compound_column=compound_column)
        if idx.size == 0:
            continue
        v = _selected(y_all[idx], scores_arr[idx])
        if v is not None:
            hits.append(v)

    compounds = int(frame.loc[np.argsort(-scores_arr, kind="stable")[:k], compound_column].nunique()) \
        if len(scores_arr) else 0
    return {
        "fraction": fraction,
        "n_rows_selected": k,
        "n_distinct_compounds_selected": compounds,
        "actives_in_top_k": point,
        "precision_at_k": (point / k) if point is not None and k else None,
        "actives_ci95": {
            "low": float(np.quantile(hits, alpha / 2)) if len(hits) >= 10 else None,
            "high": float(np.quantile(hits, 1 - alpha / 2)) if len(hits) >= 10 else None,
            "n_valid_resamples": len(hits),
        },
        "resolution_note": (
            f"each of the {k} slots changes precision by {1 / k:.3f}; on a frame this small "
            "the top-1 % statistic has very coarse resolution"
        ),
    }

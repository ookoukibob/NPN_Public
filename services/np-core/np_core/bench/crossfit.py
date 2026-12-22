"""True cross-fitted stacking — the thing the previous OOF construction was not.

The reported ensemble number was produced like this (`scripts/train_models.py::build_oof`):

1. train the base models once, on the scaffold split's train fold
2. predict the scaffold split's **test** fold
3. split those test rows 80/20
4. fit the stacker on the 80 %, report on the 20 %

That is not cross-fitting, and the problem is not cosmetic:

* The stacker's "holdout" is a subset of the same test fold the base models were already
  evaluated on, so the ensemble score and the base-model score are reported on **different
  row sets** — which is exactly why `0.912` and `0.927` were never comparable.
* The stacker sees base predictions from **one** base fit. A single fit means the base
  models' variance is invisible to the stacker: if that one fit happens to be lucky on a
  target, the stacker learns to trust it there.
* Calibration and stacking boundaries are not nested: the same rows choose the stacker's
  weights and its reported performance.

`cross_fit` implements the protocol the brief requires:

    for each of K folds of the TRAIN portion:
        fit base models on the other K-1 folds
        predict the held-out fold
    assemble the OOF matrix from those held-out predictions
    fit the stacker on the OOF matrix
    evaluate once, on the untouched TEST fold

Base-model fitting, feature scaling, calibration and stacking all happen inside the
training portion. The test fold is touched exactly once, at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class FoldResult:
    fold: int
    n_train: int
    n_valid: int
    predictions: np.ndarray            # held-out predictions, aligned with valid_idx
    y_true: np.ndarray
    valid_idx: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossFitResult:
    folds: list[FoldResult]
    oof_X: np.ndarray
    oof_y: np.ndarray
    oof_index: np.ndarray
    feature_names: list[str]
    per_fold_metrics: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def fold_metric_summary(self, metric: str = "roc_auc") -> dict[str, Any]:
        """Mean, std and range of a metric across folds.

        Reporting a single number from a single fit hides exactly the variance a reviewer
        needs. A model whose fold-to-fold ROC-AUC ranges 0.72–0.94 is a different object
        from one that reports 0.93 every time.
        """
        values = [m[metric] for m in self.per_fold_metrics if m.get(metric) is not None]
        if not values:
            return {"metric": metric, "n": 0, "mean": None, "std": None}
        arr = np.asarray(values, dtype=float)
        return {
            "metric": metric,
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else None,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "values": [float(v) for v in arr],
        }


def _fold_indices(
    indices: np.ndarray, k: int, seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(indices)
    return [np.sort(chunk) for chunk in np.array_split(shuffled, k)]


def cross_fit(
    df: pd.DataFrame,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fit_predict: Callable[[pd.DataFrame, np.ndarray, np.ndarray], tuple[np.ndarray, list[str]]],
    k_folds: int = 5,
    seed: int = 20260101,
    min_rows_per_fold: int = 20,
) -> CrossFitResult:
    """K-fold cross-fitting of an arbitrary base-model trainer.

    Parameters
    ----------
    fit_predict
        ``(df, fit_idx, predict_idx) -> (predictions, feature_names)``. It must fit *all*
        of its own state (preprocessing, scaling, model, calibration) using only `fit_idx`,
        and return predictions for `predict_idx`. Anything fitted on `predict_idx` is
        leakage and this function cannot detect it — hence the contract is stated here and
        asserted by the tests that use it.
    """
    if k_folds < 2:
        raise ValueError("cross-fitting needs at least 2 folds")
    if len(train_idx) < k_folds * min_rows_per_fold:
        raise ValueError(
            f"training portion has {len(train_idx)} rows, too few for {k_folds} folds of "
            f"at least {min_rows_per_fold}"
        )

    folds = _fold_indices(np.asarray(train_idx), k_folds, seed)
    results: list[FoldResult] = []
    feature_names: list[str] = []

    for i, valid_idx in enumerate(folds):
        fit_idx = np.setdiff1d(np.asarray(train_idx), valid_idx)
        predictions, names = fit_predict(df, fit_idx, valid_idx)
        if len(predictions) != len(valid_idx):
            raise ValueError(
                f"fold {i}: got {len(predictions)} predictions for {len(valid_idx)} rows"
            )
        if not feature_names:
            feature_names = list(names)
        y_true = df.iloc[valid_idx]["label"].to_numpy()
        results.append(
            FoldResult(
                fold=i,
                n_train=int(len(fit_idx)),
                n_valid=int(len(valid_idx)),
                predictions=np.asarray(predictions, dtype=float),
                y_true=y_true,
                valid_idx=valid_idx,
                metrics=_fold_metrics(y_true, predictions),
            )
        )

    oof_index = np.concatenate([r.valid_idx for r in results])
    oof_X = np.concatenate([r.predictions.reshape(-1, 1) for r in results], axis=0)
    oof_y = np.concatenate([r.y_true for r in results])

    notes = [
        f"{k_folds}-fold cross-fitting over the training portion only",
        f"the test fold ({len(test_idx)} rows) is not used anywhere in this function",
        "every fold refits its preprocessing and model from scratch on its own fit rows",
    ]

    return CrossFitResult(
        folds=results,
        oof_X=oof_X,
        oof_y=oof_y,
        oof_index=oof_index,
        feature_names=feature_names,
        per_fold_metrics=[r.metrics for r in results],
        notes=notes,
    )


def _fold_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    from .metrics import brier, expected_calibration_error, pr_auc, roc_auc

    y_true = np.asarray(y_true).astype(int)
    report = {
        "n": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "roc_auc": roc_auc(y_true, y_score),
        "pr_auc": pr_auc(y_true, y_score),
        "brier": brier(y_true, y_score),
        "ece": expected_calibration_error(y_true, y_score)["ece"],
    }
    if report["roc_auc"] is None:
        report["note"] = "single-class fold: ranking metrics undefined"
    return report


def assemble_stacker_matrix(
    per_model_oof: dict[str, CrossFitResult],
    df: pd.DataFrame,
    feature_builder: Callable[[str, dict[str, float], dict[str, Any]], tuple[np.ndarray, list[str]]],
    *,
    context_for_row: Callable[[str], dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Combine several models' OOF predictions into the stacker's design matrix.

    `per_model_oof` maps model_id → its own CrossFitResult. All members must share the same
    `oof_index`, otherwise the rows are not aligned and the matrix would silently mix
    predictions from different observations.
    """
    model_ids = list(per_model_oof)
    if not model_ids:
        raise ValueError("no models supplied")
    reference = per_model_oof[model_ids[0]].oof_index
    for mid, res in per_model_oof.items():
        if not np.array_equal(res.oof_index, reference):
            raise ValueError(
                f"{mid} OOF index differs from {model_ids[0]}: the models were cross-fitted "
                "on different folds, so their predictions are not row-aligned"
            )

    rows: list[list[float]] = []
    names: list[str] = []
    for position, row_idx in enumerate(reference):
        target_id = str(df.iloc[row_idx]["target_id"])
        predictions = {
            mid: float(per_model_oof[mid].oof_X[position, 0]) for mid in model_ids
        }
        x, feature_names, _detail = feature_builder(target_id, predictions, context_for_row(target_id))
        if not names:
            names = list(feature_names)
        rows.append(list(x))
    return (
        np.asarray(rows, dtype=float),
        np.asarray([int(df.iloc[i]["label"]) for i in reference]),
        reference,
        names,
    )

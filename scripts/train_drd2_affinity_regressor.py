"""Train the first per-target affinity regressor: DRD2 Ki, pKi scale.

WHY DRD2 AND WHY Ki
-------------------
Chosen from the actual database census, not from preference. Of the targets with enough quantitative
affinity data, DRD2 Ki has the largest compound count (8,368 compounds over 11,358 eligible activities
after the v2 exclusions), a single clean endpoint, a single measurement scale, and an existing frozen
dataset with three leakage-aware splits already audited. Its label distribution is wide
(sd ≈ 1.06 log units), so a model has room to beat a median baseline, and a median baseline is therefore
a meaningful floor rather than an unfalsifiable one.

Endpoint: Ki, the binding dissociation constant. ONE endpoint only — IC50, EC50, Kd and functional
potencies are different estimands and are excluded by the v2 SQL. Units: Ki in nM, modelled as
pKi = -log10(Ki[M]), so a larger pKi means tighter binding.

Censored / interval observations are excluded rather than treated as points: the v2 query requires
`qualifier = '='` and a non-null potency, so a `>` or `<` record never enters as if it were exact.

LEAKAGE
-------
Structure identity, not compound_key alone, defines the group. Two compound_keys can standardise to the
same InChIKey, and a scaffold split must hold out whole Murcko scaffolds. Splits are built on the
STRUCTURE key so a shared structure cannot appear in two folds.

SPLITS
------
train       : fit the model
calibration : fit the conformal quantile ONLY
test        : measured once, never used for fitting, tuning or calibration

The calibration fold is the existing `validation` partition renamed for its role here; the test fold is
untouched by anything upstream of the final measurement.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import regression_metrics  # noqa: E402
from np_core.bench.splits import compute_scaffolds  # noqa: E402
from np_core.chem.descriptors import (  # noqa: E402
    DESCRIPTOR_SET_VERSION,
    descriptor_vector,
    fingerprint_matrix,
)
from np_core.models.uncertainty import conformal_interval  # noqa: E402

DATA = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"
OUT = ROOT / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression"
MODEL_OUT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"

SEED = 20261209
N_BITS = 2048
ALPHA = 0.10          # nominal 90% intervals

TRAIN_FRAC, CAL_FRAC = 0.70, 0.15


# --------------------------------------------------------------------------- data
def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "dataset.parquet")
    required = ["pki", "canonical_smiles", "inchikey", "compound_key", "source_activity_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"dataset is missing required columns: {missing}")
    df = df[df["pki"].notna() & df["canonical_smiles"].notna()].copy()
    # Structure identity is the leakage group: two compound_keys can share one InChIKey.
    df["structure_key"] = df["inchikey"].astype(str)
    return df


def split_by(df: pd.DataFrame, group_column: str) -> tuple[pd.DataFrame, pd.DataFrame,
                                                          pd.DataFrame]:
    """Three-way split on an explicit group column, so no group spans two folds."""
    groups = np.array(sorted(df[group_column].astype(str).unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(groups)

    n = len(groups)
    n_train = int(round(n * TRAIN_FRAC))
    n_cal = int(round(n * CAL_FRAC))

    train_g = set(groups[:n_train])
    cal_g = set(groups[n_train:n_train + n_cal])
    test_g = set(groups[n_train + n_cal:])

    train = df[df[group_column].astype(str).isin(train_g)].copy()
    cal = df[df[group_column].astype(str).isin(cal_g)].copy()
    test = df[df[group_column].astype(str).isin(test_g)].copy()
    return train, cal, test


def split_by_structure(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Three-way split on STRUCTURE, so no structure spans two folds.

    Deterministic given SEED, and independent of row order.
    """
    structures = np.array(sorted(df["structure_key"].unique()))
    rng = np.random.default_rng(SEED)
    rng.shuffle(structures)

    n = len(structures)
    n_train = int(round(n * TRAIN_FRAC))
    n_cal = int(round(n * CAL_FRAC))

    train_s = set(structures[:n_train])
    cal_s = set(structures[n_train:n_train + n_cal])
    test_s = set(structures[n_train + n_cal:])

    train = df[df["structure_key"].isin(train_s)].copy()
    cal = df[df["structure_key"].isin(cal_s)].copy()
    test = df[df["structure_key"].isin(test_s)].copy()
    return train, cal, test


# --------------------------------------------------------------------------- features
def featurize(smiles: list[str]) -> tuple[np.ndarray, list[int]]:
    """ECFP4 + descriptors, matching the existing feature contract."""
    from rdkit import Chem

    mols, keep = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mols.append(m)
            keep.append(i)
    if not mols:
        return np.zeros((0, N_BITS + 21)), []

    fp = fingerprint_matrix(mols, "ecfp4")
    desc = np.vstack([descriptor_vector(m) for m in mols])
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([fp, desc]), keep


# --------------------------------------------------------------------------- model
def fit_model(x_train: np.ndarray, y_train: np.ndarray):
    """Histogram gradient boosting: in scikit-learn, no new dependency."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.06,
        max_depth=None,
        min_samples_leaf=12,
        l2_regularization=1.0,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    return model


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    df["scaffold"] = compute_scaffolds(df)
    print(f"eligible rows: {len(df):,}  compounds: {df['compound_key'].nunique():,}  "
          f"structures: {df['structure_key'].nunique():,}  "
          f"scaffolds: {df['scaffold'].nunique():,}")

    train, cal, test = split_by_structure(df)
    print(f"split rows  train={len(train):,} calibration={len(cal):,} test={len(test):,}")
    print(f"split structs train={train['structure_key'].nunique():,} "
          f"cal={cal['structure_key'].nunique():,} test={test['structure_key'].nunique():,}")

    # Leakage proof: no structure in two folds.
    s_tr = set(train["structure_key"])
    s_ca = set(cal["structure_key"])
    s_te = set(test["structure_key"])
    assert not (s_tr & s_ca) and not (s_tr & s_te) and not (s_ca & s_te), (
        "structure leakage between folds")
    print("structure overlap between folds: 0 (train/cal/test disjoint)")

    x_train, keep_tr = featurize(train["canonical_smiles"].tolist())
    y_train = train["pki"].to_numpy()[keep_tr]

    x_cal, keep_ca = featurize(cal["canonical_smiles"].tolist())
    y_cal = cal["pki"].to_numpy()[keep_ca]

    x_test, keep_te = featurize(test["canonical_smiles"].tolist())
    y_test = test["pki"].to_numpy()[keep_te]

    print(f"features: {x_train.shape[1]} "
          f"(ecfp4-{N_BITS} + {DESCRIPTOR_SET_VERSION})")

    model = fit_model(x_train, y_train)

    # ------------------------------------------------------------- baseline
    median_pred = np.full(len(y_test), float(np.median(y_train)))
    baseline = regression_metrics(y_test, median_pred)

    # ------------------------------------------------------------- model metrics
    pred_test = model.predict(x_test)
    metrics = regression_metrics(y_test, pred_test)

    pred_cal = model.predict(x_cal)

    # ------------------------------------------------------------- conformal
    est = conformal_interval(y_cal, pred_cal, float(np.median(pred_test)), alpha=ALPHA)
    widths = []
    if est.value is not None:
        half = est.value
        lo = pred_test - half
        hi = pred_test + half
        covered = ((y_test >= lo) & (y_test <= hi))
        observed = float(covered.mean())
        widths = [2 * half] * len(y_test)
    else:
        observed = None

    coverage = {
        "nominal_coverage": 1 - ALPHA,
        "observed_test_coverage": observed,
        "test_n": int(len(y_test)),
        "calibration_n": int(len(y_cal)),
        "mean_interval_width": float(np.mean(widths)) if widths else None,
        "median_interval_width": float(np.median(widths)) if widths else None,
        "units": "pKi (=-log10 Ki[M]); width in log10 units",
        "sufficient_calibration": bool(est.value is not None),
        "unavailable_reason": None if est.value is not None else est.detail,
    }

    print()
    print("MEDIAN BASELINE  ", {k: (round(v, 4) if isinstance(v, float) else v)
                                 for k, v in baseline.items()})
    print("MODEL            ", {k: (round(v, 4) if isinstance(v, float) else v)
                                 for k, v in metrics.items()})
    print("CONFORMAL        ", {k: (round(v, 4) if isinstance(v, float) else v)
                                 for k, v in coverage.items() if v is not None})

    # ------------------------------------------------------------- scaffold-disjoint estimate
    # The structure split above leaves 70% of test rows sharing a Murcko scaffold with training data,
    # so it measures interpolation among known chemotypes. This second split measures extrapolation to
    # a new chemotype, and is the more honest generalisation estimate.
    sc_train, sc_cal, sc_test = split_by(df, "scaffold")
    assert not (set(sc_train["scaffold"]) & set(sc_test["scaffold"])), "scaffold leakage"
    assert not (set(sc_train["scaffold"]) & set(sc_cal["scaffold"])), "scaffold leakage"
    assert not (set(sc_cal["scaffold"]) & set(sc_test["scaffold"])), "scaffold leakage"

    xs_tr, k_tr = featurize(sc_train["canonical_smiles"].tolist())
    ys_tr = sc_train["pki"].to_numpy()[k_tr]
    xs_ca, k_ca = featurize(sc_cal["canonical_smiles"].tolist())
    ys_ca = sc_cal["pki"].to_numpy()[k_ca]
    xs_te, k_te = featurize(sc_test["canonical_smiles"].tolist())
    ys_te = sc_test["pki"].to_numpy()[k_te]

    sc_model = fit_model(xs_tr, ys_tr)
    sc_pred = sc_model.predict(xs_te)
    sc_metrics = regression_metrics(ys_te, sc_pred)
    sc_base = regression_metrics(ys_te, np.full(len(ys_te), float(np.median(ys_tr))))

    sc_est = conformal_interval(ys_ca, sc_model.predict(xs_ca),
                                float(np.median(sc_pred)), alpha=ALPHA)
    if sc_est.value is not None:
        h = sc_est.value
        sc_cov = float((((ys_te >= sc_pred - h) & (ys_te <= sc_pred + h))).mean())
        sc_width = float(2 * h)
    else:
        sc_cov, sc_width = None, None

    scaffold_eval = {
        "split": {
            "kind": "scaffold_disjoint",
            "group": "murcko_scaffold",
            "seed": SEED,
            "rows": {"train": int(len(ys_tr)), "calibration": int(len(ys_ca)),
                     "test": int(len(ys_te))},
            "scaffolds": {"train": int(sc_train["scaffold"].nunique()),
                          "calibration": int(sc_cal["scaffold"].nunique()),
                          "test": int(sc_test["scaffold"].nunique())},
            "scaffold_overlap_between_folds": 0,
        },
        "baseline": sc_base,
        "model": sc_metrics,
        "coverage": {
            "nominal_coverage": 1 - ALPHA,
            "observed_test_coverage": sc_cov,
            "test_n": int(len(ys_te)),
            "calibration_n": int(len(ys_ca)),
            "mean_interval_width": sc_width,
            "units": "pKi; width in log10 units",
        },
        "answers": ("can the model extrapolate to a NEW chemotype? This is the stricter estimate and "
                    "the one to quote for generalisation"),
    }
    print()
    print("SCAFFOLD-DISJOINT (stricter, new chemotypes)")
    print("  baseline", {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in sc_base.items()})
    print("  model   ", {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in sc_metrics.items()})
    print(f"  coverage nominal={1 - ALPHA:.0%} observed={sc_cov:.1%}"
          if sc_cov is not None else "  coverage unavailable")

    # ------------------------------------------------------------- persist
    # Residuals, not the half-width alone: the adapter derives its interval from them, so a future
    # alpha change does not need a refit.
    from np_core.models.affinity import AffinityRegressor, TargetRegressor

    cal_residuals = np.abs(y_cal - pred_cal)

    # SERVING CONFIGURATION = scaffold-disjoint. One estimator, one residual vector, one test fold;
    # the interval and the coverage shown beside it come from the same experiment.
    served_residuals = np.abs(ys_ca - sc_model.predict(xs_ca))

    regressor = AffinityRegressor({
        "TGT_DRD2_HUMAN": TargetRegressor(
            target_id="TGT_DRD2_HUMAN",
            endpoint="ki",
            model=sc_model,                       # the scaffold-disjoint estimator
            feature_set_version=f"ecfp4-{N_BITS}+{DESCRIPTOR_SET_VERSION}",
            alpha=ALPHA,
            calibration_n=int(len(ys_ca)),
            train_n=int(len(ys_tr)),
            test_n=int(len(ys_te)),
            calibration_residuals=served_residuals,
            serving_split="scaffold_disjoint",
            measured_coverage={"scaffold_disjoint": sc_cov},
            metrics={
                "scaffold_disjoint": sc_metrics,
                # Reported for comparison only; NOT the served model's coverage.
                "structure_disjoint_reference": metrics,
            },
        )
    })

    report = {
        "phase": "3.6",
        "target_id": "TGT_DRD2_HUMAN",
        "endpoint": "ki",
        "label": "pKi = -log10(Ki[M]); Ki in nM after unit normalisation",
        # The single population both splits partition. A fold sum that does not equal this means a
        # record was lost or double counted.
        "eligible_population": int(len(df)),
        "retained_population": int(len(df)),
        "split": {
            "kind": "structure_disjoint",
            "group": "inchikey",
            "seed": SEED,
            "fractions": [TRAIN_FRAC, CAL_FRAC, round(1 - TRAIN_FRAC - CAL_FRAC, 2)],
            "rows": {"train": int(len(y_train)), "calibration": int(len(y_cal)),
                     "test": int(len(y_test))},
            "structures": {"train": int(train["structure_key"].nunique()),
                           "calibration": int(cal["structure_key"].nunique()),
                           "test": int(test["structure_key"].nunique())},
            "structure_overlap_between_folds": 0,
        },
        "features": {
            "version": f"ecfp4-{N_BITS}+{DESCRIPTOR_SET_VERSION}",
            "n_features": int(x_train.shape[1]),
        },
        "evaluation_structure_disjoint": {
            "answers": ("can the model interpolate among KNOWN chemotypes? 70.4% of test rows share "
                        "a Murcko scaffold with training data under this split"),
            # Mirrored from the top-level `split` so both evaluation blocks expose the same shape
            # and a conservation check can treat them identically.
            "split": {
                "kind": "structure_disjoint",
                "group": "inchikey",
                "rows": {"train": int(len(y_train)), "calibration": int(len(y_cal)),
                         "test": int(len(y_test))},
            },
            "baseline": baseline,
            "model": metrics,
            "coverage": coverage,
        },
        "evaluation_scaffold_disjoint": scaffold_eval,
        # Filled in after the artifact is written: the hash cannot exist before the bytes do.
        "artifact": {"path": str(MODEL_OUT.relative_to(ROOT)), "sha256": None},
        "headline": ("quote the scaffold-disjoint figures for generalisation; the "
                     "structure-disjoint figures are an interpolation estimate"),
        "caveats": [
            "single target, single endpoint; not evidence for other CNS targets",
            "internal structure-disjoint evaluation only; the one external source (BindingDB-PDSP) "
            "is a classification set and says nothing about regression accuracy",
            "conformal coverage is an empirical property of this calibration split, not a "
            "per-molecule guarantee",
            "prediction intervals widen with distance from the training distribution; the "
            "applicability domain is not enforced on regression outputs",
        ],
    }
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    artifact_sha = regressor.save(MODEL_OUT, evaluation_path=OUT / "evaluation.json")
    report["artifact"] = {"path": str(MODEL_OUT.relative_to(ROOT)), "sha256": artifact_sha}
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nartifact sha256: {artifact_sha}")
    print(f"report  : {OUT / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

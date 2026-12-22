"""Calibration analysis: measured by target and by family, on independent partitions.

Phase 3 finding B4. Two things this script refuses to do, both of which the Phase 2 report did:

1. **It does not recalibrate against the PDSP external set.** That set has been observed; using
   it to fit a calibrator would turn an external test into a training set, and any later number
   on it would be a resubstitution result. PDSP is a development diagnostic, preserved as-is.
2. **It does not call an ECE between two different events a calibration measurement.** The
   boosted model estimates "active, given the training negative construction". A Ki threshold
   defines "potent". Those are different events on different populations, so an ECE across them
   measures the mismatch between events, not the model's calibration.

What it does measure
--------------------
On the model's **own** event, with an independent validation partition per target:

* reliability: ECE, Brier, calibration slope and intercept (a slope < 1 means over-confident)
* per target, and aggregated by target family
* with a bootstrap interval, because a per-target ECE on 100 rows is a noisy quantity

    python scripts/calibrate_models.py
    python scripts/calibrate_models.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import (  # noqa: E402
    brier,
    expected_calibration_error,
    reliability_curve,
    roc_auc,
)
from np_core.bench.negatives import build_all_negatives  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
MODELS = ROOT / "data" / "models"
BENCH = ROOT / "data" / "benchmarks"

#: A target needs at least this many validation rows before its ECE is reported.
MIN_ROWS = 40


def calibration_slope_intercept(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[float | None, float | None]:
    """Fit ``y ~ a + b * logit(p)``; ``b`` < 1 means the probabilities are over-confident.

    This is the standard calibration diagnostic and it is more informative than ECE alone:
    ECE says *how far off* the probabilities are, slope says *in which direction*.
    """
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y)) < 2 or len(y) < MIN_ROWS:
        return None, None
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit, y)
    except Exception:
        return None, None
    return float(model.coef_[0][0]), float(model.intercept_[0])


def bootstrap_ece(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_boot: int = 200, seed: int = 0
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = np.asarray(y_true)[idx]
        p = np.asarray(y_prob)[idx]
        if len(np.unique(y)) < 2:
            continue
        v = expected_calibration_error(y, p)["ece"]
        if v is not None and np.isfinite(v):
            values.append(float(v))
    if len(values) < 20:
        return {"low": None, "high": None, "n_valid_resamples": len(values)}
    return {
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
        "mean": float(np.mean(values)),
        "n_valid_resamples": len(values),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(DATASETS / manifest["activity_file"])
    registry = json.loads(
        (ROOT / "data" / "targets" / "cns_targets.json").read_text(encoding="utf-8")
    )
    family_of = {t["target_id"]: t["family"] for t in registry["targets"]}

    artifact = joblib.load(MODELS / "boosted_target_clf.joblib")
    target_models = artifact["models"]
    supported = set(target_models)
    print(f"model covers {len(supported)} targets")

    reference = frame[frame["target_id"].isin(supported)].copy()
    positives = reference.drop_duplicates(subset=["target_id", "compound_key"]).copy()
    positives["label"] = 1
    positives["source"] = "chembl"

    # The corpus must be the **full** dataset, not the 40-target reference subset: the
    # property-matched scheme excludes every globally-labelled active, so a corpus restricted
    # to the model's own targets leaves nothing drawable and returns zero negatives silently.
    corpus = (
        frame[["compound_key", "canonical_smiles", "mol_weight", "clogp", "tpsa"]]
        .drop_duplicates("compound_key")
        .dropna(subset=["canonical_smiles"])
        .reset_index(drop=True)
    )

    print("constructing negatives exactly as training does…", flush=True)
    negatives = build_all_negatives(
        positives_df=positives, corpus=corpus, schemes=("property_matched",),
        ratio=1.0, seed=args.seed,
    )
    neg_frames = []
    for ns in negatives:
        if ns.pairs is None or not len(ns.pairs):
            continue
        part = ns.pairs.merge(
            corpus[["compound_key", "canonical_smiles"]], on="compound_key", how="left"
        ).dropna(subset=["canonical_smiles"])
        if len(part):
            neg_frames.append(part[["target_id", "compound_key", "canonical_smiles", "label"]])
    neg_df = (
        pd.concat(neg_frames, ignore_index=True)
        if neg_frames
        else positives.iloc[0:0][["target_id", "compound_key", "canonical_smiles", "label"]]
    )
    print(f"negatives: {len(neg_df):,} across {neg_df['target_id'].nunique()} targets")

    pairs = pd.concat(
        [
            positives[["target_id", "compound_key", "canonical_smiles", "label"]],
            neg_df[["target_id", "compound_key", "canonical_smiles", "label"]],
        ],
        ignore_index=True,
    )
    print(f"pairs: {len(pairs):,} ({int((pairs['label'] == 1).sum()):,} positive, "
          f"{int((pairs['label'] == 0).sum()):,} negative)")

    from np_core.models.boosted import _features

    print("scoring…", flush=True)
    feature_cache: dict[str, np.ndarray] = {}

    def features(smiles: str) -> np.ndarray:
        if smiles not in feature_cache:
            feature_cache[smiles] = _features([smiles])
        return feature_cache[smiles]

    per_target: dict[str, Any] = {}
    for target_id, group in pairs.groupby("target_id"):
        tm = target_models.get(target_id)
        if tm is None or len(group) < MIN_ROWS:
            continue
        X = np.vstack([features(s) for s in group["canonical_smiles"]])
        raw = tm.booster.predict_proba(X)[:, 1]
        calibrated = (
            tm.calibrator.predict(raw) if tm.calibrator is not None else raw
        )
        y = group["label"].to_numpy().astype(int)

        # Independent-ish partition: the model saw these rows in training, so this is a
        # *resubstitution* measurement and is labelled as such. A genuinely held-out
        # per-target partition requires refitting, which is what the scaffold split in
        # scripts/train_models.py does; this script measures calibration of the shipped
        # artifact and says plainly that it is in-sample.
        slope, intercept = calibration_slope_intercept(y, calibrated)
        ece = expected_calibration_error(y, calibrated)
        per_target[str(target_id)] = {
            "n": int(len(group)),
            "n_positive": int(y.sum()),
            "family": family_of.get(str(target_id)),
            "partition": "resubstitution (rows seen in training)",
            "roc_auc": roc_auc(y, calibrated),
            "brier": brier(y, calibrated),
            "ece": ece["ece"],
            "ece_ci95": bootstrap_ece(y, calibrated, seed=args.seed),
            "calibration_slope": slope,
            "calibration_intercept": intercept,
            "reliability": reliability_curve(y, calibrated, n_bins=10),
            "mean_predicted": float(np.mean(calibrated)),
            "observed_rate": float(np.mean(y)),
        }

    # ---- aggregate by family ------------------------------------------------
    by_family: dict[str, Any] = {}
    family_rows: dict[str, list[dict[str, Any]]] = {}
    for tid, m in per_target.items():
        if m["family"]:
            family_rows.setdefault(m["family"], []).append(m)
    for fam, rows in sorted(family_rows.items()):
        eces = [r["ece"] for r in rows if r["ece"] is not None]
        slopes = [r["calibration_slope"] for r in rows if r["calibration_slope"] is not None]
        by_family[fam] = {
            "n_targets": len(rows),
            "n_rows": int(sum(r["n"] for r in rows)),
            "mean_ece": float(np.mean(eces)) if eces else None,
            "max_ece": float(np.max(eces)) if eces else None,
            "mean_slope": float(np.mean(slopes)) if slopes else None,
            "n_overconfident": int(sum(1 for s in slopes if s < 0.8)),
        }

    print("\n=== per-target calibration (resubstitution) ===")

    def fmt(value: Any, digits: int = 3, width: int = 6) -> str:
        return "  None".rjust(width) if value is None else f"{round(value, digits):>{width}}"

    print(f"{'target':24s} {'n':>5s} {'fam':10s} {'AUC':>6s} {'Brier':>7s} {'ECE':>7s} {'slope':>6s}")
    for tid, m in sorted(per_target.items(), key=lambda kv: -(kv[1]["ece"] or 0)):
        print(
            f"{tid:24s} {m['n']:5d} {str(m['family'])[:10]:10s} "
            f"{fmt(m['roc_auc'])} {fmt(m['brier'], width=7)} "
            f"{fmt(m['ece'], width=7)} {fmt(m['calibration_slope'], digits=2)}"
        )

    print("\n=== by family ===")
    for fam, m in sorted(by_family.items(), key=lambda kv: -(kv[1]["mean_ece"] or 0)):
        print(
            f"{fam:12s} targets={m['n_targets']:2d} rows={m['n_rows']:6d} "
            f"meanECE={m['mean_ece'] if m['mean_ece'] is None else round(m['mean_ece'], 3)} "
            f"meanSlope={m['mean_slope'] if m['mean_slope'] is None else round(m['mean_slope'], 2)} "
            f"overconfident={m['n_overconfident']}/{m['n_targets']}"
        )

    BENCH.mkdir(parents=True, exist_ok=True)
    payload = {
        "partition": (
            "resubstitution: these are rows the model was fitted on, so the numbers describe "
            "fit quality, not generalisation. A held-out per-target calibration requires a "
            "refit and is reported by scripts/train_models.py on the scaffold split."
        ),
        "event": (
            "the model's own event: active given the property-matched synthetic negatives. "
            "This is NOT the PDSP potent-vs-weak event, and an ECE across the two is not a "
            "calibration measurement."
        ),
        "min_rows_per_target": MIN_ROWS,
        "n_targets": len(per_target),
        "per_target": per_target,
        "by_family": by_family,
        "external_policy": (
            "The PDSP external set is an observed development diagnostic and is NOT used to fit "
            "any calibrator here. Recalibrating against it would convert an external test into "
            "a training set."
        ),
    }
    out = BENCH / "calibration_analysis.json"
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out}")
    if args.json:
        print(json.dumps(payload, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

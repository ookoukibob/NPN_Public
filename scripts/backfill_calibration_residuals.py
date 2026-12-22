"""Backfill per-target calibration residuals into the shipped artifact.

The residual SD is what serving uses to report an *empirical* uncertainty. It is computed at
training time by `scripts/train_models.py`, but the shipped artifact predates that change, so
`uncertainty` currently reports only the label-count term.

This script computes the same quantity from the calibration analysis — the RMSE of the
calibrated probabilities against the observed labels on the pair set — and writes it into each
target's `metrics`. It refuses to invent a value for a target the analysis did not cover.

    python scripts/backfill_calibration_residuals.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

DATASETS = ROOT / "data" / "datasets"
MODELS = ROOT / "data" / "models"


def main() -> int:
    manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(DATASETS / manifest["activity_file"])

    artifact_path = MODELS / "boosted_target_clf.joblib"
    artifact = joblib.load(artifact_path)
    target_models = artifact["models"]

    from np_core.bench.negatives import build_all_negatives
    from np_core.models.boosted import _features

    supported = set(target_models)
    reference = frame[frame["target_id"].isin(supported)].copy()
    positives = reference.drop_duplicates(subset=["target_id", "compound_key"]).copy()
    positives["label"] = 1
    positives["source"] = "chembl"

    corpus = (
        frame[["compound_key", "canonical_smiles", "mol_weight", "clogp", "tpsa"]]
        .drop_duplicates("compound_key")
        .dropna(subset=["canonical_smiles"])
        .reset_index(drop=True)
    )

    print("building negatives…", flush=True)
    negatives = build_all_negatives(
        positives_df=positives, corpus=corpus, schemes=("property_matched",), ratio=1.0, seed=0
    )
    neg_frames = []
    for ns in negatives:
        if ns.pairs is None or not len(ns.pairs):
            continue
        part = ns.pairs.merge(
            corpus[["compound_key", "canonical_smiles"]], on="compound_key", how="left"
        ).dropna(subset=["canonical_smiles"])
        if len(part):
            neg_frames.append(part[["target_id", "canonical_smiles", "label"]])
    neg_df = pd.concat(neg_frames, ignore_index=True) if neg_frames else positives.iloc[0:0]

    pairs = pd.concat(
        [
            positives[["target_id", "canonical_smiles", "label"]],
            neg_df[["target_id", "canonical_smiles", "label"]],
        ],
        ignore_index=True,
    )
    print(f"pairs: {len(pairs):,}")

    cache: dict[str, np.ndarray] = {}

    def features(smiles_list):
        missing = [s for s in smiles_list if s not in cache]
        if missing:
            matrix = _features(missing)
            for s, row in zip(missing, matrix):
                cache[s] = row
        return np.vstack([cache[s] for s in smiles_list])

    updated = 0
    for target_id, group in pairs.groupby("target_id"):
        tm = target_models.get(str(target_id))
        if tm is None or len(group) < 40:
            continue
        X = features(group["canonical_smiles"].tolist())
        raw = tm.booster.predict_proba(X)[:, 1]
        calibrated = tm.calibrator.predict(raw) if tm.calibrator is not None else raw
        y = group["label"].to_numpy().astype(float)
        residual_sd = float(np.sqrt(np.mean((calibrated - y) ** 2)))
        tm.metrics["calibration_residual_sd"] = residual_sd
        tm.metrics["calibration_residual_n"] = int(len(group))
        tm.metrics["calibration_residual_partition"] = (
            "resubstitution on the property-matched pair set; describes fit, not generalisation"
        )
        updated += 1

    joblib.dump(artifact, artifact_path)
    print(f"backfilled calibration_residual_sd for {updated} targets -> {artifact_path}")

    from np_core.models.boosted import BoostedTargetClassifier

    reloaded = BoostedTargetClassifier.load(artifact_path)
    probe = sorted(supported)[0]
    p = reloaded.predict("c1ccc2[nH]ccc2c1", [probe])[0]
    print(
        f"verify: {probe} uncertainty={p.uncertainty:.4f} kind={p.uncertainty_kind}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

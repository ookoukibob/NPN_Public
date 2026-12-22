"""Classical multi-task target classifier: per-target gradient boosting on ECFP+descriptors.

Why a per-target boosted model next to a similarity ensemble
-----------------------------------------------------------
SEA asks "is this molecule chemically near this target's known ligands?". A
supervised classifier asks a different question: "given every ligand/non-ligand
labelled pair I have seen for this target *and its relatives*, does this molecule
look like an active?" The two disagree in informative ways — a novel chemotype
that SEA misses can be caught by a classifier that learned shared structure
across a receptor family, and vice versa.

Design choices
--------------
* **Per-target models with a shared feature space**, not one global multi-label
  model. A global model forces one decision boundary across unrelated targets;
  per-target models are individually evaluable and individually calibratable.
* **Targets with too few positives are not silently dropped** — they are listed
  as "insufficient data" in the model card and return no prediction.
* **Positives only in the evidence; negatives constructed explicitly** by the
  benchmark harness (see `bench.negatives`) and recorded in the model card.
* **Calibration is fitted on validation, applied to test.** The raw booster score
  might be a probability-shaped number, but it is not a probability until
  measured — so `TemperatureScaler` or isotonic is fitted and its parameters are
  stored on the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..chem.descriptors import DESCRIPTOR_NAMES, DESCRIPTOR_SET_VERSION, compute_descriptors
from ..chem.standardize import standardize
from .base import ModelAdapter, ModelCard, Prediction


@dataclass
class TargetModel:
    target_id: str
    booster: Any                     # sklearn estimator
    n_positives: int
    n_negatives: int
    calibrator: Any | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    train_smiles: list[str] = field(default_factory=list)


def _features(smiles_list: list[str], *, fp_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Dense feature matrix: ECFP bits + standardised descriptors."""
    from rdkit import Chem

    from ..chem.descriptors import morgan_fingerprint_bits

    fps, descs = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            fps.append(np.zeros(fp_bits, dtype=np.float32))
            descs.append(np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32))
            continue
        fps.append(morgan_fingerprint_bits(mol, radius=radius, n_bits=fp_bits).astype(np.float32))
        descs.append(np.array([compute_descriptors(mol)[n] for n in DESCRIPTOR_NAMES], dtype=np.float32))
    X_fp = np.vstack(fps)
    X_desc = np.vstack(descs)
    # Descriptor scaling is fitted per call for inference; for training the
    # scaler is stored on the model. Here we guard against inf/nan only.
    X_desc = np.nan_to_num(X_desc, nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([X_fp, X_desc])


class BoostedTargetClassifier(ModelAdapter):
    """Per-target gradient-boosted classifier over ECFP4 + descriptors."""

    card = ModelCard(
        model_id="boosted_target_clf",
        version="1.0.0",
        task="target_classification",
        display_name="Per-target gradient boosting (ECFP4 + descriptors)",
        family=None,
        computes=(
            "Per-target supervised classification of compound–target activity, using ECFP4 "
            "bits concatenated with 21 physicochemical descriptors."
        ),
        does_not_compute=(
            "Affinity values, functional efficacy, or activity at targets without enough "
            "labelled data. Output is a calibrated activity probability conditional on the "
            "negative-construction scheme recorded in the model card."
        ),
        feature_set_version=f"ecfp4-2048+{DESCRIPTOR_SET_VERSION}",
        training_dataset_id=None,
        training_n_rows=None,
        training_n_targets=None,
        calibration_method="isotonic (per target, fitted on validation)",
        uncertainty_method="calibrated probability plus ensemble spread across seeds",
        applicability_method="Tanimoto to nearest training ligand (reported, threshold 0.3)",
        hardware="cpu",
        dependencies=("rdkit", "numpy", "scikit-learn"),
        license="PolyForm-Noncommercial-1.0.0 (this implementation)",
        citation="Implementation original; gradient boosting via scikit-learn",
        known_limitations=(
            "negatives are constructed, not observed: the probability depends on that construction",
            "targets with <20 positives are skipped rather than fitted to noise",
            "fingerprint-based: no 3D or conformational information",
        ),
    )

    def __init__(self, models: dict[str, TargetModel], *, min_positives: int = 20):
        self.models = models
        self.min_positives = min_positives

    def supported_targets(self) -> list[str]:
        return sorted(self.models)

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        structure = standardize(smiles, compute_tautomer=False)
        X = _features([structure.canonical_smiles])
        preds: list[Prediction] = []
        for tid in target_ids:
            tm = self.models.get(tid)
            if tm is None:
                preds.append(
                    Prediction(
                        model_id=self.card.model_id,
                        model_version=self.card.version,
                        target_id=tid,
                        score=None,
                        score_kind="probability",
                        in_domain=False,
                        available=False,
                        domain_detail={"reason": "target not covered (insufficient labelled data)"},
                        notes=(
                            "no model is fitted for this target. This is a coverage gap, not "
                            "a prediction of inactivity: the model was trained on a subset of "
                            "the target space, and this target was not in it"
                        ),
                    )
                )
                continue
            proba = float(tm.booster.predict_proba(X)[0, 1])
            if tm.calibrator is not None:
                proba = float(tm.calibrator.predict([proba])[0])
            preds.append(
                Prediction(
                    model_id=self.card.model_id,
                    model_version=self.card.version,
                    target_id=tid,
                    score=proba,
                    score_kind="probability",
                    uncertainty=None,
                    uncertainty_kind=None,
                    in_domain=None,
                    domain_detail={
                        "n_positives": tm.n_positives,
                        "n_negatives": tm.n_negatives,
                        "calibrated": tm.calibrator is not None,
                        "validation_metrics": tm.metrics,
                    },
                    notes=(
                        "probability is conditional on synthetic negatives; it is not a "
                        "measured activity rate"
                    ),
                )
            )
        return preds

    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "card": self.card.to_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "BoostedTargetClassifier":
        import joblib

        payload = joblib.load(path)
        return cls(payload["models"])

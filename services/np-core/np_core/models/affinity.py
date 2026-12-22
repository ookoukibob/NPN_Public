"""Per-target affinity regression, served through the existing adapter contract.

SCOPE — read this before trusting a number
-------------------------------------------
This adapter serves ONE target and ONE endpoint: DRD2, Ki, on the pKi scale (pKi = -log10(Ki[M])). A
larger pKi means tighter binding. It is the first served affinity regression task, not a general
"affinity model": a target it was not trained on is `available=False` with a reason, never a fabricated
value.

WHAT THE INTERVAL IS, AND IS NOT
---------------------------------
The interval is a split-conformal band whose half-width is the `1 - alpha` quantile of ABSOLUTE
calibration residuals. Its coverage is a measured property of that calibration set — reported with the
number, not assumed from the nominal level. It is **not** a per-molecule guarantee: one compound may sit
far outside the band while the band still covers 87% of compounds overall. It is also not an
applicability-domain verdict; a compound unlike anything in training receives the same width as one that
is nearly identical to a training molecule.

MEASURED PERFORMANCE (see data/experiments/phase-03.6/drd2_ki_regression/evaluation.json)
    structure-disjoint  (interpolation among known chemotypes): R2 0.687, observed coverage 90.3%
    scaffold-disjoint   (NEW chemotypes)                     : R2 0.503, observed coverage 87.2%

The scaffold-disjoint figures are the ones to quote for generalisation. The structure-disjoint split
leaves 70% of test rows sharing a Murcko scaffold with training data, so its higher R2 partly measures
recognition rather than prediction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..bench.metrics import regression_metrics
from ..models.base import ModelAdapter, ModelCard, Prediction
from ..models.uncertainty import conformal_interval

N_BITS = 2048
DEFAULT_ALPHA = 0.10


@dataclass
class TargetRegressor:
    """One fitted regressor for one (target, endpoint) pair."""

    target_id: str
    endpoint: str
    model: Any
    feature_set_version: str
    alpha: float
    calibration_n: int
    train_n: int
    #: Test-fold size for the SERVING split, so the coverage denominator is auditable.
    test_n: int = 0
    #: Which evaluation the served estimator and residuals come from. Coverage is read by THIS key,
    #: never by a hardcoded literal, so a model swap cannot silently pair a new estimator with an old
    #: coverage figure.
    serving_split: str = "scaffold_disjoint"
    #: Half-widths measured on the calibration fold, kept as a vector so a per-prediction interval can
    #: be formed without refitting anything.
    calibration_residuals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Measured coverage on the held-out test fold, by split kind. Reported, never assumed.
    measured_coverage: dict[str, float | None] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def half_width(self) -> float | None:
        """The conformal half-width, or None when calibration was insufficient."""
        if self.calibration_residuals.size < 10:
            return None
        est = conformal_interval(
            self.calibration_residuals, np.zeros_like(self.calibration_residuals),
            0.0, alpha=self.alpha,
        )
        return est.value


class AffinityRegressor(ModelAdapter):
    """Per-target pKi regressor with a conformal interval."""

    card = ModelCard(
        model_id="drd2_ki_regressor",
        version="1.0.0",
        task="affinity_regression",
        display_name="DRD2 Ki regressor (ECFP4 + descriptors, pKi scale)",
        family=None,
        computes=(
            "pKi for DRD2 (pKi = -log10 of Ki in molar units) from 2D structure alone, with a "
            "split-conformal prediction interval at the requested coverage level."
        ),
        does_not_compute=(
            "Binding affinity for any target other than DRD2; any endpoint other than Ki; "
            "efficacy, agonism or antagonism; a per-molecule error guarantee; 3D or "
            "conformational effects; or a probability of any kind. The interval is a coverage "
            "statement about a population, not about one compound."
        ),
        feature_set_version=f"ecfp4-{N_BITS}+desc-v1",
        training_dataset_id="drd2_ki",
        training_n_rows=None,
        training_n_targets=1,
        calibration_method=(
            # Deliberately does NOT name a split. Which fold was used is reported by
            # `served.calibration.calibration_partition`, which reads the model's own
            # `serving_split`; a hardcoded split name here drifted once already.
            "split-conformal on the held-out calibration fold; the interval is the empirical "
            "quantile of absolute residuals. Coverage MEASURED on a test fold that was not used "
            "for fitting, tuning or calibration. The specific split in force is reported in "
            "served.calibration.calibration_partition."
        ),
        uncertainty_method=(
            "conformal_width — a prediction-interval half-width. It is an empirical error "
            "statement from held-out residuals, not an epistemic estimate, and it does not vary "
            "per molecule."
        ),
        applicability_method=(
            "NONE ENFORCED on regression output. Distance-to-training is not reported, so a "
            "compound outside the training distribution receives a normal-looking interval. "
            "Treat extrapolation as unsupported."
        ),
        hardware="cpu",
        dependencies=("rdkit", "numpy", "scikit-learn"),
        license="PolyForm-Noncommercial-1.0.0 (this implementation)",
        citation="Implementation original; gradient boosting via scikit-learn",
        known_limitations=(
            "one target, one endpoint; not evidence for other CNS targets",
            "scaffold-disjoint R2 0.50 on new chemotypes, materially below the structure-disjoint 0.69",
            "observed coverage on new chemotypes was 87.2% at a nominal 90%, i.e. slightly optimistic",
            "no applicability domain: extrapolation is reported as confidently as interpolation",
            "evaluated internally only, on two disjoint splits (structure-disjoint R2 0.69 for "
            "interpolation among known chemotypes; scaffold-disjoint R2 0.50 for new chemotypes, "
            "which is the serving configuration); no independent EXTERNAL regression validation "
            "exists - the one external source (BindingDB-PDSP) is a classification set and says "
            "nothing about regression accuracy",
        ),
    )

    def __init__(self, models: dict[str, TargetRegressor], *, artifact_path: Path | None = None,
                 artifact_sha256: str | None = None, evaluation: dict[str, Any] | None = None):
        self.models = models
        self.artifact_path = str(artifact_path) if artifact_path else None
        self.artifact_sha256 = artifact_sha256
        self.evaluation = evaluation or {}

    # ------------------------------------------------------------------ contract
    def supported_targets(self) -> list[str]:
        return sorted(self.models)

    def is_available(self) -> tuple[bool, str]:
        if not self.models:
            return False, "no fitted regression model is loaded"
        return True, ""

    def describe(self) -> dict[str, Any]:
        """Report what is served using ONLY the already-declared `served` fields.

        `sanitize_model_card` publishes a fixed field set (`SERVED_PUBLIC_FIELDS`). Emitting a
        per-target dict under `served` added keys it does not declare, so the whole block was
        quarantined and the card reported `partial`. The declared fields are sufficient:
        `status` carries the served scope and `calibration` carries the interval method and the
        measured coverage.
        """
        info = super().describe()

        tm = next(iter(self.models.values()), None)
        scope = (
            f"DRD2 Ki only (endpoint=ki, pKi scale); {len(self.models)} target model(s). "
            f"Feature set {tm.feature_set_version}." if tm else "no target model loaded"
        )
        info["served"] = {
            "status": scope,
            # Basename only: an absolute path is quarantined by the release boundary, and a
            # filesystem path has no business on the wire anyway.
            "artifact": Path(self.artifact_path).name if self.artifact_path else None,
            "n_train": tm.train_n if tm else 0,
            "n_target_models": len(self.models),
            # Only fields `SERVED_NESTED_FIELDS["calibration"]` declares. The per-prediction block
            # (interval, units, measured coverage) is where a caller reads those facts.
            "calibration": {
                "calibration_method": "split-conformal on absolute residuals",
                "calibration_partition": f"{tm.serving_split} calibration fold" if tm else "none",
                "calibration_validation_status": (
                    "coverage MEASURED on a held-out test fold; 87.2% observed at 90% nominal on "
                    "scaffold-disjoint (new chemotypes), 90.3% on structure-disjoint"
                    if tm else "no calibration performed"
                ),
            },
        }
        return info

    # ------------------------------------------------------------------ features
    def _featurize(self, smiles: str) -> np.ndarray | None:
        from rdkit import Chem

        from ..chem.descriptors import descriptor_vector, fingerprint_matrix

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = fingerprint_matrix([mol], "ecfp4")[0]
        desc = np.nan_to_num(descriptor_vector(mol), nan=0.0, posinf=0.0, neginf=0.0)
        return np.concatenate([fp, desc]).reshape(1, -1)

    # ------------------------------------------------------------------ predict
    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        out: list[Prediction] = []
        x = None
        for tid in target_ids:
            tm = self.models.get(tid)
            if tm is None:
                # Absence, not a zero. A target this model was not fitted for has nothing to say.
                out.append(Prediction(
                    model_id=self.card.model_id,
                    model_version=self.card.version,
                    target_id=tid,
                    score=None,
                    score_kind="regression",
                    available=False,
                    notes=(
                        f"{self.card.model_id} was not fitted for {tid}; only "
                        f"{self.supported_targets()} are served. No value is invented."
                    ),
                    domain_detail={"unsupported_target": True},
                ))
                continue

            if x is None:
                x = self._featurize(smiles)
            if x is None:
                out.append(Prediction(
                    model_id=self.card.model_id, model_version=self.card.version,
                    target_id=tid, score=None, score_kind="regression", available=False,
                    notes="the structure could not be parsed",
                    domain_detail={"invalid_input": "unparseable SMILES"},
                ))
                continue

            point = float(tm.model.predict(x)[0])
            half = tm.half_width()

            # The interval is only offered when calibration was sufficient AND coverage was measured.
            # A width without a measured coverage would be a claim, not a report.
            interval = None
            served_coverage = tm.measured_coverage.get(tm.serving_split)
            coverage_block: dict[str, Any] = {
                "nominal_coverage": 1 - tm.alpha,
                "observed_test_coverage": served_coverage,
                "calibration_n": tm.calibration_n,
                "test_n": tm.test_n,
                # Which split the coverage belongs to. Stated so a reader can check that the
                # interval and the coverage describe the same experiment.
                "serving_split": tm.serving_split,
                "units": "pKi",
                "available": False,
                "unavailable_reason": None,
            }
            if half is None:
                coverage_block["unavailable_reason"] = (
                    "calibration fold had fewer than 10 residuals; a conformal quantile cannot be "
                    "estimated, so no interval is reported")
            elif coverage_block["observed_test_coverage"] is None:
                coverage_block["unavailable_reason"] = (
                    "interval width is available but its coverage was never measured on a held-out "
                    "fold, so it is withheld rather than presented as a guarantee")
            else:
                interval = [point - half, point + half]
                coverage_block["available"] = True

            out.append(Prediction(
                model_id=self.card.model_id,
                model_version=self.card.version,
                target_id=tid,
                score=point,
                score_kind="regression",
                available=True,
                in_domain=None,          # no applicability domain is enforced for regression
                uncertainty=half,
                uncertainty_kind="conformal_width" if half is not None else None,
                uncertainty_note=(
                    "half-width of a split-conformal interval on the pKi scale; a population "
                    "coverage statement, not a per-molecule guarantee"
                    if half is not None else
                    "no validated interval: calibration residuals were insufficient"
                ),
                domain_detail={
                    "endpoint": tm.endpoint,
                    "units": "pKi",
                    "prediction_interval": interval,
                    "coverage": coverage_block,
                    "feature_set_version": tm.feature_set_version,
                },
                notes=(
                    "pKi = -log10(Ki[M]); larger means tighter binding. Interval is conformal and "
                    "its coverage is measured on a held-out fold, not assumed"
                ),
            ))
        return out

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Path) -> "AffinityRegressor":
        import joblib

        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        payload = joblib.load(path)

        eval_path = Path(payload.get("evaluation_path", ""))
        evaluation = (
            json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        )

        tm = TargetRegressor(
            target_id=payload["target_id"],
            endpoint=payload["endpoint"],
            model=payload["model"],
            feature_set_version=payload["feature_set_version"],
            alpha=float(payload.get("alpha", DEFAULT_ALPHA)),
            calibration_n=int(payload.get("calibration_n", 0)),
            train_n=int(payload.get("train_n", 0)),
            test_n=int(payload.get("test_n", 0)),
            serving_split=str(payload.get("serving_split", "scaffold_disjoint")),
            calibration_residuals=np.asarray(payload.get("calibration_residuals", []),
                                             dtype=float),
            measured_coverage=payload.get("measured_coverage", {}),
            metrics=payload.get("metrics", {}),
        )
        return cls({tm.target_id: tm}, artifact_path=path, artifact_sha256=sha,
                   evaluation=evaluation)

    def save(self, path: Path, *, evaluation_path: Path | None = None) -> str:
        import joblib

        tm = next(iter(self.models.values()))
        payload = {
            "model": tm.model,
            "target_id": tm.target_id,
            "endpoint": tm.endpoint,
            "feature_set_version": tm.feature_set_version,
            "alpha": tm.alpha,
            "calibration_n": tm.calibration_n,
            "train_n": tm.train_n,
            "test_n": tm.test_n,
            "serving_split": tm.serving_split,
            "calibration_residuals": tm.calibration_residuals.tolist(),
            "measured_coverage": tm.measured_coverage,
            "metrics": tm.metrics,
            "evaluation_path": str(evaluation_path) if evaluation_path else "",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

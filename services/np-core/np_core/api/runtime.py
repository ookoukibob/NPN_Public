"""Runtime state: registry, store, models — loaded once, shared across requests.

Loading is lazy and explicit. The service starts with the registry and the
evidence store; models are loaded from disk only if their artifacts exist, and a
missing artifact is *reported* through `/api/models` rather than crashing or being
silently absent.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..diagnostics import describe, log_exception
from ..store.sqlite_store import EvidenceStore
from ..targets.registry import TargetRegistry

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data"
REGISTRY_PATH = DATA / "targets" / "cns_targets.json"
DB_PATH = DATA / "np_core.sqlite"
MODELS_DIR = DATA / "models"
DATASETS_DIR = DATA / "datasets"

#: The dataset the models are trained on. Named explicitly rather than inferred:
#: the directory also holds the frozen external validation set, and letting the
#: API report whichever manifest sorts last would silently swap the answer.
TRAINING_DATASET_ID = "cns_chembl_v1"


@dataclass
class Runtime:
    registry: TargetRegistry | None = None
    store: EvidenceStore | None = None
    models: dict[str, Any] = field(default_factory=dict)
    model_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    dataset_manifest: dict[str, Any] | None = None
    dataset_manifests: dict[str, dict[str, Any]] = field(default_factory=dict)
    ensemble: Any = None

    def load(self) -> "Runtime":
        if REGISTRY_PATH.exists():
            self.registry = TargetRegistry.load(REGISTRY_PATH)
        self.store = EvidenceStore(DB_PATH)
        self._load_models()
        self._load_dataset_manifest()
        return self

    def _load_dataset_manifest(self) -> None:
        """Load every dataset manifest; designate the training one explicitly.

        ``data/datasets/`` now holds more than one manifest — the training set
        (``cns_chembl_v1``) and the frozen external validation set
        (``external_pdsp_ki``). Picking by filename sort would let an external
        dataset silently become "the" dataset the API reports, so the training
        manifest is selected by dataset id and the rest are kept alongside it.
        """
        self.dataset_manifests = {}
        for path in sorted(DATASETS_DIR.glob("*.manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            dataset_id = manifest.get("dataset_id") or path.name.removesuffix(
                ".manifest.json"
            )
            self.dataset_manifests[dataset_id] = manifest

        training = self.dataset_manifests.get(TRAINING_DATASET_ID)
        if training is None:
            # Fall back to the newest manifest that describes a training set: it
            # carries the activity hash, which external validation sets do not.
            hashed = [
                (mid, m) for mid, m in self.dataset_manifests.items() if m.get("activity_sha256")
            ]
            if hashed:
                training = sorted(hashed, key=lambda kv: kv[1].get("created_at") or "")[-1][1]
        self.dataset_manifest = training

    def _load_models(self) -> None:
        """Load every artifact we can, and record why the others are not loaded."""
        from ..models.boosted import BoostedTargetClassifier
        from ..models.ensemble import EnsembleMetaModel
        from ..models.sea_lite import SEALite

        sea_path = MODELS_DIR / "sea_lite.pkl"
        if sea_path.exists():
            try:
                import joblib

                self.models["sea_lite"] = joblib.load(sea_path)
                self.model_status["sea_lite"] = {"loaded": True, "artifact": Path(sea_path).name}
            except Exception as exc:
                description = describe(exc, code=_artifact_load_code(exc))
                log_exception(description, where="runtime.load(sea_lite)", error=exc)
                self.model_status["sea_lite"] = {
                    "loaded": False,
                    "reason": description.public_message,
                    "error_code": description.code,
                    "error_type": description.error_type,
                }
        else:
            self.model_status["sea_lite"] = {
                "loaded": False,
                "reason": "no trained artifact; run scripts/train_models.py",
            }

        boosted_path = MODELS_DIR / "boosted_target_clf.joblib"
        if boosted_path.exists():
            try:
                self.models["boosted_target_clf"] = BoostedTargetClassifier.load(boosted_path)
                self.model_status["boosted_target_clf"] = {"loaded": True, "artifact": Path(boosted_path).name}
            except Exception as exc:
                description = describe(exc, code=_artifact_load_code(exc))
                log_exception(description, where="runtime.load(boosted_target_clf)", error=exc)
                self.model_status["boosted_target_clf"] = {
                    "loaded": False,
                    "reason": description.public_message,
                    "error_code": description.code,
                    "error_type": description.error_type,
                }
        else:
            self.model_status["boosted_target_clf"] = {
                "loaded": False,
                "reason": "no trained artifact; run scripts/train_models.py",
            }

        # Affinity regression: one target, one endpoint. Loaded through its own adapter so the
        # artifact schema lives in one place and the trainer and loader cannot drift.
        aff_path = MODELS_DIR / "drd2_ki_regressor.joblib"
        if aff_path.exists():
            try:
                from ..models.affinity import AffinityRegressor

                self.models["drd2_ki_regressor"] = AffinityRegressor.load(aff_path)
                self.model_status["drd2_ki_regressor"] = {
                    "loaded": True,
                    "artifact": Path(aff_path).name,
                }
            except Exception as exc:
                description = describe(exc, code=_artifact_load_code(exc))
                log_exception(description, where="runtime.load(drd2_ki_regressor)", error=exc)
                self.model_status["drd2_ki_regressor"] = {
                    "loaded": False,
                    "reason": description.public_message,
                    "error_code": description.code,
                    "error_type": description.error_type,
                }
        else:
            self.model_status["drd2_ki_regressor"] = {
                "loaded": False,
                "reason": (
                    "no trained affinity artifact; the regression task is unavailable until one is "
                    "fitted"
                ),
            }

        ens_path = MODELS_DIR / "cns_ensemble.json"
        if ens_path.exists():
            try:
                self.ensemble = EnsembleMetaModel.from_dict(
                    json.loads(ens_path.read_text(encoding="utf-8"))
                )
                self.model_status["cns_ensemble"] = {"loaded": True, "artifact": Path(ens_path).name}
            except Exception as exc:
                description = describe(exc, code=_artifact_load_code(exc))
                log_exception(description, where="runtime.load(cns_ensemble)", error=exc)
                self.model_status["cns_ensemble"] = {
                    "loaded": False,
                    "reason": description.public_message,
                    "error_code": description.code,
                    "error_type": description.error_type,
                }
        else:
            self.model_status["cns_ensemble"] = {
                "loaded": False,
                "reason": "no fitted meta-model; run scripts/train_models.py",
            }

    def ready_internal(self) -> dict[str, Any]:
        """Internal readiness, **including the raw status dict**. Never return this to a client.

        Kept separate from `ready()` so a response can only be built from the projected form.
        The split is the whole point: before this existed, `/api/health` spread `ready()` straight
        into its response, so `model_status` reached the wire unprojected and a poisoned entry
        published an absolute path.
        """
        return {
            "registry_loaded": self.registry is not None,
            "registry_targets": len(self.registry) if self.registry else 0,
            "store_loaded": self.store is not None,
            "store_stats": self.store.stats().to_dict() if self.store else None,
            "models": self.model_status,
            "dataset": {
                "dataset_id": self.dataset_manifest.get("dataset_id"),
                "n_rows": self.dataset_manifest.get("n_rows"),
                "n_targets": self.dataset_manifest.get("n_targets"),
                "n_compounds": self.dataset_manifest.get("n_compounds"),
            }
            if self.dataset_manifest
            else None,
        }

    def ready(self) -> dict[str, Any]:
        """Public readiness. This is the only readiness a transport may return.

        `models` is projected through the single canonical status boundary; every other field is
        a boolean, a count or a dataset identifier produced by this class.
        """
        from . import schemas

        document = self.ready_internal()
        document["models"] = schemas.sanitize_model_status(self.model_status)
        return document


def _artifact_load_code(exc: BaseException) -> str:
    """Classify an exception **raised while loading an artifact**.

    **§10.1 Phase 3.3.4.** The class alone cannot say "artifact incompatible" — a `ValueError` is
    raised by a corrupted file, by a schema mismatch and by arithmetic inside a constructor. This
    call site is the one that knows the answer, so it supplies the category instead of letting the
    generic mapping guess.
    """
    if isinstance(exc, FileNotFoundError):
        return "artifact_missing"
    if isinstance(exc, (PermissionError, IsADirectoryError, EOFError, pickle.UnpicklingError)):
        return "artifact_load_failed"
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "artifact_load_failed"
    if isinstance(exc, (ValueError, KeyError, TypeError, AttributeError)):
        # Decoded, but not the shape this build expects.
        return "artifact_incompatible"
    return "artifact_load_failed"


RUNTIME = Runtime()


def get_runtime() -> Runtime:
    if RUNTIME.registry is None and RUNTIME.store is None:
        RUNTIME.load()
    return RUNTIME

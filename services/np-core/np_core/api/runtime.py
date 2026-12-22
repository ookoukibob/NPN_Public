"""Runtime state: registry, store, models — loaded once, shared across requests.

Loading is lazy and explicit. The service starts with the registry and the
evidence store; models are loaded from disk only if their artifacts exist, and a
missing artifact is *reported* through `/api/models` rather than crashing or being
silently absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..store.sqlite_store import EvidenceStore
from ..targets.registry import TargetRegistry

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data"
REGISTRY_PATH = DATA / "targets" / "cns_targets.json"
DB_PATH = DATA / "np_core.sqlite"
MODELS_DIR = DATA / "models"
DATASETS_DIR = DATA / "datasets"


@dataclass
class Runtime:
    registry: TargetRegistry | None = None
    store: EvidenceStore | None = None
    models: dict[str, Any] = field(default_factory=dict)
    model_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    dataset_manifest: dict[str, Any] | None = None
    ensemble: Any = None

    def load(self) -> "Runtime":
        if REGISTRY_PATH.exists():
            self.registry = TargetRegistry.load(REGISTRY_PATH)
        self.store = EvidenceStore(DB_PATH)
        self._load_models()
        self._load_dataset_manifest()
        return self

    def _load_dataset_manifest(self) -> None:
        candidates = sorted(DATASETS_DIR.glob("*.manifest.json"))
        if candidates:
            self.dataset_manifest = json.loads(candidates[-1].read_text(encoding="utf-8"))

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
                self.model_status["sea_lite"] = {"loaded": True, "path": str(sea_path)}
            except Exception as exc:
                self.model_status["sea_lite"] = {"loaded": False, "reason": str(exc)}
        else:
            self.model_status["sea_lite"] = {
                "loaded": False,
                "reason": "no trained artifact; run scripts/train_models.py",
            }

        boosted_path = MODELS_DIR / "boosted_target_clf.joblib"
        if boosted_path.exists():
            try:
                self.models["boosted_target_clf"] = BoostedTargetClassifier.load(boosted_path)
                self.model_status["boosted_target_clf"] = {"loaded": True, "path": str(boosted_path)}
            except Exception as exc:
                self.model_status["boosted_target_clf"] = {"loaded": False, "reason": str(exc)}
        else:
            self.model_status["boosted_target_clf"] = {
                "loaded": False,
                "reason": "no trained artifact; run scripts/train_models.py",
            }

        ens_path = MODELS_DIR / "cns_ensemble.json"
        if ens_path.exists():
            try:
                self.ensemble = EnsembleMetaModel.from_dict(
                    json.loads(ens_path.read_text(encoding="utf-8"))
                )
                self.model_status["cns_ensemble"] = {"loaded": True, "path": str(ens_path)}
            except Exception as exc:
                self.model_status["cns_ensemble"] = {"loaded": False, "reason": str(exc)}
        else:
            self.model_status["cns_ensemble"] = {
                "loaded": False,
                "reason": "no fitted meta-model; run scripts/train_models.py",
            }

    def ready(self) -> dict[str, Any]:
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


RUNTIME = Runtime()


def get_runtime() -> Runtime:
    if RUNTIME.registry is None and RUNTIME.store is None:
        RUNTIME.load()
    return RUNTIME

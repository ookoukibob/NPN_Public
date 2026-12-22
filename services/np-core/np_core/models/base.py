"""Model adapter contract.

Why an explicit contract
------------------------
Every predictor in this platform — a fingerprint similarity ensemble, a gradient
boosting model, a GNN, a future docking adapter — must answer the same questions
in the same shape, or the ensemble cannot reason about disagreement:

    what task do you solve?
    what are your declared inputs and their versions?
    what is your output, in what units, on what scale?
    how uncertain are you, and by which mechanism?
    is this molecule inside your applicability domain?

A model that cannot answer one of these must return `None` for it, not a
fabricated value. `None` propagates all the way to the UI.

Model identity
--------------
`model_id` + `version` uniquely identify a fitted artifact. `version` changes
whenever the artifact, its training data, or its feature definition changes; the
registry records the SHA-256 of the artifact so a report can prove which model
produced a number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Task = Literal[
    "target_classification",     # compound acts on target: yes/no
    "affinity_regression",       # pChEMBL-scale regression
    "functional_classification", # mechanism class, given functional assay data
    "transport_activity",        # substrate / inhibitor / releaser
]


@dataclass(frozen=True)
class ModelCard:
    """Declared metadata for one model version. Shown in every report."""

    model_id: str
    version: str
    task: Task
    display_name: str
    family: str | None
    #: Short statement of what the model actually computes.
    computes: str
    #: What it does NOT compute — the honest boundary.
    does_not_compute: str
    feature_set_version: str
    training_dataset_id: str | None
    training_n_rows: int | None
    training_n_targets: int | None
    calibration_method: str | None
    uncertainty_method: str | None
    applicability_method: str | None
    hardware: str
    dependencies: tuple[str, ...]
    license: str
    citation: str | None
    known_limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "task": self.task,
            "display_name": self.display_name,
            "family": self.family,
            "computes": self.computes,
            "does_not_compute": self.does_not_compute,
            "feature_set_version": self.feature_set_version,
            "training_dataset_id": self.training_dataset_id,
            "training_n_rows": self.training_n_rows,
            "training_n_targets": self.training_n_targets,
            "calibration_method": self.calibration_method,
            "uncertainty_method": self.uncertainty_method,
            "applicability_method": self.applicability_method,
            "hardware": self.hardware,
            "dependencies": list(self.dependencies),
            "license": self.license,
            "citation": self.citation,
            "known_limitations": list(self.known_limitations),
        }


@dataclass
class Prediction:
    """One model's answer for one (compound, target) pair.

    ``available`` is not decoration. A model that was never fitted for a target has
    *nothing to say* about it — that is a different fact from "it says the score is 0.0",
    and conflating the two renders absence as a number. Before this field existed, an
    uncovered target returned `score=0.0` with `in_domain=False`, the UI rendered
    "0.00 probability", and the ensemble combined those zeros into a confident-looking
    0.047. The invariant "absence is meaningful" was being violated by the type itself.
    """

    model_id: str
    model_version: str
    target_id: str
    #: The model's score. **`None` means the model has no score for this target** — either
    #: because it was never fitted for it (`available=False`) or because the computation
    #: produced nothing. It is never a placeholder 0.0: a zero is a prediction, and a
    #: missing prediction is not a prediction of zero.
    score: float | None
    #: How the score should be read. A probability is only called a probability when a
    #: calibration step produced it.
    score_kind: Literal["probability", "regression", "rank", "z_score", "p_value", "raw"]
    #: A per-prediction uncertainty. **`None` unless a single component has been shown to
    #: relate to genuinely held-out error.** Not a container for "some numbers we computed":
    #: a value here is a claim about this compound's error, and an unvalidated claim is worse
    #: than an absent one, because it renders as a precision the model does not have.
    uncertainty: float | None = None
    #: Names the mechanism behind `uncertainty`. `None` whenever `uncertainty` is `None` — a
    #: kind without a value asserts a mechanism that produced nothing.
    uncertainty_kind: str | None = None
    #: The separate quantities that *were* computed, each named for what it measures.
    #: They are deliberately **not** combined: adding an empirical residual spread to a
    #: sample-size adequacy heuristic in quadrature asserts that they share a scale and a
    #: meaning, which has to be demonstrated rather than assumed. Keys are mechanism names;
    #: values are that mechanism's number.
    uncertainty_components: dict[str, float] = field(default_factory=dict)
    #: Why `uncertainty` is or is not reported, in words a reviewer can act on.
    uncertainty_note: str | None = None
    in_domain: bool | None = None
    domain_detail: dict[str, Any] = field(default_factory=dict)
    notes: str | None = None
    #: False when the model has no coverage for this target. `score` is then meaningless
    #: and must not be read, rendered, stored as a value, or fed to an ensemble.
    available: bool = True
    #: Free-form but always structured per-prediction diagnostics (nearest neighbours,
    #: feature attributions, …).
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Enforce the invariant that a *kind* never travels without a *value*.

        ``uncertainty_kind="isotonic_residual_sd+1/sqrt(n_positives)"`` with
        ``uncertainty=None`` reads as "the mechanism ran and produced nothing", which is a
        different claim from "no validated uncertainty is reported". The second is the true
        one whenever the value is absent, so the kind is dropped rather than left dangling.
        """
        if self.uncertainty is None and self.uncertainty_kind is not None:
            self.uncertainty_kind = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "target_id": self.target_id,
            "score": self.score,
            "score_kind": self.score_kind if self.score is not None else None,
            "uncertainty": self.uncertainty,
            "uncertainty_kind": self.uncertainty_kind,
            "uncertainty_components": dict(self.uncertainty_components),
            "uncertainty_note": self.uncertainty_note,
            "in_domain": self.in_domain,
            "domain_detail": dict(self.domain_detail),
            "notes": self.notes,
            "available": self.available and self.score is not None,
            "diagnostics": dict(self.diagnostics),
        }


class ModelAdapter(ABC):
    """Base class every predictor implements."""

    card: ModelCard

    @abstractmethod
    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        """Score one compound against the requested targets."""

    def predict_batch(
        self, smiles_list: list[str], target_ids: list[str]
    ) -> list[list[Prediction]]:
        """Default: loop. Vectorised subclasses override."""
        return [self.predict(s, target_ids) for s in smiles_list]

    def supported_targets(self) -> list[str]:
        """Targets the model was trained on. Empty means 'any target, by design'."""
        return []

    def is_available(self) -> tuple[bool, str]:
        """Whether the adapter can run here (weights present, deps importable)."""
        return True, ""

    def describe(self) -> dict[str, Any]:
        available, reason = self.is_available()
        return {
            "card": self.card.to_dict(),
            "available": available,
            "unavailable_reason": reason or None,
            "supported_targets": self.supported_targets(),
        }


class UnavailableAdapter(ModelAdapter):
    """A declared, documented model that is not integrated.

    This class exists so that "deferred" is a first-class, inspectable state
    rather than a silent gap. The card explains exactly why it is not running and
    what would be required — no claim of integration is ever implied.
    """

    def __init__(self, card: ModelCard, reason: str, requirement: str):
        self.card = card
        self._reason = reason
        self._requirement = requirement

    def is_available(self) -> tuple[bool, str]:
        return False, self._reason

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        raise RuntimeError(f"{self.card.model_id} is not available: {self._reason}")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d["unavailable_requirement"] = self._requirement
        return d


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()

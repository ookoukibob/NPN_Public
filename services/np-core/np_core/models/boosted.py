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
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..chem.descriptors import DESCRIPTOR_NAMES, DESCRIPTOR_SET_VERSION, compute_descriptors
from ..chem.standardize import standardize
from .base import ModelAdapter, ModelCard, Prediction
from .scientific_validity import TARGET_LABEL_INTEGRITY_LIMITATION

#: The event the boosted probability refers to. It is deliberately not "P(active)": the
#: training negatives are constructed, so the denominator is the construction, not the world.
CALIBRATION_EVENT = (
    "compound looks like an active for this target, CONDITIONAL ON the property-matched "
    "synthetic-negative construction used in training. This is NOT an unconditional "
    "probability of pharmacological activity: the negatives were never observed as inactive, "
    "they were drawn to match the positives' property envelope. Change the construction and "
    "the probability changes without any new measurement."
)

CALIBRATION_PARTITION_UNKNOWN = "not recorded in artifact"

CALIBRATION_STATUS_FITTED_ONLY = "fitted_only"
CALIBRATION_STATUS_VALIDATED = "validated"
CALIBRATION_STATUS_NOT_APPLICABLE = "not_applicable"

CALIBRATION_METHOD_UNKNOWN = "not recorded in artifact"

#: Why no composite uncertainty is served. Attached to every prediction so the absence of a
#: number is explained rather than left to be read as "this model has no uncertainty".
UNCERTAINTY_NOTE = (
    "no validated per-prediction uncertainty is reported. Two separate quantities are "
    "measured per target and exposed in `uncertainty_components`: "
    "`isotonic_residual_sd` (empirical residual spread of the calibrated probability, "
    "computed by resubstitution on the pair set — it describes fit, not this compound's "
    "error) and `label_count_adequacy` (1/sqrt(n_positives), a sample-size heuristic that is "
    "constant for every compound scored against a given target). They measure different "
    "things on different scales and are NOT combined: a quadrature sum of the two would "
    "assert a shared meaning that has never been demonstrated. Neither component has been "
    "shown to correlate with genuinely held-out error for an individual compound, so "
    "`uncertainty` stays None. It becomes a number only when a single component's "
    "relationship with held-out error has been measured."
)


@dataclass
class TargetModel:
    target_id: str
    booster: Any                     # sklearn estimator
    n_positives: int
    n_negatives: int
    calibrator: Any | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    train_smiles: list[str] = field(default_factory=list)
    # -- calibration provenance (interface contract §6) --------------------
    # These are **read from the artifact at serve time**. They exist because "a calibrator
    # object is attached" and "the probabilities are calibrated for the data you are about
    # to score" are different claims, and only the first one was ever checked.
    #
    #: Whether a calibrator was fitted at all. False means the served score is a raw booster
    #: output wearing a probability's clothes.
    calibrator_fitted: bool = False
    #: The event the probability refers to. For this model it is *not* "this compound is
    #: pharmacologically active"; it is activity **conditional on the synthetic-negative
    #: construction used in training**.
    calibration_event: str = CALIBRATION_EVENT
    #: The data partition the calibrator was fitted on.
    calibration_partition: str = CALIBRATION_PARTITION_UNKNOWN
    #: "fitted_only" | "validated" | "not_applicable". A calibrator that was fitted and then
    #: scored on the same rows it was fitted to is `fitted_only`: the near-zero ECE that
    #: comes out of that is a property of isotonic regression, not evidence of calibration.
    calibration_validation_status: str = CALIBRATION_STATUS_FITTED_ONLY
    #: Which dataset the calibration numbers came from, when it can be established.
    calibration_dataset_id: str | None = None
    #: The calibration method, as fitted (not as the card describes it).
    calibration_method: str = CALIBRATION_METHOD_UNKNOWN

    def __post_init__(self) -> None:
        """Fill the calibration provenance for artifacts that predate it.

        Older pickles carry only ``calibrator`` and ``metrics``. Their instance ``__dict__``
        has no key for the new fields, so attribute access would fall through to the class
        default — which is why the defaults above are the *honest* values rather than
        convenient ones. This method additionally infers what the artifact itself proves:

        * a fitted calibrator + a resubstitution residual partition ⇒ ``fitted_only``;
        * no calibrator ⇒ ``not_applicable``, with the reason stated.

        It never infers ``"validated"``. Nothing in the artifact supports that word.
        """
        if self.calibrator is not None and not self.calibrator_fitted:
            self.calibrator_fitted = True

        if not self.calibrator_fitted:
            self.calibration_validation_status = CALIBRATION_STATUS_NOT_APPLICABLE
            self.calibration_method = "none (no calibrator fitted for this target)"
            if self.calibration_partition == CALIBRATION_PARTITION_UNKNOWN:
                self.calibration_partition = "none (no calibrator fitted for this target)"
            return

        metrics = self.metrics or {}
        if self.calibration_method == CALIBRATION_METHOD_UNKNOWN:
            # IsotonicRegression is what `scripts/train_models.py` fits. The artifact does
            # not record the method name, so it is derived from the object present.
            self.calibration_method = (
                "isotonic"
                if type(self.calibrator).__name__ == "IsotonicRegression"
                else f"unknown ({type(self.calibrator).__name__})"
            )

        if self.calibration_partition == CALIBRATION_PARTITION_UNKNOWN:
            residual_partition = metrics.get("calibration_residual_partition")
            n_valid = metrics.get("n_valid")
            if isinstance(residual_partition, str) and residual_partition:
                self.calibration_partition = residual_partition
            elif n_valid:
                self.calibration_partition = f"validation split (n_valid={n_valid})"

        # The metrics that ship in the artifact (`ece_calibrated`, `brier_calibrated`,
        # `roc_auc_calibrated`) were computed on the rows the isotonic was fitted to. The
        # artifact says so itself in `calibration_residual_partition`. Anything derived from
        # that partition cannot upgrade the status to "validated".
        self.calibration_validation_status = self._derive_validation_status()

    def _derive_validation_status(self) -> str:
        """Read the status off the artifact's own recorded partition.

        A ``"validated"`` status requires a partition that is *disjoint* from the fitting
        rows **and** an explicit validation record. Neither is present in any shipped
        artifact, so the only reachable statuses here are ``fitted_only`` and
        ``not_applicable``. The branch for ``validated`` is written out so that adding real
        held-out evidence later is a data change, not a code change — and so that the
        condition is inspectable rather than implicit.
        """
        if self.calibrator is None:
            return CALIBRATION_STATUS_NOT_APPLICABLE
        partition = (self.calibration_partition or "").lower()
        if "resubstitution" in partition:
            return CALIBRATION_STATUS_FITTED_ONLY
        explicit = (self.metrics or {}).get("calibration_validation_status")
        if explicit in (CALIBRATION_STATUS_VALIDATED, CALIBRATION_STATUS_FITTED_ONLY):
            return explicit
        # No positive evidence of held-out validation. Absence is not validation.
        return CALIBRATION_STATUS_FITTED_ONLY

    def calibration_metadata(self) -> dict[str, Any]:
        """The calibration provenance block, as served."""
        return {
            "calibrator_fitted": self.calibrator_fitted,
            "calibration_event": self.calibration_event,
            "calibration_partition": self.calibration_partition,
            "calibration_validation_status": self.calibration_validation_status,
            "calibration_dataset_id": self.calibration_dataset_id,
            "calibration_method": self.calibration_method,
        }

    def served_metrics(self) -> dict[str, Any]:
        """The artifact's metrics, with resubstitution-derived ones marked unmeasurable.

        **`ece_calibrated` is identically zero by construction and must not be served as
        calibration evidence.** `scripts/train_models.py` fits `IsotonicRegression` on
        `(raw, y_va)` and then computes ECE on the *same* `y_va`; isotonic's step heights are
        the observed rate within each block, so any bin containing whole blocks contributes
        exactly zero. Measured: a useless score against random labels yields
        `ece_calibrated ≈ 1e-16`, and all 40 shipped targets report `<= 1.02e-16` while
        `ece_raw` has median 0.123.

        Serving that number invites a reader to conclude "perfectly calibrated for all 40
        targets". The value is replaced by `None` with the reason attached, rather than
        deleted, so the artifact remains auditable and the defect is visible.
        """
        metrics = dict(self.metrics or {})
        out = dict(metrics)
        resubstitution_keys = {
            "ece_calibrated": (
                "structurally zero: the isotonic was fitted and scored on the same rows, so "
                "this number cannot be optimistic or pessimistic — it is not a measurement"
            ),
            "roc_auc_calibrated": (
                "computed on the calibrator's fitting rows; a resubstitution value"
            ),
            "brier_calibrated": (
                "computed on the calibrator's fitting rows; a resubstitution value"
            ),
        }
        for key, reason in resubstitution_keys.items():
            if key in metrics:
                out[key] = None
                out[f"{key}_withheld"] = {
                    "value": metrics[key],
                    "status": "NOT A MEASUREMENT — resubstitution on the fitting rows",
                    "reason": reason,
                }
        return out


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
        calibration_method=(
            "isotonic, fitted per target on a validation split and then scored on those same "
            "rows (resubstitution). Status: fitted_only — NOT validated for new compounds. "
            "The near-zero ece_calibrated this produces is a property of isotonic "
            "interpolation, not evidence of calibration."
        ),
        uncertainty_method=(
            "NONE SERVED. No validated per-prediction uncertainty exists for this model. Two "
            "unrelated target-level quantities are exposed separately in "
            "`Prediction.uncertainty_components`: isotonic_residual_sd (empirical, "
            "resubstitution) and label_count_adequacy (1/sqrt(n_positives), a sample-size "
            "heuristic). They are NOT combined and neither has been shown to track held-out "
            "error per compound."
        ),
        applicability_method=(
            "multi-axis: max Tanimoto to training ligands, Murcko scaffold novelty, "
            "descriptor z-score, per-target positive count. Thresholds measured on the "
            "training distribution and reported with the error rate they buy — see "
            "docs/validation/model-reliability-and-applicability.md"
        ),
        hardware="cpu",
        dependencies=("rdkit", "numpy", "scikit-learn"),
        license="PolyForm-Noncommercial-1.0.0 (this implementation)",
        citation="Implementation original; gradient boosting via scikit-learn",
        known_limitations=(
            "negatives are constructed, not observed: the probability depends on that construction",
            "targets with <20 positives are skipped rather than fitted to noise",
            "fingerprint-based: no 3D or conformational information",
            TARGET_LABEL_INTEGRITY_LIMITATION,
        ),
    )

    def __init__(
        self,
        models: dict[str, TargetModel],
        *,
        min_positives: int = 20,
        domain: Any = None,
    ):
        self.models = models
        self.min_positives = min_positives
        #: An `ApplicabilityDomain`, or None when one was not built. `None` is reported as
        #: "not determined" in the prediction, never as "in domain".
        self.domain = domain
        #: Set by `load()`; the artifact's own calibration block when one was written.
        self.artifact_calibration_metadata: dict[str, Any] | None = None
        self.artifact_path: str | None = None
        #: The card **as stored inside the artifact**. It is often stale: the shipped
        #: artifact's card still claims "calibrated probability plus ensemble spread across
        #: seeds", a capability that was never implemented and is not served. Kept so
        #: `describe()` can show the claim next to what actually runs.
        self.artifact_card: dict[str, Any] | None = None

    def supported_targets(self) -> list[str]:
        return sorted(self.models)

    def describe(self) -> dict[str, Any]:
        """Report what the artifact *is*, and let it overrule what the card *claims*.

        The card is a static declaration shipped inside the class. It said
        ``calibration_method="isotonic (per target, fitted on validation)"``, which reads as
        a validation claim the artifact does not support, and it described an
        ``uncertainty_method`` that is no longer served at all. ``describe()`` therefore
        emits the card **and** a ``served`` block read from the loaded models, with an
        explicit ``card_vs_artifact`` list wherever the two disagree. A caller that reads
        only the card gets the stale claim; a caller that reads ``served`` gets the truth,
        and the disagreement is visible rather than silent.
        """
        info = super().describe()
        report = self.calibration_report()
        card = info["card"]

        n_targets = len(self.models)
        n_with_calibrator = sum(1 for tm in self.models.values() if tm.calibrator is not None)
        statuses = report["status_counts"]

        # Compare the card's claims against the served values, rather than string-matching
        # the wording of a particular past version. A card that claims validation while the
        # artifact reports `fitted_only` is a discrepancy no matter how it is phrased.
        discrepancies: list[dict[str, Any]] = []
        card_calibration = (card.get("calibration_method") or "").lower()
        claims_validation = "validated" in card_calibration or (
            "fitted on validation" in card_calibration
            and "not validated" not in card_calibration
        )
        if claims_validation and report["aggregate_status"] != CALIBRATION_STATUS_VALIDATED:
            discrepancies.append(
                {
                    "field": "calibration_method",
                    "card_says": card["calibration_method"],
                    "artifact_shows": (
                        f"status={report['aggregate_status']}: "
                        f"{n_with_calibrator}/{n_targets} targets have a fitted calibrator, "
                        f"{statuses.get(CALIBRATION_STATUS_VALIDATED, 0)}/{n_targets} have "
                        "held-out validation. The metrics in the artifact are resubstitution."
                    ),
                }
            )
        if "quadrature" in (card.get("uncertainty_method") or "").lower():
            discrepancies.append(
                {
                    "field": "uncertainty_method",
                    "card_says": card["uncertainty_method"],
                    "artifact_shows": "no composite is served; see uncertainty_note",
                }
            )

        # The card stored *inside* the artifact can differ from the card in this class
        # definition. Where it does, the artifact's is the one that produced the scores and
        # the one a reviewer reading the file will see, so it is reported verbatim.
        stored_card = self.artifact_card or {}
        stale_claims: list[dict[str, Any]] = []
        for field in ("uncertainty_method", "calibration_method", "applicability_method"):
            stored = stored_card.get(field)
            current = card.get(field)
            if stored is not None and current is not None and stored != current:
                stale_claims.append(
                    {
                        "field": field,
                        "stored_in_artifact": stored,
                        "current_class_card": current,
                        "note": (
                            "the artifact's stored card is what ships with the fitted model; "
                            "it was not rewritten, because rewriting it would erase the "
                            "evidence of what was claimed when the model was trained"
                        ),
                    }
                )

        info["served"] = {
            # Basename only. The absolute path was published on `/api/models` under
            # `served.artifact_path`, disclosing the host's directory layout, the repository
            # checkout location and the username in one string. An operator needs to know *which*
            # artifact is served, not where the checkout lives; the full path stays in the
            # sqlite `model_version` row for internal diagnostics.
            "artifact": Path(self.artifact_path).name if self.artifact_path else None,
            "n_target_models": n_targets,
            "calibration": report,
            "uncertainty": {
                "uncertainty": None,
                "uncertainty_kind": None,
                "served_components": ["isotonic_residual_sd", "label_count_adequacy"],
                "note": UNCERTAINTY_NOTE,
                "reason_not_served": (
                    "no component has been shown to relate to genuinely held-out error for "
                    "an individual compound. Both components are functions of the target "
                    "only, so neither can vary across compounds scored against one target."
                ),
            },
            "card_vs_artifact": discrepancies,
            "stale_claims_in_stored_card": stale_claims,
            "status_counts": statuses,
        }
        return info

    def _uncertainty_for(self, tm: "TargetModel", proba: float) -> dict[str, float]:
        """The separate per-target quantities that exist, named for what they measure.

        What was here before
        --------------------
        ``sqrt(isotonic_residual_sd**2 + (1/sqrt(n_positives))**2)``, returned as
        ``Prediction.uncertainty``. Three things were wrong with that:

        1. **The two addends are not the same quantity.** One is an empirical residual
           spread in probability units; the other is a sample-size adequacy heuristic with
           no probability scale at all. Adding them in quadrature asserts that they share a
           scale *and* that their errors are independent — neither has been shown.
        2. **The result is identical for every compound scored against a target.** It is a
           function of ``(target, n_positives)`` only. Measured on the shipped artifact:
           four structurally unrelated molecules score 0.0, 1.0, 0.43 and 1.0 and all four
           report ``uncertainty=0.25456562602109845``. A per-compound field that does not
           vary per compound is not a per-compound estimate.
        3. **A single model has no epistemic uncertainty to report.** ``uncertainty`` is
           read by callers as "how much should I trust *this* number"; a target-level
           constant answers a different question and cannot be substituted for it.

        So this now returns only the components. Deciding whether any of them may become
        ``Prediction.uncertainty`` is a separate, evidence-bearing step that has not
        happened — see ``_UNVALIDATED_COMPONENTS``.
        """
        components: dict[str, float] = {}
        residual = tm.metrics.get("calibration_residual_sd") if tm.metrics else None
        if residual is not None and np.isfinite(residual):
            components["isotonic_residual_sd"] = float(residual)
        if tm.n_positives:
            components["label_count_adequacy"] = 1.0 / math.sqrt(tm.n_positives)
        return components

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        structure = standardize(smiles, compute_tautomer=False)
        X = _features([structure.canonical_smiles])
        mol = None
        if self.domain is not None:
            from rdkit import Chem, RDLogger

            RDLogger.DisableLog("rdApp.*")
            mol = Chem.MolFromSmiles(structure.canonical_smiles)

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
                        in_domain=None,  # no model exists here, so no domain claim is made
                        available=False,
                        domain_detail={"reason": "target not covered (insufficient labelled data)"},
                        notes=(
                            "no model is fitted for this target. This is a coverage gap, not "
                            "a prediction of inactivity: the model was trained on a subset of "
                            "the target space, and this target was not in it"
                        ),
                        uncertainty_note=(
                            "no uncertainty is reported because there is no fitted model to "
                            "be uncertain about; `None` here is a coverage statement, not a "
                            "confidence interval"
                        ),
                    )
                )
                continue
            proba = float(tm.booster.predict_proba(X)[0, 1])
            if tm.calibrator is not None:
                proba = float(tm.calibrator.predict([proba])[0])

            verdict = None
            if self.domain is not None and mol is not None:
                signals = self.domain.signals_for(
                    mol, tid, n_positives=tm.n_positives, n_negatives=tm.n_negatives
                )
                verdict = self.domain.judge(signals)

            uncertainty_components = self._uncertainty_for(tm, proba)

            domain_detail: dict[str, Any] = {
                "n_positives": tm.n_positives,
                "n_negatives": tm.n_negatives,
                "calibrated": tm.calibrator is not None,
                "validation_metrics": tm.served_metrics(),
                # Served from the artifact's own fields, not from the card's claims.
                "calibration": tm.calibration_metadata(),
                # The composite that used to be served, kept as a number in diagnostics only
                # so an audit can see what the old code produced without any caller reading
                # it as an uncertainty. Labelled for what it is.
                "withheld_composite_uncertainty": {
                    "value": float(
                        math.sqrt(sum(v * v for v in uncertainty_components.values()))
                    )
                    if uncertainty_components
                    else None,
                    "status": (
                        "NOT REPORTED as uncertainty: a quadrature sum of an empirical "
                        "residual SD and a sample-size heuristic. Kept for audit only."
                    ),
                },
            }
            if verdict is not None:
                domain_detail.update(verdict.to_dict())

            preds.append(
                Prediction(
                    model_id=self.card.model_id,
                    model_version=self.card.version,
                    target_id=tid,
                    score=proba,
                    score_kind="probability",
                    # Deliberately None: no single component has been shown to relate to
                    # genuinely held-out error for an individual compound.
                    uncertainty=None,
                    uncertainty_kind=None,
                    uncertainty_components=uncertainty_components,
                    uncertainty_note=UNCERTAINTY_NOTE,
                    in_domain=verdict.in_domain if verdict is not None else None,
                    domain_detail=domain_detail,
                    notes=(
                        "probability is conditional on synthetic negatives; it is not a "
                        "measured activity rate. Calibration status: "
                        f"{tm.calibration_validation_status}"
                    ),
                )
            )
        return preds

    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self.models,
                "card": self.card.to_dict(),
                "domain": self.domain,
                # Written alongside the models so a future loader does not have to infer the
                # calibration provenance from the objects. Never read back as a substitute
                # for the per-target values, which are authoritative.
                "calibration_metadata": {
                    "event": CALIBRATION_EVENT,
                    "schema_version": 1,
                    "per_target": {
                        tid: tm.calibration_metadata() for tid, tm in self.models.items()
                    },
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BoostedTargetClassifier":
        """Load an artifact, accepting both the current and the earlier payload shape.

        The artifact written before Phase 3 has no ``domain`` key. Refusing to load it would
        force a retrain to add an optional field, so the key is treated as optional — but the
        absence is *reported* rather than hidden: without it the adapter returns
        ``in_domain=None``, which the abstention policy treats as "not determined" rather
        than as "fine".

        Calibration provenance is backfilled per target by ``TargetModel.__post_init__``.
        A pickle restores the instance ``__dict__`` *without* re-running ``__init__``, so
        without that backfill an old artifact's ``TargetModel`` objects would answer
        attribute reads from the class defaults and every calibration field would be
        silently absent. The status those defaults produce is ``fitted_only`` — never
        ``validated``, because nothing in an old artifact supports that word.
        """
        import joblib

        payload = joblib.load(path)
        if not isinstance(payload, dict) or "models" not in payload:
            raise ValueError(
                f"{path} is not a BoostedTargetClassifier artifact: expected a dict with a "
                f"'models' key, got {type(payload).__name__}"
            )
        models = payload["models"]
        # Old pickles instantiate `TargetModel` without calling `__init__`, so the derived
        # fields have to be brought up to date explicitly. This is idempotent.
        for tm in models.values():
            if hasattr(tm, "__post_init__"):
                tm.__post_init__()
        adapter = cls(models, domain=payload.get("domain"))
        adapter.artifact_calibration_metadata = payload.get("calibration_metadata")
        adapter.artifact_card = payload.get("card")
        adapter.artifact_path = str(path)
        return adapter

    def calibration_report(self) -> dict[str, Any]:
        """Calibration provenance for every fitted target, from the artifact.

        Deliberately **not** a summary. A single "the model is calibrated" sentence is the
        claim this method exists to prevent: the artifact's own per-target records show a
        ``calibration_partition`` of resubstitution, so the only honest aggregate is a count
        of statuses with the per-target rows available for inspection.
        """
        per_target = {tid: tm.calibration_metadata() for tid, tm in self.models.items()}
        statuses: dict[str, int] = {}
        for meta in per_target.values():
            status = meta["calibration_validation_status"]
            statuses[status] = statuses.get(status, 0) + 1
        return {
            "calibration_event": CALIBRATION_EVENT,
            "per_target": per_target,
            "status_counts": statuses,
            "aggregate_status": (
                CALIBRATION_STATUS_VALIDATED
                if statuses.get(CALIBRATION_STATUS_VALIDATED) == len(per_target)
                and per_target
                else (
                    CALIBRATION_STATUS_FITTED_ONLY
                    if statuses.get(CALIBRATION_STATUS_FITTED_ONLY)
                    else CALIBRATION_STATUS_NOT_APPLICABLE
                )
            ),
            "note": (
                "`fitted_only` means the calibrator was fitted and then scored on the same "
                "rows. The near-zero `ece_calibrated` in `metrics` is a consequence of "
                "isotonic regression being able to interpolate its own training points; it is "
                "not evidence that these probabilities are calibrated for new compounds. "
                "`calibration_slope` < 0.8 for 31 of 40 targets in "
                "docs/validation/calibration-analysis.md, measured on that same "
                "resubstitution partition, which is the closest thing to a warning this "
                "artifact contains."
            ),
        }


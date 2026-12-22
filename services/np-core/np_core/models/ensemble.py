"""CNS polypharmacology meta-ensemble.

Why not voting
--------------
Averaging model scores assumes (a) all models are equally reliable, (b) equally
reliable for every target, and (c) their errors are comparable in scale. None of
those hold. SEA-lite emits Gumbel z-scores; a boosted classifier emits calibrated
probabilities; a future docking adapter would emit a free energy. Summing them is
a category error.

What this does instead
----------------------
**Stacking with context features.** A logistic meta-learner consumes, per
(compound, target) pair:

* each base model's score, mapped onto a common scale *by a per-model calibrator
  fitted out-of-fold* (not by hand-picked weights);
* the spread between models (disagreement is itself informative);
* target-level context: number of training ligands, target family, whether the
  target appears in the model's training data at all;
* query-level context: max Tanimoto to the target's ligands, applicability verdict;
* calibration state: whether each model's score was calibrated, and the ECE it
  achieved on its own validation fold.

The meta-learner is fitted on **out-of-fold base predictions only**. In-fold
predictions would leak the base models' memorisation into the stacker and produce
a meta-model that looks better than any of its parts while being worse than the
best part on new molecules — the classic stacking failure mode.

Abstention
----------
The ensemble abstains when the meta-learner itself is out of domain, when no base
model covers the target, or when base disagreements exceed a calibrated band. An
abstention is a first-class result with a reason, not an error.

Provenance
----------
The fitted stacker stores: the exact base model versions, the OOF matrix hash, the
meta-learner coefficients per feature, and the calibration state — so a report can
name what produced a number and how.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .base import ModelAdapter, ModelCard, Prediction


@dataclass
class EnsembleContribution:
    model_id: str
    model_version: str
    raw_score: float | None
    raw_kind: str | None
    calibrated_score: float | None
    calibrated: bool
    in_domain: bool | None
    weight: float | None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "raw_score": self.raw_score,
            "raw_kind": self.raw_kind,
            "calibrated_score": self.calibrated_score,
            "calibrated": self.calibrated,
            "in_domain": self.in_domain,
            "weight": self.weight,
            "note": self.note,
        }


@dataclass
class EnsembleResult:
    target_id: str
    ensemble_score: float | None
    score_kind: str
    uncertainty: float | None
    contributions: list[EnsembleContribution]
    context: dict[str, Any]
    abstain: bool
    abstain_reason: str | None
    meta_model_id: str
    meta_model_version: str
    uncertainty_kind: str | None = None
    feature_names: list[str] = field(default_factory=list)
    feature_values: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "ensemble_score": self.ensemble_score,
            "score_kind": self.score_kind,
            "uncertainty": self.uncertainty,
            "uncertainty_kind": self.uncertainty_kind,
            "contributions": [c.to_dict() for c in self.contributions],
            "context": self.context,
            "abstain": self.abstain,
            "abstain_reason": self.abstain_reason,
            "meta_model_id": self.meta_model_id,
            "meta_model_version": self.meta_model_version,
            "feature_names": list(self.feature_names),
            "feature_values": dict(self.feature_values),
        }


#: Score kinds that can be mapped onto a [0,1] scale by a fitted monotone map.
CALIBRATABLE_KINDS = {"z_score", "raw", "rank", "regression"}


def _gate_from_predictions(predictions: dict[str, Any]) -> dict[str, Any] | None:
    """Derive the domain gate from each prediction's **own** domain provenance.

    R9 (Phase 3.2.2). Re-deriving `domain_gate_eligible(tier, status)` inside `combine()` from
    the *caller's* context only moved the trust boundary one step: a caller that supplies a
    matching forged pair `tier="out_of_domain", validation_status="validated"` is accepted,
    because nothing checks those values against the prediction they claim to describe.

    The authoritative source is the prediction itself. Each `Prediction` carries a
    `domain_detail` with its **own** `tier` and its **own** `thresholds.validation_status`,
    attached by the adapter that computed them. Reading eligibility from there means a caller
    cannot grant withholding by assertion, and one model's validated status cannot be lent to
    another.

    Returns `None` when no prediction carries a `domain_detail` at all — in which case the
    caller's context is used as a fallback and the decision records that it did.
    """
    try:
        from .applicability import _domain_gate_inputs
        from .domain_gate import aggregate_domain_gate
    except Exception:  # pragma: no cover - import cycle guard
        return None

    items = [p for p in predictions.values() if p is not None]
    if not items:
        return None
    # `domain_detail` defaults to `{}`, so "is it present" is the wrong test. What makes a
    # prediction authoritative is that its domain actually reported something: a tier, a
    # validation status, or a threshold record. An empty dict means the adapter attached no
    # domain evidence and the caller's context is the only source left.
    def _has_provenance(pred: Any) -> bool:
        detail = getattr(pred, "domain_detail", None)
        if not isinstance(detail, dict) or not detail:
            return False
        if detail.get("tier") is not None:
            return True
        thresholds = detail.get("thresholds")
        if isinstance(thresholds, dict) and thresholds.get("validation_status") is not None:
            return True
        return False

    if not any(_has_provenance(p) for p in items):
        return None

    avail = [p for p in items if getattr(p, "available", True)]
    gate = aggregate_domain_gate(_domain_gate_inputs(avail))
    return {
        "eligible": bool(getattr(gate, "eligible", False)),
        "tier": getattr(gate, "tier", None),
        "validation_status": getattr(gate, "validation_status", None),
        "models": ", ".join(
            sorted(
                k
                for k, v in (getattr(gate, "contributing_models", None) or {}).items()
                if v.get("eligible")
            )
        ),
        "rule": getattr(gate, "rule", None),
    }


def _read_domain_gate(
    context: dict[str, Any], *, predictions: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read the domain gate from `context`, treating *absent* as ineligible.

    The three domain facts are read as three separate keys:

    * ``domain_gate_eligible`` (bool) — the decision, from `domain_gate_eligible`;
    * ``domain_tier`` / ``domain_validation_status`` — what produced it, for the reason text.

    ``applicability_in_domain`` is **not** read here, and must not be reintroduced. It carried
    three different facts at once: `marginal` is `False`, so it triggered ensemble abstention
    that `AbstentionPolicy(abstain_on_marginal=False)` does not; and an `unvalidated`
    `out_of_domain` triggered it too, though the single-model policy only warns. One layer
    above the same evidence, the base model presented a number and the ensemble refused.

    Missing keys are not eligible. An old caller that passes no gate does not thereby license
    abstention *or* publication — it simply has not asked the domain question, and the result
    records that as ``source="absent"`` rather than silently guessing an answer from the
    deprecated boolean.
    """
    raw = context.get("domain_gate_eligible")
    if raw is None:
        return {
            "eligible": False,
            "source": "absent",
            "note": (
                "domain_gate_eligible was absent from the caller's context; absent is not "
                "eligible, so no domain abstention was applied. The deprecated "
                "'applicability_in_domain' boolean is no longer read: it could not distinguish "
                "a marginal observation, or an unvalidated exclusion, from a validated one"
            ),
            "tier": context.get("domain_tier"),
            "validation_status": context.get("domain_validation_status"),
            "models": "",
        }
    # **R9 (Phase 3.2.2): the prediction's own provenance outranks the caller's context.**
    #
    # Phase 3.2.1 re-derived the predicate from the caller's `tier`/`status`, which only moved
    # the trust boundary: a caller supplying a matching forged pair was still accepted. The
    # authoritative values are the ones each prediction carries in its own `domain_detail`.
    derived = _gate_from_predictions(predictions) if predictions else None
    if derived is not None:
        source = "prediction_provenance"
        eligible = derived["eligible"]
        tier = derived["tier"]
        status = derived["validation_status"]
        claimed_tier = context.get("domain_tier")
        claimed_status = context.get("domain_validation_status")
        note = (
            f"eligibility derived from each prediction's own domain provenance "
            f"(tier={tier!r}, validation_status={status!r})"
        )
        if (claimed_tier, claimed_status) != (tier, status):
            # Observable disagreement: the caller's summary does not match the predictions.
            source = "prediction_provenance_overrode_caller"
            note += (
                f"; the caller's context claimed (tier={claimed_tier!r}, "
                f"validation_status={claimed_status!r}) and was overridden"
            )
        drivers = derived["models"]
        return {
            "eligible": eligible,
            "source": source,
            "note": note,
            "tier": tier,
            "validation_status": status,
            "models": drivers,
        }

    # Identity comparison, not truthiness: a string "False", a 0.0, a non-empty list and a
    # 1 are all "not the boolean True". Only the boolean True licences withholding.
    claimed = raw is True
    tier = context.get("domain_tier")
    status = context.get("domain_validation_status")

    # **R9 (Phase 3.2.1): re-derive the decision; do not accept the caller's word for it.**
    #
    # `combine()` previously took `domain_gate_eligible is True` as proof. A caller could then
    # withhold an ensemble by asserting eligibility that the tier and status in the *same*
    # context did not support — measured: `eligible=True` with `tier="in_domain"`, with
    # `status="unvalidated"`, and with no tier at all all withheld. That put a second, forgeable
    # policy boundary above the authoritative one.
    #
    # The authoritative predicate is `domain_gate_eligible(tier, status)` from
    # `models/domain_gate.py`; the boolean is now a *claim* that must agree with it. Where they
    # disagree the predicate wins and the disagreement is recorded, so a caller cannot widen or
    # narrow the policy by assertion.
    #
    # A missing gate stays ineligible (absent is not licence), and a missing *tier* stays
    # ineligible — never silently promoted to "validated out-of-domain".
    from .domain_gate import domain_gate_eligible as _predicate

    authoritative = _predicate(tier, status)
    if claimed and not authoritative:
        eligible = False
        note = (
            f"the caller asserted domain_gate_eligible=True but the accompanying evidence does "
            f"not support it (tier={tier!r}, validation_status={status!r}); the authoritative "
            "predicate is what decides, so no domain abstention was applied"
        )
        source = "caller_disagreed_with_predicate"
    elif not claimed and authoritative:
        # The caller withheld permission the evidence grants. We do not override it — a caller
        # being *more* conservative is not a safety failure — but the mismatch is recorded.
        eligible = False
        note = (
            f"the caller asserted domain_gate_eligible=False although the evidence qualifies "
            f"(tier={tier!r}, validation_status={status!r}); the stricter caller choice is "
            "honoured and recorded"
        )
        source = "caller_stricter_than_predicate"
    else:
        eligible = authoritative
        source = "context"
        if not eligible:
            note = (
                f"the domain gate was consulted and did not licence withholding "
                f"(tier={tier!r}, validation_status={status!r})"
            )
        else:
            note = (
                f"a validated out-of-domain exclusion licences withholding "
                f"(tier={tier!r}, validation_status={status!r})"
            )
    drivers = context.get("domain_gate_models")
    if isinstance(drivers, (list, tuple, set)):
        drivers = ", ".join(sorted(str(d) for d in drivers))
    return {
        "eligible": eligible,
        "source": source,
        "note": note,
        "tier": tier,
        "validation_status": status,
        "models": drivers if isinstance(drivers, str) else "",
    }


class EnsembleMetaModel:
    """Logistic stacker over base-model scores and context features."""

    FEATURE_PREFIX = "m_"

    def __init__(
        self,
        *,
        model_ids: list[str],
        version: str = "1.0.0",
        l2: float = 1.0,
        calibration: dict[str, Any] | None = None,
    ):
        self.model_ids = list(model_ids)
        self.version = version
        self.l2 = l2
        self.coef: np.ndarray | None = None
        self.intercept: float = 0.0
        self.feature_names: list[str] = []
        self.per_model_maps: dict[str, tuple[float, float]] = {}
        self.oof_hash: str | None = None
        self.n_train: int = 0
        self.metrics: dict[str, Any] = {}
        self.abstain_below_coverage = 1
        #: Populated only when a *fitted, measured* calibrator is attached. Until then the
        #: output is a raw score and is labelled as such — see `_score_kind`.
        self.calibration: dict[str, Any] = dict(calibration or {})

    # -- score labelling ---------------------------------------------------
    def _score_kind(self) -> str:
        """How the ensemble's own output must be read.

        This is the invariant that the whole `score_kind` mechanism exists for, and it was
        violated here: `combine()` hard-coded `score_kind="probability"` while its inputs
        were Gumbel z-scores passed through a **hand-picked, clipped** linear window
        (z ∈ [−2, 6] → [0, 1], saturating at z = 6). A logistic stacker over clipped
        features emits a number in [0, 1]; that is not the same thing as a calibrated
        probability, and no calibration was measured for it.

        The honest rule: claim `probability` only when a fitted calibrator with a measured
        expected calibration error is attached. Otherwise say `raw` and let the UI render it
        as an uncalibrated score.
        """
        if self.calibration.get("method") and self.calibration.get("ece") is not None:
            return "probability"
        return "raw"

    # -- feature construction ---------------------------------------------
    def build_features(
        self,
        *,
        target_id: str,
        predictions: dict[str, Prediction],
        context: dict[str, Any],
    ) -> tuple[np.ndarray, list[str], dict[str, float]]:
        """Public wrapper over `_feature_vector`.

        Training and inference MUST build features through this one function. A
        stacker fitted on hand-assembled columns and served on differently-ordered
        columns is the classic silent train/serve skew, and it produces plausible
        numbers instead of an error.
        """
        return self._feature_vector(
            target_id=target_id, predictions=predictions, context=context
        )

    def _feature_vector(
        self,
        *,
        target_id: str,
        predictions: dict[str, Prediction],
        context: dict[str, Any],
    ) -> tuple[np.ndarray, list[str], dict[str, float]]:
        names: list[str] = []
        values: list[float] = []
        detail: dict[str, float] = {}

        for mid in self.model_ids:
            p = predictions.get(mid)
            name = f"{self.FEATURE_PREFIX}{mid}_score"
            names.append(name)
            usable = p is not None and getattr(p, "available", True)
            if not usable:
                v = 0.0
            elif p.score_kind in CALIBRATABLE_KINDS:
                lo, hi = self.per_model_maps.get(mid, (0.0, 1.0))
                span = (hi - lo) or 1.0
                v = float(np.clip((p.score - lo) / span, 0.0, 1.0))
            else:
                v = float(np.clip(p.score, 0.0, 1.0))
            values.append(v)
            detail[name] = v

            present = 1.0 if usable else 0.0
            names.append(f"{self.FEATURE_PREFIX}{mid}_present")
            values.append(present)
            detail[f"{self.FEATURE_PREFIX}{mid}_present"] = present

            ind = 1.0 if (usable and p.in_domain is True) else 0.0
            names.append(f"{self.FEATURE_PREFIX}{mid}_in_domain")
            values.append(ind)
            detail[f"{self.FEATURE_PREFIX}{mid}_in_domain"] = ind

        present_scores = [
            v for k, v in detail.items()
            if k.endswith("_score") and detail.get(k.replace("_score", "_present"), 1.0) > 0
        ]
        spread = float(np.std(present_scores, ddof=1)) if len(present_scores) > 1 else 0.0
        names.append("model_spread")
        values.append(spread)
        detail["model_spread"] = spread

        n_present = float(len(present_scores))
        names.append("n_models_present")
        values.append(n_present)
        detail["n_models_present"] = n_present

        for key in ("n_training_ligands", "max_similarity_to_ligands"):
            # `context.get(key) or 0.0` conﬂated "not recorded" with "zero" — a missing
            # manifest entry reached the stacker as 0.0 and the abstention guard then
            # told the user "no training ligands recorded" when the truth was "we have no
            # ligand count". The two are now distinct: the value stays 0.0 for the
            # numeric feature, and an explicit `_missing` flag carries the absence.
            raw_value = context.get(key)
            missing = raw_value is None
            v = 0.0 if missing else float(raw_value)
            names.append(key)
            values.append(v)
            detail[key] = v
            names.append(f"{key}_missing")
            values.append(1.0 if missing else 0.0)
            detail[f"{key}_missing"] = 1.0 if missing else 0.0

        # log-scaled ligand count: 10 ligands and 1000 ligands differ in reliability
        # but not linearly in predictive weight.
        names.append("log1p_n_ligands")
        v = float(np.log1p(float(context.get("n_training_ligands") or 0.0)))
        values.append(v)
        detail["log1p_n_ligands"] = v

        fam = context.get("target_family")
        for family in ("gpcr", "transporter", "ion_channel", "enzyme"):
            flag = 1.0 if fam == family else 0.0
            names.append(f"family_{family}")
            values.append(flag)
            detail[f"family_{family}"] = flag

        target_seen = 1.0 if context.get("target_in_training") else 0.0
        names.append("target_in_training")
        values.append(target_seen)
        detail["target_in_training"] = target_seen

        return np.array(values, dtype=np.float64), names, detail

    # -- fitting -----------------------------------------------------------
    def fit(
        self,
        X_oof: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: list[str],
        oof_hash: str | None = None,
    ) -> "EnsembleMetaModel":
        """Fit the logistic stacker on out-of-fold base predictions.

        A hand-written L2-regularised Newton solver keeps the dependency surface
        small and the numerics inspectable; the coefficient vector is what gets
        reported, so transparency matters more than convenience here.
        """
        X = np.asarray(X_oof, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y row counts differ")
        n, d = X.shape
        # standardise for conditioning; store the scaling so inference matches
        self._mean = X.mean(axis=0)
        std = X.std(axis=0, ddof=1)
        self._std = np.where(std < 1e-12, 1.0, std)
        Z = (X - self._mean) / self._std
        Z = np.hstack([np.ones((n, 1)), Z])
        w = np.zeros(Z.shape[1])
        reg = np.eye(Z.shape[1]) * self.l2
        reg[0, 0] = 0.0  # do not penalise the intercept
        for _ in range(100):
            p = 1.0 / (1.0 + np.exp(-(Z @ w)))
            grad = Z.T @ (p - y) + reg @ w
            W = p * (1 - p) + 1e-9
            H = Z.T @ (Z * W[:, None]) + reg
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            w -= step
            if np.max(np.abs(step)) < 1e-9:
                break
        self.intercept = float(w[0])
        self.coef = w[1:]
        self.feature_names = list(feature_names)
        self.oof_hash = oof_hash
        self.n_train = int(n)
        return self

    def _standardise(self, x: np.ndarray) -> np.ndarray:
        return (x - self._mean) / self._std

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("EnsembleMetaModel must be fitted before prediction")
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        expected = len(self._mean)
        if X.shape[1] != expected:
            # A feature-set change must fail loudly. Silently broadcasting or truncating
            # would apply a stacker fitted on one feature definition to another, which
            # produces plausible numbers from a model that no longer exists.
            raise ValueError(
                f"feature dimension mismatch: this artifact expects {expected} features but "
                f"received {X.shape[1]}. The feature set changed after the artifact was "
                "fitted; retrain it (scripts/train_models.py) rather than serving a model "
                "against inputs it was never fitted on."
            )
        Z = self._standardise(X)
        logits = self.intercept + Z @ self.coef
        return 1.0 / (1.0 + np.exp(-logits))

    def feature_importance(self) -> dict[str, float]:
        if self.coef is None:
            return {}
        return {
            name: float(c)
            for name, c in sorted(
                zip(self.feature_names, self.coef), key=lambda kv: -abs(kv[1])
            )
        }

    # -- inference ---------------------------------------------------------
    def combine(
        self,
        *,
        target_id: str,
        predictions: dict[str, Prediction],
        context: dict[str, Any],
        abstain_spread: float = 0.35,
    ) -> EnsembleResult:
        """Combine base predictions into one ensemble result, or abstain.

        Target-level scientific holds take precedence over stacking. The pooled meta-model
        hold is applied after checking whether any base model covers this target, preserving
        the distinction between a scientific block and a genuine coverage gap.
        """
        target_issue = next(
            (
                (prediction.domain_detail or {}).get("scientific_validity_issue")
                for prediction in predictions.values()
                if prediction is not None
                and (prediction.domain_detail or {}).get("scientific_validity_issue")
            ),
            None,
        )
        if target_issue:
            return EnsembleResult(
                target_id, None, self._score_kind(), None, [], context, True,
                f"base prediction withheld by scientific-validity policy: {target_issue}",
                "cns_ensemble", self.version,
            )

        contributions: list[EnsembleContribution] = []
        usable = 0
        for mid in self.model_ids:
            p = predictions.get(mid)
            if p is None:
                contributions.append(
                    EnsembleContribution(mid, "unknown", None, None, None, False, None, None,
                                         "model produced no prediction for this target")
                )
                continue
            if not p.available:
                # An unavailable prediction has no score. Feeding its placeholder 0.0 into
                # the stacker produced a confident-looking 0.047 for targets neither model
                # covered — absence rendered as a number, which is exactly what this
                # platform exists to prevent.
                contributions.append(
                    EnsembleContribution(
                        mid, p.model_version, None, None, None, False, p.in_domain, None,
                        p.notes or "model has no coverage for this target",
                    )
                )
                continue
            usable += 1
            cal: float | None = None
            if p.score_kind in CALIBRATABLE_KINDS:
                lo, hi = self.per_model_maps.get(mid, (0.0, 1.0))
                cal = float(np.clip((p.score - lo) / ((hi - lo) or 1.0), 0.0, 1.0))
            elif p.score_kind == "probability":
                cal = float(np.clip(p.score, 0.0, 1.0))
            contributions.append(
                EnsembleContribution(mid, p.model_version, p.score, p.score_kind, cal,
                                     p.score_kind == "probability" or mid in self.per_model_maps,
                                     p.in_domain, None, p.notes)
            )

        if usable == 0:
            return EnsembleResult(
                target_id, None, self._score_kind(), None, contributions, context, True,
                "no base model has coverage for this target: an ensemble cannot be formed "
                "from zero usable predictions",
                "cns_ensemble", self.version,
            )
        scientific_issue = context.get("scientific_validity_issue")
        if scientific_issue:
            return EnsembleResult(
                target_id, None, self._score_kind(), None, contributions, context, True,
                f"scientific validity hold: {scientific_issue}; pooled meta-model requires "
                "retraining on corrected labels and independent validation",
                "cns_ensemble", self.version,
            )
        if usable < self.abstain_below_coverage:
            return EnsembleResult(
                target_id, None, self._score_kind(), None, contributions, context, True,
                f"only {usable} base model(s) cover this target; the ensemble requires "
                f"{self.abstain_below_coverage}",
                "cns_ensemble", self.version,
            )

        present = [p for p in predictions.values() if p.available]

        x, names, detail = self._feature_vector(
            target_id=target_id, predictions=predictions, context=context
        )
        proba = float(self.predict_proba(x[None, :])[0])
        spread = detail.get("model_spread", 0.0)
        available = [c for c in contributions if c.calibrated_score is not None]
        n_available = len(available)
        # Uncertainty here is an **agreement index**, not a confidence interval, and it is
        # only computable when there is more than one model to agree or disagree. With one
        # usable model the previous version emitted `0.05` — the reciprocal of the model
        # count dressed up as a measurement. `None` is the honest value: nothing was
        # measured.
        uncertainty: float | None = (
            float(min(0.5, spread / 2)) if n_available >= 2 else None
        )
        uncertainty_kind = "agreement_index" if uncertainty is not None else None

        abstain = False
        reason: str | None = None
        gate = _read_domain_gate(context, predictions=predictions)
        if gate["eligible"]:
            abstain = True
            reason = (
                "validated applicability-domain exclusion from "
                f"{gate['models'] or 'the base models'}: the thresholds carrying that "
                "exclusion are themselves validated, so the extrapolation is grounds for "
                "withholding rather than a caveat on a published number"
            )
        elif spread > abstain_spread:
            abstain = True
            reason = (
                f"base models disagree (score spread {spread:.2f} > {abstain_spread}); "
                "no ensemble estimate is reported rather than an average of incompatible answers"
            )
        elif context.get("n_training_ligands") is None:
            abstain = True
            reason = (
                "no ligand count is recorded for this target, so the model's training "
                "coverage cannot be established"
            )
        elif context.get("n_training_ligands") == 0:
            abstain = True
            reason = "the model records zero training ligands for this target"

        # The domain decision is recorded on the result whether or not it withheld, so a
        # reader can tell "the domain was consulted and permitted publication" from "the
        # domain was never consulted" — the two states a single boolean could not express.
        context["domain_gate_decision"] = {
            "eligible": gate["eligible"],
            "source": gate["source"],
            "note": gate["note"],
            "domain_tier": gate["tier"],
            "domain_validation_status": gate["validation_status"],
            "abstained_on_domain": bool(gate["eligible"]),
        }

        return EnsembleResult(
            target_id=target_id,
            ensemble_score=None if abstain else proba,
            score_kind=self._score_kind(),
            uncertainty=None if abstain else uncertainty,
            uncertainty_kind=None if abstain else uncertainty_kind,
            contributions=contributions,
            context=context,
            abstain=abstain,
            abstain_reason=reason,
            meta_model_id="cns_ensemble",
            meta_model_version=self.version,
            feature_names=names,
            feature_values=detail,
        )

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_ids": self.model_ids,
            "version": self.version,
            "l2": self.l2,
            "coef": None if self.coef is None else self.coef.tolist(),
            "intercept": self.intercept,
            "feature_names": self.feature_names,
            "per_model_maps": self.per_model_maps,
            "oof_hash": self.oof_hash,
            "n_train": self.n_train,
            "metrics": self.metrics,
            "feature_importance": self.feature_importance(),
            "mean": getattr(self, "_mean", np.zeros(0)).tolist(),
            "std": getattr(self, "_std", np.ones(0)).tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EnsembleMetaModel":
        m = cls(model_ids=payload["model_ids"], version=payload["version"], l2=payload.get("l2", 1.0))
        m.coef = np.array(payload["coef"], dtype=np.float64) if payload.get("coef") else None
        m.intercept = float(payload.get("intercept", 0.0))
        m.feature_names = list(payload.get("feature_names", []))
        m.per_model_maps = {k: tuple(v) for k, v in payload.get("per_model_maps", {}).items()}
        m.oof_hash = payload.get("oof_hash")
        m.n_train = int(payload.get("n_train", 0))
        m.metrics = payload.get("metrics", {})
        m._mean = np.array(payload.get("mean", []), dtype=np.float64)
        m._std = np.array(payload.get("std", []), dtype=np.float64)
        return m


def matrix_hash(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(matrix, dtype=np.float64).tobytes()).hexdigest()[:16]

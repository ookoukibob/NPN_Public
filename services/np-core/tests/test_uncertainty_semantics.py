"""Uncertainty semantics: what is reported, what is refused, and what "validated" means.

Phase 3.1 findings D1-D3. Three defects, all of them the same underlying error: a number was
produced because a number *could* be produced, and its relationship to the thing it claimed to
describe was never measured.

* **D1** — ``Prediction.uncertainty`` carried
  ``sqrt(isotonic_residual_sd² + (1/sqrt(n_positives))²)``. One addend is an empirical residual
  spread; the other is a sample-size heuristic. Adding them in quadrature asserts a shared
  scale and meaning that has never been demonstrated, and the result is constant for every
  compound scored against a target — so it is not a per-compound estimate at all.
* **D2** — ``compare_uncertainty_methods`` accepted a scalar and reported it under
  ``error_correlation`` with ``spearman: None``. "Not measured" and "measured, no
  relationship" were indistinguishable.
* **D3** — calibration metadata said "fitted on validation" and reported
  ``ece_calibrated ≈ 1e-17``. Those metrics were computed on the rows the isotonic was fitted
  to, which is ``fitted_only``, not ``validated``.

These tests pin the refusals, because the refusals are the fix. A regression that restores a
plausible-looking composite number must fail here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from np_core.models.base import Prediction
from np_core.models.boosted import (
    CALIBRATION_EVENT,
    CALIBRATION_STATUS_FITTED_ONLY,
    CALIBRATION_STATUS_NOT_APPLICABLE,
    CALIBRATION_STATUS_VALIDATED,
    BoostedTargetClassifier,
    TargetModel,
)
from np_core.models.uncertainty import (
    UncertaintyEstimate,
    UncertaintyKind,
    compare_uncertainty_methods,
)


# ---------------------------------------------------------------------------
# Helpers: a synthetic adapter whose per-target numbers we control exactly.
# ---------------------------------------------------------------------------


class _FixedProba:
    """A stand-in booster returning a fixed probability, so no RDKit fit is needed."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def predict_proba(self, X):  # noqa: N803 - mirrors sklearn's signature
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.p), np.full(n, self.p)])


class _IdentityCalibrator:
    """Passes the raw probability through, so residual SD is the only calibration number."""

    def predict(self, values):
        return np.asarray(values, dtype=float)


def _real_isotonic():
    """A real `sklearn` isotonic, because the artifact does not record the method name and
    the adapter derives it from the class actually present."""
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(out_of_bounds="clip").fit(
        np.linspace(0.0, 1.0, 50), np.linspace(0.0, 1.0, 50)
    )


def _target_model(
    *,
    n_positives: int = 250,
    residual_sd: float | None = 0.24658397748335908,
    calibrator: object | None = None,
    metrics: dict | None = None,
    partition: str = "resubstitution on the property-matched pair set; describes fit, not "
    "generalisation",
) -> TargetModel:
    m: dict = dict(metrics or {})
    if residual_sd is not None:
        m.setdefault("calibration_residual_sd", residual_sd)
        m.setdefault("calibration_residual_n", 1404)
        m.setdefault("calibration_residual_partition", partition)
    m.setdefault("n_valid", 40)
    return TargetModel(
        target_id="TGT_TEST",
        booster=_FixedProba(),
        n_positives=n_positives,
        n_negatives=250,
        calibrator=calibrator if calibrator is not None else _real_isotonic(),
        metrics=m,
    )


def _adapter(**kwargs) -> BoostedTargetClassifier:
    return BoostedTargetClassifier({"TGT_TEST": _target_model(**kwargs)})


# ---------------------------------------------------------------------------
# D1 — composite uncertainty is not reported; components are separate
# ---------------------------------------------------------------------------


class TestNoCompositeUncertainty:
    def test_prediction_uncertainty_is_none(self):
        """The composite is gone. `None` is the answer, not a plausible-looking number."""
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        assert pred.uncertainty is None

    def test_uncertainty_kind_is_none_when_value_is_none(self):
        """A kind without a value claims a mechanism that produced nothing."""
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        assert pred.uncertainty_kind is None

    def test_components_are_reported_separately(self):
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        assert set(pred.uncertainty_components) == {
            "isotonic_residual_sd",
            "label_count_adequacy",
        }
        assert pred.uncertainty_components["isotonic_residual_sd"] == pytest.approx(
            0.24658397748335908
        )
        assert pred.uncertainty_components["label_count_adequacy"] == pytest.approx(
            1.0 / math.sqrt(250)
        )

    def test_no_component_equals_the_old_quadrature_sum(self):
        """The specific regression: the old combined value must not reappear anywhere.

        On the shipped artifact this was 0.25456562602109845 for TGT_ACHE_HUMAN. Neither the
        reported uncertainty nor any single component may equal it, and the components must
        not be pre-summed into a key of their own.
        """
        old_composite = math.sqrt(0.24658397748335908**2 + (1.0 / math.sqrt(250)) ** 2)
        assert old_composite == pytest.approx(0.25456562602109845, abs=1e-12)

        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        assert pred.uncertainty != pytest.approx(old_composite)
        for name, value in pred.uncertainty_components.items():
            assert value != pytest.approx(old_composite), (
                f"component {name!r} holds the old composite value"
            )
        assert not any(
            "combined" in k or "total" in k or "composite" in k
            for k in pred.uncertainty_components
        )

    def test_components_do_not_vary_across_compounds(self):
        """The measurement that showed the old field was not per-compound.

        Four structurally unrelated molecules get four different scores and identical
        components, because both components are functions of the target alone. That is
        exactly why they cannot stand in for a per-compound uncertainty.
        """
        adapter = _adapter()
        smiles = [
            "c1ccccc1",  # benzene
            "CCCCCCCCCCCCCCCC(=O)O",  # palmitic acid
            "c1ccc2[nH]ccc2c1",  # indole
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
        ]
        preds = adapter.predict_batch(smiles, ["TGT_TEST"])
        flat = [p[0] for p in preds]
        components = {tuple(sorted(p.uncertainty_components.items())) for p in flat}
        assert len(components) == 1, "components must be target-level, not compound-level"

    def test_uncertainty_note_explains_the_absence(self):
        """Absence has to be explained, or it reads as 'this model has no uncertainty'."""
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        note = pred.uncertainty_note
        assert note
        assert "no validated per-prediction uncertainty" in note
        assert "not combined" in note.lower() or "NOT combined" in note
        assert "held-out" in note

    def test_no_residual_metric_still_yields_no_uncertainty(self):
        """With only the label-count heuristic left, there is even less basis for a number."""
        pred = _adapter(residual_sd=None, metrics={"n_valid": 40}).predict(
            "c1ccccc1", ["TGT_TEST"]
        )[0]
        assert pred.uncertainty is None
        assert pred.uncertainty_kind is None
        assert set(pred.uncertainty_components) == {"label_count_adequacy"}

    def test_uncovered_target_reports_no_uncertainty_and_says_why(self):
        adapter = _adapter()
        pred = adapter.predict("c1ccccc1", ["TGT_NOT_COVERED"])[0]
        assert pred.available is False
        assert pred.score is None
        assert pred.uncertainty is None
        assert pred.uncertainty_kind is None
        assert pred.uncertainty_components == {}
        assert "no fitted model" in (pred.uncertainty_note or "")

    def test_prediction_to_dict_carries_the_new_fields(self):
        payload = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0].to_dict()
        assert "uncertainty_components" in payload
        assert "uncertainty_note" in payload
        assert payload["uncertainty"] is None
        assert payload["uncertainty_kind"] is None
        assert isinstance(payload["uncertainty_components"], dict)

    def test_prediction_post_init_drops_a_dangling_kind(self):
        """Constructed by hand, a kind without a value is still contradictory."""
        p = Prediction(
            model_id="m",
            model_version="v",
            target_id="T",
            score=0.5,
            score_kind="probability",
            uncertainty=None,
            uncertainty_kind="isotonic_residual_sd",
        )
        assert p.uncertainty_kind is None

    def test_prediction_keeps_kind_when_a_value_is_present(self):
        """The invariant must not erase a legitimate mechanism name."""
        p = Prediction(
            model_id="m",
            model_version="v",
            target_id="T",
            score=0.5,
            score_kind="probability",
            uncertainty=0.1,
            uncertainty_kind="agreement_index",
        )
        assert p.uncertainty_kind == "agreement_index"


# ---------------------------------------------------------------------------
# D2 — a scalar cannot be passed off as a per-compound error predictor
# ---------------------------------------------------------------------------


class TestCompareRefusesScalars:
    def test_scalar_is_marked_not_evaluable(self):
        summary = compare_uncertainty_methods(
            {"target_constant": UncertaintyEstimate(0.25456562602109845, "composite", False, "x")},
            observed_error=np.array([0.1, 0.4, 0.2, 0.9]),
        )
        assert summary["evaluable"] is False
        assert summary["evaluation_status"].startswith("not_evaluable")
        refusal = summary["not_evaluable"]["target_constant"]
        assert refusal["reason_code"] == "scalar_not_per_compound"
        assert "per-compound" in refusal["reason"]

    def test_scalar_row_cannot_be_mistaken_for_a_measurement(self):
        """The old failure: `spearman: None` alone could not be told from 'no relationship'."""
        summary = compare_uncertainty_methods(
            {"target_constant": UncertaintyEstimate(0.25, "composite", False, "x")},
            observed_error=np.array([0.1, 0.4, 0.2, 0.9]),
        )
        row = summary["error_correlation"]["target_constant"]
        assert row["spearman"] is None
        assert row["evaluable"] is False
        assert row["reason_code"] == "scalar_not_per_compound"

    def test_misaligned_vector_is_refused(self):
        summary = compare_uncertainty_methods(
            {"v": UncertaintyEstimate(np.array([0.1, 0.2, 0.3]), "k", False, "x")},
            observed_error=np.array([0.1, 0.4]),
        )
        assert summary["not_evaluable"]["v"]["reason_code"] == "misaligned"
        assert summary["evaluable"] is False

    def test_constant_vector_is_refused_as_degenerate(self):
        summary = compare_uncertainty_methods(
            {"v": UncertaintyEstimate(np.full(4, 0.25), "k", False, "x")},
            observed_error=np.array([0.1, 0.4, 0.2, 0.9]),
        )
        assert summary["not_evaluable"]["v"]["reason_code"] == "degenerate_constant"
        assert summary["evaluable"] is False

    def test_none_value_is_refused(self):
        summary = compare_uncertainty_methods(
            {"v": UncertaintyEstimate(None, "k", True, "x")},
            observed_error=np.array([0.1, 0.4]),
        )
        assert summary["not_evaluable"]["v"]["reason_code"] == "no_value"

    def test_two_dimensional_observed_error_is_rejected(self):
        """A per-target matrix is not per-row error; silently flattening it would align
        the wrong rows and produce a number."""
        with pytest.raises(ValueError, match="1-D array of per-row errors"):
            compare_uncertainty_methods(
                {"v": UncertaintyEstimate(np.array([0.1, 0.2]), "k", False, "x")},
                observed_error=np.array([[0.1, 0.2], [0.3, 0.4]]),
            )

    def test_without_observed_error_nothing_claims_to_be_measured(self):
        summary = compare_uncertainty_methods(
            {"seed": UncertaintyEstimate(0.05, UncertaintyKind.SEED_ENSEMBLE, True, "x")}
        )
        assert summary["evaluable"] is False
        assert "no observed_error" in summary["evaluation_status"]
        assert summary["error_correlation"] == {}


# ---------------------------------------------------------------------------
# D2 — per-compound aligned vectors DO correlate when they genuinely should
# ---------------------------------------------------------------------------


class TestCompareCorrelatesAlignedVectors:
    def test_aligned_informative_vector_correlates(self):
        rng = np.random.default_rng(7)
        error = np.abs(rng.normal(0.0, 1.0, 200))
        noisy = error + rng.normal(0.0, 0.01, 200)  # genuinely tracks error
        summary = compare_uncertainty_methods(
            {"informative": UncertaintyEstimate(noisy, "k", False, "x")},
            observed_error=error,
        )
        assert summary["evaluable"] is True
        assert summary["evaluation_status"] == "measured"
        row = summary["error_correlation"]["informative"]
        assert row["evaluable"] is True
        assert row["per_compound"] is True
        assert row["n"] == 200
        assert row["spearman"] > 0.99

    def test_aligned_uninformative_vector_has_no_relationship(self):
        rng = np.random.default_rng(11)
        error = np.abs(rng.normal(0.0, 1.0, 300))
        noise = rng.normal(0.0, 1.0, 300)
        summary = compare_uncertainty_methods(
            {"noise": UncertaintyEstimate(noise, "k", False, "x")},
            observed_error=error,
        )
        row = summary["error_correlation"]["noise"]
        assert row["evaluable"] is True
        assert abs(row["spearman"]) < 0.2

    def test_anticorrelated_vector_is_measured_and_negative(self):
        """A method that is confidently wrong must be reported as such, not suppressed."""
        rng = np.random.default_rng(3)
        error = np.abs(rng.normal(0.0, 1.0, 150))
        inverted = -error + rng.normal(0.0, 0.01, 150)
        summary = compare_uncertainty_methods(
            {"inverted": UncertaintyEstimate(inverted, "k", False, "x")},
            observed_error=error,
        )
        assert summary["error_correlation"]["inverted"]["spearman"] < -0.99

    def test_one_evaluable_among_refusals(self):
        """A refusal for one method must not suppress a genuine measurement of another."""
        rng = np.random.default_rng(5)
        error = np.abs(rng.normal(0.0, 1.0, 100))
        good = error + rng.normal(0.0, 0.01, 100)
        summary = compare_uncertainty_methods(
            {
                "per_compound": UncertaintyEstimate(good, "k", False, "x"),
                "target_constant": UncertaintyEstimate(0.25, "k", False, "y"),
            },
            observed_error=error,
        )
        assert summary["evaluable"] is True
        assert summary["error_correlation"]["per_compound"]["spearman"] > 0.99
        assert "target_constant" in summary["not_evaluable"]
        assert summary["error_correlation"]["target_constant"]["evaluable"] is False

    def test_absolute_error_is_used(self):
        """Observed error enters as a magnitude; the sign must not leak into the ranking."""
        error = np.array([-3.0, 1.0, -0.5, 2.0])
        values = np.array([3.0, 1.0, 0.5, 2.0])
        summary = compare_uncertainty_methods(
            {"v": UncertaintyEstimate(values, "k", False, "x")}, observed_error=error
        )
        assert summary["error_correlation"]["v"]["spearman"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# D3 — calibration metadata distinguishes fitted_only from validated
# ---------------------------------------------------------------------------


class TestCalibrationMetadata:
    def test_resubstitution_partition_is_fitted_only(self):
        tm = _target_model()
        assert tm.calibrator_fitted is True
        assert tm.calibration_validation_status == CALIBRATION_STATUS_FITTED_ONLY

    def test_no_calibrator_is_not_applicable(self):
        tm = TargetModel(
            target_id="T",
            booster=_FixedProba(),
            n_positives=100,
            n_negatives=100,
            calibrator=None,
            metrics={"n_valid": 40},
        )
        assert tm.calibrator_fitted is False
        assert tm.calibration_validation_status == CALIBRATION_STATUS_NOT_APPLICABLE

    def test_validated_requires_positive_evidence_not_absence(self):
        """A partition that does not say 'resubstitution' is still not 'validated'."""
        tm = _target_model(partition="validation split (n_valid=40)")
        assert tm.calibration_validation_status == CALIBRATION_STATUS_FITTED_ONLY

    def test_explicit_validated_status_is_honoured(self):
        """The path for real held-out evidence exists, so adding it is a data change."""
        tm = _target_model(
            partition="held-out scaffold split",
            metrics={
                "calibration_residual_sd": 0.2,
                "calibration_residual_partition": "held-out scaffold split",
                "calibration_validation_status": CALIBRATION_STATUS_VALIDATED,
                "n_valid": 40,
            },
        )
        assert tm.calibration_validation_status == CALIBRATION_STATUS_VALIDATED

    def test_resubstitution_overrides_a_claimed_validated_status(self):
        """An artifact cannot upgrade itself by asserting a status its own partition denies."""
        tm = _target_model(
            metrics={
                "calibration_residual_sd": 0.2,
                "calibration_residual_partition": (
                    "resubstitution on the property-matched pair set"
                ),
                "calibration_validation_status": CALIBRATION_STATUS_VALIDATED,
                "n_valid": 40,
            }
        )
        assert tm.calibration_validation_status == CALIBRATION_STATUS_FITTED_ONLY

    def test_all_six_contract_fields_are_present(self):
        meta = _target_model().calibration_metadata()
        assert set(meta) == {
            "calibrator_fitted",
            "calibration_event",
            "calibration_partition",
            "calibration_validation_status",
            "calibration_dataset_id",
            "calibration_method",
        }
        assert meta["calibration_method"] == "isotonic"

    def test_event_is_conditional_on_the_negative_construction(self):
        """The conditioning statement must survive into the served metadata."""
        event = _target_model().calibration_event
        assert "CONDITIONAL ON" in event
        assert "synthetic-negative" in event
        assert "NOT an unconditional probability" in event
        assert "pharmacological activity" in event

    def test_report_counts_statuses_and_never_upgrades_to_validated(self):
        adapter = _adapter()
        report = adapter.calibration_report()
        assert report["status_counts"] == {CALIBRATION_STATUS_FITTED_ONLY: 1}
        assert report["aggregate_status"] == CALIBRATION_STATUS_FITTED_ONLY
        assert "isotonic regression" in report["note"]

    def test_report_aggregate_is_validated_only_when_every_target_is(self):
        """One validated target among fitted_only ones must not launder the aggregate."""
        adapter = BoostedTargetClassifier(
            {
                "TGT_A": _target_model(),
                "TGT_B": _target_model(),
            }
        )
        assert adapter.calibration_report()["aggregate_status"] == CALIBRATION_STATUS_FITTED_ONLY

    def test_domain_detail_carries_the_calibration_block(self):
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        block = pred.domain_detail["calibration"]
        assert block["calibrator_fitted"] is True
        assert block["calibration_validation_status"] == CALIBRATION_STATUS_FITTED_ONLY
        assert "CONDITIONAL ON" in block["calibration_event"]

    def test_prediction_notes_state_the_calibration_status(self):
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        assert "synthetic negatives" in (pred.notes or "")
        assert CALIBRATION_STATUS_FITTED_ONLY in (pred.notes or "")

    def test_withheld_composite_is_labelled_as_not_reported(self):
        """The old number is kept for audit, under a name that says it is not an answer."""
        pred = _adapter().predict("c1ccccc1", ["TGT_TEST"])[0]
        withheld = pred.domain_detail["withheld_composite_uncertainty"]
        assert withheld["value"] == pytest.approx(0.25456562602109845, abs=1e-12)
        assert "NOT REPORTED" in withheld["status"]


# ---------------------------------------------------------------------------
# D3 — old artifacts load and report fitted_only, never validated
# ---------------------------------------------------------------------------


class TestOldArtifactBackwardsCompatibility:
    def test_target_model_without_new_fields_defaults_to_fitted_only(self):
        """An artifact written before the schema has no key for the new fields.

        Pickle restores ``__dict__`` without calling ``__init__``, so the values come from
        the class defaults and the explicit backfill. The status must be ``fitted_only``.
        """
        tm = TargetModel(
            target_id="T",
            booster=_FixedProba(),
            n_positives=100,
            n_negatives=100,
            calibrator=_real_isotonic(),
            metrics={
                "calibration_residual_sd": 0.2,
                "calibration_residual_partition": (
                    "resubstitution on the property-matched pair set; describes fit, not "
                    "generalisation"
                ),
                "n_valid": 40,
            },
        )
        # Simulate an old pickle: delete the keys a pre-Phase-3.1 artifact never had.
        for key in (
            "calibrator_fitted",
            "calibration_partition",
            "calibration_validation_status",
            "calibration_method",
            "calibration_dataset_id",
        ):
            tm.__dict__.pop(key, None)
        assert "calibration_validation_status" not in tm.__dict__

        tm.__post_init__()  # what BoostedTargetClassifier.load() runs

        assert tm.calibrator_fitted is True
        assert tm.calibration_validation_status == CALIBRATION_STATUS_FITTED_ONLY
        assert tm.calibration_validation_status != CALIBRATION_STATUS_VALIDATED
        assert "resubstitution" in tm.calibration_partition
        assert tm.calibration_method == "isotonic"

    def test_backfill_is_idempotent(self):
        tm = _target_model()
        first = tm.calibration_metadata()
        tm.__post_init__()
        tm.__post_init__()
        assert tm.calibration_metadata() == first

    def test_round_trip_through_save_and_load(self, tmp_path):
        adapter = _adapter()
        path = tmp_path / "artifact.joblib"
        adapter.save(path)
        reloaded = BoostedTargetClassifier.load(path)

        tm = reloaded.models["TGT_TEST"]
        assert tm.calibration_validation_status == CALIBRATION_STATUS_FITTED_ONLY
        pred = reloaded.predict("c1ccccc1", ["TGT_TEST"])[0]
        assert pred.uncertainty is None
        assert pred.uncertainty_kind is None
        assert "label_count_adequacy" in pred.uncertainty_components

    def test_load_rejects_a_non_artifact(self, tmp_path):
        import joblib

        path = tmp_path / "not_an_artifact.joblib"
        joblib.dump({"something": "else"}, path)
        with pytest.raises(ValueError, match="not a BoostedTargetClassifier artifact"):
            BoostedTargetClassifier.load(path)

    def test_describe_reports_artifact_values_not_card_claims(self):
        adapter = _adapter()
        adapter.artifact_card = {
            "uncertainty_method": "calibrated probability plus ensemble spread across seeds",
            "calibration_method": "isotonic (per target, fitted on validation)",
        }
        info = adapter.describe()

        assert info["served"]["uncertainty"]["uncertainty"] is None
        assert info["served"]["calibration"]["aggregate_status"] == CALIBRATION_STATUS_FITTED_ONLY

        stale = {row["field"] for row in info["served"]["stale_claims_in_stored_card"]}
        assert "uncertainty_method" in stale
        assert "calibration_method" in stale

    def test_describe_flags_the_validation_claim(self):
        info = _adapter().describe()
        fields = {row["field"] for row in info["served"]["card_vs_artifact"]}
        assert "calibration_method" in fields
        row = next(r for r in info["served"]["card_vs_artifact"] if r["field"] == "calibration_method")
        assert "0/1 have held-out validation" in row["artifact_shows"]


# ---------------------------------------------------------------------------
# The conditioning statement — the classifier's actual claim
# ---------------------------------------------------------------------------


class TestSyntheticNegativeConditioning:
    def test_card_does_not_compute_states_the_conditioning(self):
        text = BoostedTargetClassifier.card.does_not_compute
        assert "conditional on the negative-construction scheme" in text

    def test_known_limitations_state_constructed_negatives(self):
        limitations = " ".join(BoostedTargetClassifier.card.known_limitations)
        assert "negatives are constructed, not observed" in limitations

    def test_card_uncertainty_method_says_none_served(self):
        """The card used to describe a composite that no longer exists."""
        method = BoostedTargetClassifier.card.uncertainty_method
        assert method.startswith("NONE SERVED")
        assert "NOT combined" in method or "not combined" in method

    def test_no_unconditional_probability_claim_anywhere_in_the_card(self):
        """No card field may present the output as an unconditional activity probability.

        The negation lives in `calibration_event`, which is served per prediction, not in the
        card. The card is only allowed to say the output is *conditional*.
        """
        payload = BoostedTargetClassifier.card.to_dict()
        blob = " ".join(str(v) for v in payload.values())
        assert "unconditional probability of pharmacological activity" not in blob
        assert "conditional on the negative-construction scheme" in blob

    def test_calibration_event_negates_the_unconditional_reading(self):
        assert "NOT an unconditional probability" in CALIBRATION_EVENT


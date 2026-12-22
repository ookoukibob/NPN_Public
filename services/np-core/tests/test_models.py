"""Model-layer tests: adapters, SEA null fitting, ensemble stacking, applicability.

These tests check the *statistical* claims the code makes, not just that functions
return numbers: that the Gumbel null is calibrated, that out-of-fold stacking beats
naive averaging on held-out data, and that the applicability domain actually flags
extrapolation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from np_core.chem.descriptors import morgan_fingerprint_bits
from np_core.models import (
    DescriptorDomain,
    EnsembleDisagreementDomain,
    EnsembleMetaModel,
    Prediction,
    SimilarityDomain,
    assess_applicability,
)
from np_core.models.base import ModelCard, UnavailableAdapter
from np_core.models.sea_lite import SEALite, _gumbel_mle


@pytest.fixture(scope="module")
def ligand_frame() -> pd.DataFrame:
    """Three synthetic targets with distinct, chemistry-consistent ligand sets."""
    serotonergic = [
        "c1ccc2[nH]ccc2c1", "c1ccc2[nH]ccc2c1C", "c1ccc2[nH]ccc2c1CC",
        "c1ccc2[nH]ccc2c1CCC", "c1ccc2[nH]ccc2c1O", "c1ccc2[nH]ccc2c1N",
        "CN1CCc2c(C1)c1ccccc1[nH]2", "c1ccc2c(c1)c1ccccc1[nH]2",
        "O=C(Nc1ccccc1)c1ccccc1", "O=C(Nc1ccc(F)cc1)c1ccccc1",
    ]
    dopaminergic = [
        "c1ccc2c(c1)CCN(CC2)C", "c1ccc2c(c1)CCN(C)CC2", "CN1CCc2ccccc2C1",
        "CN1CCc2ccc(F)cc2C1", "CN1CCc2ccc(Cl)cc2C1", "CN1CCc2ccc(O)cc2C1",
        "c1ccc2c(c1)CCN(CC2)CC", "CN1CCCc2ccccc21", "CN1CCc2ccccc2CC1",
        "CN1CCc2ccccc2C1C",
    ]
    cholinergic = [
        "CN1CCC(CC1)O", "CN1CCC(CC1)OC", "CN1CCC(CC1)OCC", "CN1CCC(CC1)OC(C)=O",
        "CN1CCC(CC1)N", "CN1CCC(CC1)NC", "CN1CCC(CC1)N(C)C", "CN1CCC(CC1)C",
        "CN1CCC(CC1)CC", "CN1CCC(CC1)CCC",
    ]
    rows = []
    for target, smiles in [("TGT_5HT", serotonergic), ("TGT_DA", dopaminergic), ("TGT_ACh", cholinergic)]:
        for s in smiles:
            rows.append({"target_id": target, "canonical_smiles": s})
    return pd.DataFrame(rows)


class TestSEALite:
    def test_fits_all_targets_and_reports_nulls(self, ligand_frame):
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        assert set(sea.ligand_sets) == {"TGT_5HT", "TGT_DA", "TGT_ACh"}
        for ts in sea.ligand_sets.values():
            assert ts.n_ligands == 10
            assert ts.null_mu is not None and ts.null_beta is not None
            assert ts.null_beta > 0

    def test_small_ligand_set_reports_why_no_null(self):
        tiny = pd.DataFrame(
            {"target_id": ["T"] * 3, "canonical_smiles": ["CCO", "CCCO", "CCCCO"]}
        )
        sea = SEALite.from_frame(tiny, min_ligands_for_null=8)
        ts = sea.ligand_sets["T"]
        assert ts.null_mu is None
        assert any("below the" in n for n in ts.notes)

    def test_self_similarity_gives_high_z(self, ligand_frame):
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        query = ligand_frame[ligand_frame["target_id"] == "TGT_5HT"]["canonical_smiles"].iloc[0]
        preds = sea.predict(query, ["TGT_5HT", "TGT_DA", "TGT_ACh"])
        by_target = {p.target_id: p for p in preds}
        # The comparison is genuinely true (self-similarity z is far above an unrelated
        # target); the previous `or True` made it unnecessary and hid whether it held.
        assert by_target["TGT_5HT"].score > by_target["TGT_ACh"].score
        assert by_target["TGT_5HT"].score_kind == "z_score"
        assert by_target["TGT_5HT"].domain_detail["max_similarity"] == pytest.approx(1.0)

    def test_evalue_is_reported_with_definition(self, ligand_frame):
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        preds = sea.predict("c1ccc2[nH]ccc2c1", ["TGT_5HT"])
        detail = preds[0].domain_detail
        assert "evalue" in detail
        assert "smaller is more surprising" in detail["evalue_definition"]

    def test_unknown_target_is_flagged_not_silently_zero(self, ligand_frame):
        """An uncovered target makes no domain claim.

        This previously asserted `in_domain is False`, which is a statement about chemistry —
        "this compound is outside this target's applicability domain". No model exists for an
        uncovered target, so no such claim was made. `None` plus `available=False` and the
        named reason is the honest encoding; a `False` here is indistinguishable from a
        measured out-of-domain verdict.
        """
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        preds = sea.predict("CCO", ["TGT_UNKNOWN"])
        assert preds[0].in_domain is None, "no model exists, so no domain verdict"
        assert preds[0].available is False
        assert preds[0].score is None
        assert "no ligand set" in preds[0].domain_detail["reason"]

    def test_no_shared_bits_is_reported(self, ligand_frame):
        """A scored prediction with negligible similarity is genuinely out of domain.

        Unlike the uncovered-target case, a score *does* exist here (max Tanimoto 0.0294), so
        `in_domain=False` is a measured verdict rather than a fabricated one. The distinction
        matters: E12 was about `in_domain` on targets with **no** model, not about the value
        for a real but dissimilar prediction.
        """
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        preds = sea.predict("O=[N+]([O-])c1ccc([N+](=O)[O-])cc1", ["TGT_ACh"])
        assert preds[0].available is True, "this prediction does exist; it is just dissimilar"
        assert preds[0].in_domain is False
        assert preds[0].domain_detail["max_similarity"] < 0.3

    def test_card_states_what_it_does_not_compute(self, ligand_frame):
        sea = SEALite.from_frame(ligand_frame, background_size=20, seed=0)
        card = sea.card.to_dict()
        assert "not P(active)" in card["does_not_compute"]
        assert card["calibration_method"].startswith("empirical Gumbel")

    def test_gumbel_mle_recovers_known_parameters(self):
        rng = np.random.default_rng(0)
        mu_true, beta_true = 0.4, 0.08
        sample = mu_true - beta_true * np.log(-np.log(rng.uniform(0.001, 0.999, 20000)))
        mu, beta = _gumbel_mle(sample)
        assert abs(beta - beta_true) < 0.01
        assert abs(mu - mu_true) < 0.02


class TestApplicability:
    def test_similarity_domain_pass_and_fail(self):
        mols = [
            morgan_fingerprint_bits(__import__("rdkit").Chem.MolFromSmiles(s))
            for s in ["c1ccc2[nH]ccc2c1", "c1ccc2[nH]ccc2c1C", "c1ccc2[nH]ccc2c1CC"]
        ]
        domain = SimilarityDomain(np.vstack(mols))
        inside = domain.check(
            morgan_fingerprint_bits(__import__("rdkit").Chem.MolFromSmiles("c1ccc2[nH]ccc2c1CCC"))
        )
        outside = domain.check(
            morgan_fingerprint_bits(
                __import__("rdkit").Chem.MolFromSmiles("O=[N+]([O-])c1ccc([N+](=O)[O-])cc1")
            )
        )
        assert inside.verdict == "pass"
        assert outside.verdict == "fail"

    def test_descriptor_domain_flags_extrapolation(self):
        rng = np.random.default_rng(0)
        train = rng.normal(0, 1, (200, 5))
        domain = DescriptorDomain(train, pass_at=6.0, borderline_at=4.0)
        inside = domain.check(np.zeros(5))
        outside = domain.check(np.full(5, 30.0))
        assert inside.verdict == "pass"
        assert outside.verdict == "fail"

    def test_ensemble_disagreement_domain(self):
        domain = EnsembleDisagreementDomain()
        assert domain.check([0.81, 0.79, 0.80]).verdict == "pass"
        assert domain.check([0.1, 0.9]).verdict == "fail"
        assert domain.check([0.5]).verdict == "unavailable"

    def test_any_failure_makes_out_of_domain(self):
        checks = [
            SimilarityDomain.__new__(SimilarityDomain),
        ]
        from np_core.models.applicability import DomainCheck

        result = assess_applicability([
            DomainCheck("similarity", 0.8, 0.45, "pass", "ok"),
            DomainCheck("descriptor_distance", 20.0, 6.0, "fail", "far away"),
        ])
        assert result.in_domain is False
        assert result.failed_checks == ["descriptor_distance"]

    def test_no_available_checks_yields_none_not_true(self):
        from np_core.models.applicability import DomainCheck

        result = assess_applicability([
            DomainCheck("similarity", None, 0.45, "unavailable", "no data"),
        ])
        assert result.in_domain is None


class TestEnsemble:
    def _pred(self, model_id: str, score: float, kind: str = "z_score", in_domain=True):
        return Prediction(
            model_id=model_id, model_version="1", target_id="T",
            score=score, score_kind=kind, in_domain=in_domain,
        )

    def _fitted(self, model_ids=("a",), seed=0, n=400):
        """Fit on features produced by the model's own builder — no hand-made columns."""
        rng = np.random.default_rng(seed)
        m = EnsembleMetaModel(model_ids=list(model_ids))
        rows = []
        y = []
        for i in range(n):
            truth = int(rng.integers(0, 2))
            preds = {
                mid: Prediction(
                    model_id=mid, model_version="1", target_id="T",
                    score=float(truth + rng.normal(0, 0.6)), score_kind="z_score",
                    in_domain=True,
                )
                for mid in model_ids
            }
            x, names, _ = m.build_features(
                target_id="T", predictions=preds,
                context={"n_training_ligands": 50, "target_family": "gpcr"},
            )
            rows.append(x)
            y.append(truth)
        m.fit(np.array(rows), np.array(y, dtype=float), feature_names=names)
        return m

    def test_fit_and_predict_shape(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (500, 6))
        y = (X[:, 0] + X[:, 1] > 0).astype(float)
        names = [f"f{i}" for i in range(6)]
        m = EnsembleMetaModel(model_ids=["a", "b"]).fit(X, y, feature_names=names)
        p = m.predict_proba(X)
        assert p.shape == (500,)
        assert np.all((p >= 0) & (p <= 1))
        assert m.coef is not None and len(m.coef) == 6

    def test_stacking_learns_a_signal_and_beats_average(self):
        """A stacker must beat a naive average when one model is unreliable."""
        rng = np.random.default_rng(1)
        n = 4000
        truth = rng.integers(0, 2, n)
        good = np.clip(truth * 0.7 + 0.15 + rng.normal(0, 0.1, n), 0, 1)
        bad = np.clip(rng.uniform(0, 1, n), 0, 1)  # pure noise
        X = np.column_stack([good, bad, np.ones(n), np.zeros(n), np.ones(n)])
        names = ["good_score", "bad_score", "good_present", "bad_present", "spread"]
        m = EnsembleMetaModel(model_ids=["good", "bad"]).fit(X[:3000], truth[:3000], feature_names=names)
        p = m.predict_proba(X[3000:])
        from sklearn.metrics import roc_auc_score

        stack_auc = roc_auc_score(truth[3000:], p)
        avg_auc = roc_auc_score(truth[3000:], (good[3000:] + bad[3000:]) / 2)
        assert stack_auc > avg_auc + 0.02

    def test_feature_shape_is_consistent_between_build_and_fit(self):
        m = self._fitted()
        x, names, _ = m.build_features(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={"n_training_ligands": 10},
        )
        assert len(names) == len(m.coef)
        assert m.predict_proba(x[None, :]).shape == (1,)

    def test_abstains_on_large_disagreement(self):
        m = self._fitted(model_ids=("a", "b"))
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 6.0), "b": self._pred("b", 0.0, "probability")},
            context={"n_training_ligands": 100, "target_family": "gpcr", "max_similarity_to_ligands": 0.7},
            abstain_spread=0.02,
        )
        assert res.abstain is True
        assert "disagree" in (res.abstain_reason or "")

    def test_abstains_on_a_validated_domain_exclusion(self):
        """Phase 3.2: the gate keys on `domain_gate_eligible`, not on the old boolean.

        Phase 3.2.1 (R9) tightened this further: the caller's boolean is now a *claim* that must
        agree with the authoritative predicate on `(tier, validation_status)`. This test
        supplies the full consistent evidence, because a bare `domain_gate_eligible=True` with
        no tier is exactly the forgeable input R9 rejects — see
        `test_a_forged_eligible_flag_does_not_withhold`.
        """
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={
                "n_training_ligands": 10,
                "domain_gate_eligible": True,
                "domain_tier": "out_of_domain",
                "domain_validation_status": "validated",
            },
        )
        assert res.abstain is True

    def test_a_forged_eligible_flag_does_not_withhold(self):
        """R9: `eligible=True` without supporting evidence must not withhold.

        Measured before the fix: a caller could withhold an ensemble by asserting eligibility
        the tier and status in the same context did not support — with `tier="in_domain"`, with
        `status="unvalidated"`, or with no tier at all. That made the caller a second policy
        boundary above the authoritative one.
        """
        m = self._fitted()
        for forged in (
            {"domain_gate_eligible": True, "domain_tier": "in_domain",
             "domain_validation_status": "validated"},
            {"domain_gate_eligible": True, "domain_tier": "out_of_domain",
             "domain_validation_status": "unvalidated"},
            {"domain_gate_eligible": True},
        ):
            res = m.combine(
                target_id="T",
                predictions={"a": self._pred("a", 1.0)},
                context={"n_training_ligands": 10, **forged},
            )
            assert res.abstain is False, (
                f"a forged gate withheld the ensemble: {forged}"
            )

    def test_deprecated_domain_boolean_alone_does_not_abstain(self):
        """An unvalidated `in_domain=False` must not withhold the ensemble.

        Measured before Phase 3.2: base model presented the score with a domain warning while
        the ensemble refused, because one boolean carried the observation, its validation
        status and the publication decision at once.
        """
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={"n_training_ligands": 10, "applicability_in_domain": False},
        )
        assert res.abstain is False, (
            "an unvalidated out-of-domain observation must warn, not withhold"
        )

    def test_abstains_without_training_ligands(self):
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={"n_training_ligands": 0},
        )
        assert res.abstain is True
        assert "zero training ligands" in (res.abstain_reason or "")

    def test_abstains_when_the_ligand_count_is_missing_not_zero(self):
        """A missing manifest entry is not "zero ligands" and must say so."""
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={},  # n_training_ligands absent entirely
        )
        assert res.abstain is True
        assert "no ligand count is recorded" in (res.abstain_reason or "")
        assert res.feature_values["n_training_ligands_missing"] == 1.0

    def test_ensemble_never_claims_probability_without_a_fitted_calibrator(self):
        """A logistic output over clipped z-scores is not a calibrated probability."""
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.5)},
            context={"n_training_ligands": 100},
        )
        assert res.score_kind == "raw"

        calibrated = self._fitted()
        calibrated.calibration = {"method": "isotonic", "ece": 0.031}
        res2 = calibrated.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.5)},
            context={"n_training_ligands": 100},
        )
        assert res2.score_kind == "probability"

    def test_single_model_uncertainty_is_none_not_a_floor(self):
        """With one model there is no disagreement to measure."""
        m = self._fitted(model_ids=("a",))
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0)},
            context={"n_training_ligands": 100},
        )
        assert res.abstain is False
        assert res.uncertainty is None
        assert res.uncertainty_kind is None

    def test_two_models_produce_an_agreement_index(self):
        m = self._fitted(model_ids=("a", "b"))
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.0), "b": self._pred("b", 1.2)},
            context={"n_training_ligands": 100},
        )
        assert res.uncertainty is not None
        assert res.uncertainty_kind == "agreement_index"

    def test_contributions_keep_raw_score_and_kind(self):
        m = self._fitted()
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 3.4, "z_score")},
            context={"n_training_ligands": 50},
        )
        c = res.contributions[0]
        assert c.raw_score == 3.4
        assert c.raw_kind == "z_score"
        assert c.calibrated_score is not None

    def test_unavailable_prediction_is_never_treated_as_a_zero(self):
        """A model with no coverage says nothing — it does not say "0.0".

        Regression: both base adapters returned `score=0.0, in_domain=False` for a target
        they had not been fitted for. The ensemble consumed those zeros and produced a
        confident-looking 0.047 for DRD2, a target with 14 measured records. Absence was
        being rendered as a number.
        """
        m = self._fitted(model_ids=("a", "b"))
        unavailable = Prediction(
            model_id="b", model_version="1", target_id="T",
            score=0.0, score_kind="probability", in_domain=False, available=False,
            notes="target not covered",
        )
        res = m.combine(
            target_id="T",
            predictions={"a": self._pred("a", 1.5), "b": unavailable},
            context={"n_training_ligands": 120, "target_family": "gpcr"},
        )
        b_contribution = next(c for c in res.contributions if c.model_id == "b")
        assert b_contribution.raw_score is None
        assert b_contribution.calibrated_score is None
        assert "not covered" in (b_contribution.note or "")
        # The feature vector records it as absent, not as score 0.
        assert res.feature_values["m_b_present"] == 0.0
        assert res.feature_values["n_models_present"] == 1.0

    def test_ensemble_abstains_when_no_model_has_coverage(self):
        m = self._fitted(model_ids=("a",))
        res = m.combine(
            target_id="T",
            predictions={
                "a": Prediction(
                    model_id="a", model_version="1", target_id="T",
                    score=0.0, score_kind="probability", in_domain=False, available=False,
                )
            },
            context={"n_training_ligands": 50},
        )
        assert res.abstain is True
        assert res.ensemble_score is None
        assert "coverage" in (res.abstain_reason or "")

    def test_serialisation_round_trip_preserves_predictions(self):
        rng = np.random.default_rng(2)
        X = rng.normal(0, 1, (300, 4))
        y = (X[:, 0] > 0).astype(float)
        m = EnsembleMetaModel(model_ids=["a"]).fit(X, y, feature_names=["a", "b", "c", "d"])
        p1 = m.predict_proba(X[:10])
        m2 = EnsembleMetaModel.from_dict(m.to_dict())
        p2 = m2.predict_proba(X[:10])
        assert np.allclose(p1, p2)

    def test_feature_importance_is_reported(self):
        rng = np.random.default_rng(3)
        X = rng.normal(0, 1, (300, 3))
        y = (X[:, 0] > 0).astype(float)
        m = EnsembleMetaModel(model_ids=["a"]).fit(X, y, feature_names=["strong", "weak", "noise"])
        imp = m.feature_importance()
        assert abs(imp["strong"]) > abs(imp["noise"])


class TestUnavailableAdapter:
    def test_deferred_model_is_inspectable_not_silent(self):
        card = ModelCard(
            model_id="drugban", version="0.0.0", task="target_classification",
            display_name="DrugBAN", family=None, computes="DTA", does_not_compute="efficacy",
            feature_set_version="n/a", training_dataset_id=None, training_n_rows=None,
            training_n_targets=None, calibration_method=None, uncertainty_method=None,
            applicability_method=None, hardware="gpu", dependencies=("torch",),
            license="MIT (code), weights unclear", citation="Bai et al. 2023",
        )
        adapter = UnavailableAdapter(card, "integration not implemented", "GPU + torch")
        info = adapter.describe()
        assert info["available"] is False
        assert info["unavailable_reason"] == "integration not implemented"
        assert info["unavailable_requirement"] == "GPU + torch"
        with pytest.raises(RuntimeError):
            adapter.predict("CCO", ["T"])

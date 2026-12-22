"""Applicability domain tiers and structured abstention.

Phase 3 findings B1/B2/B5. The model card claimed an applicability domain and per-prediction
uncertainty; the serving code returned `in_domain=None`, `uncertainty=None`. These tests pin
the implementation, and specifically pin the *refusals*: a missing signal must not be reported
as "in domain", and a threshold must not be silently inherited from a model card.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.models.abstention import (
    POLICY_VERSION,
    AbstentionPolicy,
    AbstentionReason,
)
from np_core.models.domain_tiers import (
    DEFAULT_THRESHOLDS,
    TIER_IN,
    TIER_MARGINAL,
    TIER_OUT,
    TIER_UNKNOWN,
    ApplicabilityDomain,
    DomainSignals,
    DomainThresholds,
)


def domain_with(**thresholds) -> ApplicabilityDomain:
    base = dict(
        max_similarity_low=0.35,
        max_similarity_high=0.55,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        source="test",
    )
    base.update(thresholds)
    return ApplicabilityDomain(thresholds=DomainThresholds(**base))


# ---------------------------------------------------------------------------
# 1. The tier reflects the signals
# ---------------------------------------------------------------------------


def test_high_similarity_is_in_domain():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.8, n_positives=200))
    assert v.tier == TIER_IN
    assert v.in_domain is True


def test_low_similarity_is_out_of_domain():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.1, n_positives=200))
    assert v.tier == TIER_OUT
    assert v.in_domain is False


def test_middle_similarity_is_marginal():
    """`marginal` is reported as a distinct tier and is **not** in-domain.

    Phase 3.1 briefly flipped `in_domain` to `True` for `marginal`, to stop contradicting
    `applicability.assess_applicability` (which returns `True` for `borderline`). That was the
    wrong direction: `in_domain` feeds the ensemble's abstain gate, so it silently converted
    "the ensemble abstains" into "the ensemble publishes" — measured 1 → 6 published scores of
    120 pairs on the shipped artifacts. A consistency fix must not loosen a safety gate.

    The two modules still answer differently, and that difference is now *documented* rather
    than reconciled by weakening the stricter one: this module keys on `tier` (which the
    policy uses), while `applicability.py` reports a coarser pass/fail for the profile summary.
    """
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.45, n_positives=200))
    assert v.tier == TIER_MARGINAL
    assert v.in_domain is False, (
        "marginal must not become in-domain: it feeds the ensemble abstain gate"
    )


def test_marginal_does_not_loosen_the_ensemble_gate():
    """The property the flip would have broken, pinned directly."""
    from np_core.models.domain_tiers import DomainVerdict, DEFAULT_THRESHOLDS

    marginal = DomainVerdict(
        tier=TIER_MARGINAL, reasons=[], signals=DomainSignals(), thresholds=DEFAULT_THRESHOLDS
    )
    # `EnsembleMetaModel.combine` abstains when context["applicability_in_domain"] is False,
    # and that context is filled from this property. If marginal were True, the ensemble would
    # publish a score for a compound at the edge of the training distribution.
    assert marginal.in_domain is False


def test_out_of_domain_stays_false():
    """Aligning must not make `out_of_domain` permissive."""
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.10, n_positives=200))
    assert v.tier == TIER_OUT
    assert v.in_domain is False


def test_worst_axis_wins():
    """A compound is only in-domain if every measured axis agrees."""
    d = domain_with()
    v = d.judge(
        DomainSignals(max_similarity=0.9, descriptor_z=5.0, n_positives=200)
    )
    assert v.tier == TIER_OUT
    assert "descriptor_z" in v.triggered_by


def test_extreme_descriptor_alone_can_exclude():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.95, descriptor_z=4.0, n_positives=200))
    assert v.tier == TIER_OUT


def test_novel_scaffold_makes_it_marginal():
    d = domain_with()
    v = d.judge(
        DomainSignals(max_similarity=0.9, scaffold_novel=True, n_positives=200)
    )
    assert v.tier == TIER_MARGINAL
    assert "scaffold_novel" in v.triggered_by


def test_few_positives_makes_it_marginal():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.9, n_positives=10))
    assert v.tier == TIER_MARGINAL
    assert "n_positives" in v.triggered_by


# ---------------------------------------------------------------------------
# 2. A missing signal is never "fine"
# ---------------------------------------------------------------------------


def test_missing_similarity_is_unknown_not_in_domain():
    """The defect this guards: `in_domain=None` was indistinguishable from `True` downstream."""
    d = domain_with()
    v = d.judge(DomainSignals(n_positives=200))
    assert v.tier == TIER_UNKNOWN
    assert v.in_domain is None


def test_unknown_is_not_false_either():
    """None means "not determined"; reporting it as False would be a different lie."""
    d = domain_with()
    v = d.judge(DomainSignals())
    assert v.in_domain is None
    assert v.tier == TIER_UNKNOWN


def test_missing_signals_are_listed():
    d = ApplicabilityDomain()  # no ligand sets, no descriptor stats
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CCO")
    signals = d.signals_for(mol, "TGT_NOT_BUILT")
    assert signals.max_similarity is None
    assert any("max_similarity" in m for m in signals.missing)
    assert any("descriptor_z" in m for m in signals.missing)


def test_verdict_explains_itself():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.1, n_positives=200))
    assert v.reasons
    assert any("Tanimoto" in r for r in v.reasons)
    payload = v.to_dict()
    assert payload["interpretation"]
    assert payload["thresholds"]["source"] == "test"


# ---------------------------------------------------------------------------
# 3. Thresholds carry their provenance
# ---------------------------------------------------------------------------


def test_default_thresholds_are_marked_unvalidated():
    """A default must not be mistaken for a measurement."""
    assert "NOT validated" in DEFAULT_THRESHOLDS.source


def test_thresholds_serialise_with_source():
    d = domain_with()
    v = d.judge(DomainSignals(max_similarity=0.5))
    assert v.to_dict()["thresholds"]["source"] == "test"


# ---------------------------------------------------------------------------
# 4. Real computation against a real ligand set
# ---------------------------------------------------------------------------


def test_signals_against_a_real_ligand_set():
    """A molecule identical to a training ligand must score similarity 1.0."""
    ligands = {"TGT_A": ["c1ccccc1", "Cc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"]}
    d = ApplicabilityDomain.from_ligand_sets(ligands)
    from rdkit import Chem

    mol = Chem.MolFromSmiles("c1ccccc1")
    signals = d.signals_for(mol, "TGT_A", n_positives=100)
    assert signals.max_similarity == pytest.approx(1.0, abs=1e-6)
    assert signals.n_ligands_compared == 3
    assert signals.scaffold_novel is False


def test_unrelated_molecule_has_lower_similarity():
    ligands = {"TGT_A": ["c1ccccc1", "Cc1ccccc1"]}
    d = ApplicabilityDomain.from_ligand_sets(ligands)
    from rdkit import Chem

    near = d.signals_for(Chem.MolFromSmiles("c1ccccc1"), "TGT_A")
    far = d.signals_for(Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCC(=O)O"), "TGT_A")
    assert far.max_similarity < near.max_similarity


def test_domain_from_training_frame_measures_descriptor_distribution():
    from rdkit import Chem

    rng = np.random.default_rng(0)
    smiles = ["c1ccccc1", "Cc1ccccc1", "CC(=O)O", "CCO", "CCN", "c1ccncc1"]
    from np_core.chem.descriptors import compute_descriptors

    rows = []
    for i, s in enumerate(smiles * 5):
        mol = Chem.MolFromSmiles(s)
        d = compute_descriptors(mol)
        rows.append(
            {
                "target_id": "TGT_A",
                "compound_key": f"IK:{i}",
                "canonical_smiles": s,
                **{k: v for k, v in d.items()},
            }
        )
    frame = pd.DataFrame(rows)
    dom = ApplicabilityDomain.from_training_frame(frame)
    assert dom.descriptor_stats
    signals = dom.signals_for(Chem.MolFromSmiles("c1ccccc1"), "TGT_A", n_positives=10)
    assert signals.descriptor_z is not None
    assert signals.descriptor_axis is not None


# ---------------------------------------------------------------------------
# 5. Abstention policy
# ---------------------------------------------------------------------------


def test_unsupported_target_abstains():
    policy = AbstentionPolicy()
    a = policy.evaluate(available=False, score=None, in_domain=False)
    assert a.abstained
    assert a.reason is AbstentionReason.UNSUPPORTED_TARGET


def test_out_of_domain_withholds_the_score_only_when_validated():
    """Phase 3.1 §5: withholding is gated on the threshold's validation status.

    This test previously asserted that *any* out-of-domain tier abstains. That was the
    behaviour §5 removes: the domain thresholds were marked provisional and their validation
    set is confounded, so withholding a score on them reported a limitation the project had
    not measured. Both halves are asserted here so neither can regress silently.
    """
    policy = AbstentionPolicy()

    validated = policy.evaluate(
        available=True, score=0.9, in_domain=False, domain_tier=TIER_OUT,
        domain_validation_status="validated",
    )
    assert validated.abstained
    assert validated.reason is AbstentionReason.OUT_OF_DOMAIN

    provisional = policy.evaluate(
        available=True, score=0.9, in_domain=False, domain_tier=TIER_OUT,
        domain_validation_status="provisional",
    )
    assert not provisional.abstained, "a provisional threshold must not withhold"
    assert provisional.detail["domain_warning"]

    unknown = policy.evaluate(
        available=True, score=0.9, in_domain=False, domain_tier=TIER_OUT,
        domain_validation_status=None,
    )
    assert not unknown.abstained, "an unknown status must not be read as validated"
    assert unknown.detail["domain_warning"]


def test_marginal_is_a_warning_by_default():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=0.9, in_domain=False, domain_tier=TIER_MARGINAL,
        calibrated=True, n_positives=200,
    )
    assert not a.abstained
    assert a.detail["domain_tier"] == TIER_MARGINAL


def test_marginal_can_be_configured_to_abstain():
    policy = AbstentionPolicy(abstain_on_marginal=True)
    a = policy.evaluate(
        available=True, score=0.9, in_domain=False, domain_tier=TIER_MARGINAL,
        calibrated=True, n_positives=200,
    )
    assert a.abstained


def test_insufficient_training_data_abstains():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=0.9, in_domain=True, domain_tier=TIER_IN,
        n_positives=5, calibrated=True,
    )
    assert a.abstained
    assert a.reason is AbstentionReason.INSUFFICIENT_TRAINING_DATA


def test_uncalibrated_output_abstains():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=0.9, in_domain=True, domain_tier=TIER_IN,
        n_positives=200, calibrated=False,
    )
    assert a.abstained
    assert a.reason is AbstentionReason.UNCALIBRATED_OUTPUT


def test_execution_failure_is_reported_as_a_failure():
    """A defect must not be presented as a limitation."""
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=None, in_domain=None, execution_error="ValueError: shape"
    )
    assert a.abstained
    assert a.reason is AbstentionReason.EXECUTION_FAILURE
    assert "ValueError" in a.detail["error"]


def test_failure_takes_precedence_over_unsupported_target():
    """If something broke, say that — even if the target is also uncovered."""
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=False, score=None, in_domain=None, execution_error="boom"
    )
    assert a.reason is AbstentionReason.EXECUTION_FAILURE


def test_invalid_input_is_its_own_reason():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=None, in_domain=None, invalid_input="unparseable SMILES"
    )
    assert a.reason is AbstentionReason.INVALID_INPUT


def test_unsupported_endpoint_is_its_own_reason():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=0.5, in_domain=True, endpoint_ok=False
    )
    assert a.reason is AbstentionReason.UNSUPPORTED_ENDPOINT


def test_good_prediction_is_not_abstained():
    policy = AbstentionPolicy()
    a = policy.evaluate(
        available=True, score=0.7, in_domain=True, domain_tier=TIER_IN,
        n_positives=200, calibrated=True,
    )
    assert not a.abstained
    assert a.reason is None


def test_abstention_serialises_with_policy_version():
    a = AbstentionPolicy().evaluate(available=False, score=None, in_domain=False)
    payload = a.to_dict()
    assert payload["policy_version"] == POLICY_VERSION
    assert payload["reason"] == "unsupported_target"


def test_every_reason_is_reachable():
    """No reason should be dead code — each must be producible by some input."""
    policy = AbstentionPolicy(abstain_on_marginal=True)
    seen = set()

    seen.add(policy.evaluate(available=False, score=None, in_domain=False).reason)
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=True, domain_tier=TIER_IN,
            n_positives=1, calibrated=True,
        ).reason
    )
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=False, domain_tier=TIER_OUT,
            domain_validation_status="validated",
            n_positives=200, calibrated=True,
        ).reason
    )
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=True, domain_tier=TIER_IN,
            n_positives=200, calibrated=False,
        ).reason
    )
    seen.add(policy.evaluate(available=True, score=0.5, in_domain=True, endpoint_ok=False).reason)
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=True, model_compatible=False,
            model_incompatibility="feature width 18 != 16",
        ).reason
    )
    seen.add(
        policy.evaluate(available=True, score=None, in_domain=None, execution_error="x").reason
    )
    seen.add(
        policy.evaluate(available=True, score=None, in_domain=None, invalid_input="y").reason
    )
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=False, domain_tier=TIER_MARGINAL,
            n_positives=200, calibrated=True,
        ).reason
    )
    # Phase 3.3.8: the scientific-validity gate. Before the hold-id fix in
    # `scientific_validity.py` this reason was unreachable — four of the eight held ids did not
    # exist in the registry, so the branch could only fire for the other four and this
    # enumeration never exercised it. It is now reachable and asserted here.
    seen.add(
        policy.evaluate(
            available=True, score=0.5, in_domain=True, domain_tier=TIER_IN,
            n_positives=200, calibrated=True,
            scientific_validity_issue="C3_LABEL_INTEGRITY",
        ).reason
    )

    assert seen == set(AbstentionReason), f"unreachable reasons: {set(AbstentionReason) - seen}"

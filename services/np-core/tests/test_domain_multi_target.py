"""Multi-target applicability references, and abstention gated on validation status.

Two defects, both P1, both invisible from the code alone.

**B-D1 — multi-target ligand associations are lost.** `ApplicabilityDomain.from_training_frame`
deduplicated the training frame by `compound_key` *before* grouping by target, so a compound
measured against several targets kept exactly one of those associations. On the shipped dataset
that collapsed 73 926 unique `(target_id, compound_key)` pairs to 51 116 compounds: 22 810
associations dropped, and all 13 764 multi-target compounds truncated to a single target. A
compound active at HTR2A and DRD2 appeared in one of the two references, so its similarity to
the other target was scored against a reference that did not contain it.

**B-D2 — provisional thresholds caused irreversible abstention.** `evaluate` withheld every
out-of-domain score unconditionally, but the thresholds producing that verdict are marked
provisional and their validation set is confounded
(`docs/validation/model-reliability-and-applicability.md` §2.3). Withholding on an unvalidated
rule presents an unmeasured judgement as a known limitation. Now only an explicit
`validation_status="validated"` may withhold; everything else warns and presents.

These tests pin both, and pin the negative cases too: a "validated" claim with no protocol is
rejected at construction, and an unknown tier is never read as in-domain.
"""

from __future__ import annotations

import pandas as pd
import pytest
from rdkit import Chem

from np_core.chem.descriptors import compute_descriptors
from np_core.models.abstention import AbstentionPolicy, AbstentionReason
from np_core.models.domain_tiers import (
    DEFAULT_THRESHOLDS,
    TIER_IN,
    TIER_MARGINAL,
    TIER_OUT,
    TIER_UNKNOWN,
    VALIDATION_PROVISIONAL,
    VALIDATION_UNVALIDATED,
    VALIDATION_VALIDATED,
    ApplicabilityDomain,
    DomainSignals,
    DomainThresholds,
    normalize_validation_status,
)

# ---------------------------------------------------------------------------
# Fixtures: a small frame where the target-compound structure is known by hand
# ---------------------------------------------------------------------------

#: Four compounds. SHARED_1 is active at all three targets, SHARED_2 at two, and
#: SOLO_A / SOLO_B at one each. Scaffolds differ per compound so the scaffold sets are
#: target-specific in a way the test can predict.
COMPOUNDS: dict[str, str] = {
    "IK:SHARED1": "c1ccc2c(c1)nc1ccccc1n2",          # acridine-like, two fused rings
    "IK:SHARED2": "c1ccc(cc1)-c1ccncc1",              # biphenyl/pyridine
    "IK:SOLO_A": "c1ccncc1",                          # pyridine only
    "IK:SOLO_B": "C1CCN(CC1)Cc1ccccc1",               # piperidine-benzyl
}

#: (compound_key, targets it is measured against). Deliberately overlapping.
PAIRS: list[tuple[str, str]] = [
    ("IK:SHARED1", "TGT_A"),
    ("IK:SHARED1", "TGT_B"),
    ("IK:SHARED1", "TGT_C"),
    ("IK:SHARED2", "TGT_A"),
    ("IK:SHARED2", "TGT_B"),
    ("IK:SOLO_A", "TGT_A"),
    ("IK:SOLO_B", "TGT_C"),
]


def build_frame() -> pd.DataFrame:
    """The frame as the pipeline produces it: one row per (target, compound) measurement."""
    rows = []
    for i, (compound_key, target_id) in enumerate(PAIRS):
        smiles = COMPOUNDS[compound_key]
        desc = compute_descriptors(Chem.MolFromSmiles(smiles))
        rows.append(
            {
                "evidence_id": f"EV_{i}",
                "compound_key": compound_key,
                "target_id": target_id,
                "canonical_smiles": smiles,
                **desc,
            }
        )
    return pd.DataFrame(rows)


def expected_counts() -> dict[str, int]:
    """Independently computed per-target ligand counts, straight from the pair list."""
    counts: dict[str, int] = {}
    for _compound_key, target_id in PAIRS:
        counts[target_id] = counts.get(target_id, 0) + 1
    return counts


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return build_frame()


@pytest.fixture(scope="module")
def domain(frame: pd.DataFrame) -> ApplicabilityDomain:
    return ApplicabilityDomain.from_training_frame(frame)


# ---------------------------------------------------------------------------
# 1. B-D1: a multi-target compound appears in every target's reference
# ---------------------------------------------------------------------------


def test_shared_compound_is_in_every_target_reference(domain: ApplicabilityDomain):
    """The defect: SHARED_1 is active at three targets and must be in all three references."""
    smiles = COMPOUNDS["IK:SHARED1"]
    for target_id in ("TGT_A", "TGT_B", "TGT_C"):
        assert domain.has_ligand(target_id, smiles), (
            f"{target_id}'s ligand reference is missing a compound measured against it"
        )


def test_two_target_compound_is_in_both_references(domain: ApplicabilityDomain):
    smiles = COMPOUNDS["IK:SHARED2"]
    assert domain.has_ligand("TGT_A", smiles)
    assert domain.has_ligand("TGT_B", smiles)
    # ...and not in a target it was never measured against.
    assert not domain.has_ligand("TGT_C", smiles)


def test_single_target_compound_stays_in_its_own_reference(domain: ApplicabilityDomain):
    assert domain.has_ligand("TGT_A", COMPOUNDS["IK:SOLO_A"])
    assert not domain.has_ligand("TGT_B", COMPOUNDS["IK:SOLO_A"])
    assert not domain.has_ligand("TGT_C", COMPOUNDS["IK:SOLO_A"])


def test_n_ligand_pairs_counts_pairs_not_compounds(domain: ApplicabilityDomain):
    """The pair count is the unit the reference is built from, so it must not be deduplicated."""
    assert domain.n_ligand_pairs == len(PAIRS) == 7
    assert len(COMPOUNDS) == 4
    assert domain.n_ligand_pairs > len(COMPOUNDS)


def test_reference_fingerprint_is_stable_and_content_addressed(frame: pd.DataFrame):
    """Two builds of the same frame agree; a frame missing an association does not."""
    first = ApplicabilityDomain.from_training_frame(frame)
    second = ApplicabilityDomain.from_training_frame(frame)
    assert first.reference_fingerprint == second.reference_fingerprint
    assert first.reference_fingerprint.startswith("sha256:")

    # Drop SHARED_2's TGT_B association: the reference really is different, and says so.
    reduced = frame[
        ~((frame["compound_key"] == "IK:SHARED2") & (frame["target_id"] == "TGT_B"))
    ]
    third = ApplicabilityDomain.from_training_frame(reduced)
    assert third.reference_fingerprint != first.reference_fingerprint
    assert third.n_ligand_pairs == len(PAIRS) - 1


def test_reference_fingerprint_ignores_row_order(frame: pd.DataFrame):
    """A fingerprint that changed with row order could not prove anything across runs."""
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    assert (
        ApplicabilityDomain.from_training_frame(shuffled).reference_fingerprint
        == ApplicabilityDomain.from_training_frame(frame).reference_fingerprint
    )


# ---------------------------------------------------------------------------
# 2. Reference counts equal independently computed grouped counts
# ---------------------------------------------------------------------------


def test_reference_counts_match_grouped_counts(domain: ApplicabilityDomain):
    expected = expected_counts()
    assert set(domain.target_ids) == set(expected)
    for target_id, n in expected.items():
        assert domain.n_ligands_for(target_id) == n, (
            f"{target_id}: reference holds {domain.n_ligands_for(target_id)} ligands, "
            f"grouped count is {n}"
        )


def test_total_reference_ligands_equal_pair_count(domain: ApplicabilityDomain):
    assert sum(domain.n_ligands_for(t) for t in domain.target_ids) == len(PAIRS)


def test_duplicate_measurement_of_same_pair_does_not_inflate_the_reference(frame: pd.DataFrame):
    """Two assays of the same compound against the same target are still one ligand."""
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    dom = ApplicabilityDomain.from_training_frame(doubled)
    assert dom.n_ligands_for("TGT_A") == expected_counts()["TGT_A"]


def test_descriptor_stats_are_global_over_compounds(frame: pd.DataFrame):
    """Descriptors do not depend on target, so a multi-target compound must count once."""
    dom = ApplicabilityDomain.from_training_frame(frame)
    unique_compounds = frame.drop_duplicates(subset=["compound_key"])
    expected_mean = float(unique_compounds["mw"].mean())
    mu, _sd = dom.descriptor_stats["mw"]
    assert mu == pytest.approx(expected_mean, rel=1e-9)

    # The confounded alternative — computing over rows — gives a different mean, because
    # SHARED_1 is counted three times and SOLO_A once.
    row_mean = float(frame["mw"].mean())
    assert mu != pytest.approx(row_mean, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Scaffold references are target-specific
# ---------------------------------------------------------------------------


def test_scaffold_references_are_target_specific(domain: ApplicabilityDomain):
    from np_core.chem.scaffold import murcko_scaffold

    scaffolds_a = domain.scaffolds_for("TGT_A")
    scaffolds_b = domain.scaffolds_for("TGT_B")
    scaffolds_c = domain.scaffolds_for("TGT_C")

    assert scaffolds_a and scaffolds_b and scaffolds_c
    # TGT_B was measured against the two shared compounds only.
    assert scaffolds_b == {
        murcko_scaffold(Chem.MolFromSmiles(COMPOUNDS["IK:SHARED1"])),
        murcko_scaffold(Chem.MolFromSmiles(COMPOUNDS["IK:SHARED2"])),
    }
    # TGT_C has SHARED_1 and SOLO_B, so its set is not TGT_A's or TGT_B's.
    assert scaffolds_c != scaffolds_a
    assert scaffolds_c != scaffolds_b
    assert murcko_scaffold(Chem.MolFromSmiles(COMPOUNDS["IK:SOLO_B"])) in scaffolds_c
    assert murcko_scaffold(Chem.MolFromSmiles(COMPOUNDS["IK:SOLO_B"])) not in scaffolds_a


def test_scaffold_novelty_is_judged_against_the_multi_target_reference(
    domain: ApplicabilityDomain,
):
    """A shared compound must not look scaffold-novel at the target it was dropped from."""
    shared = Chem.MolFromSmiles(COMPOUNDS["IK:SHARED1"])
    for target_id in ("TGT_A", "TGT_B", "TGT_C"):
        signals = domain.signals_for(shared, target_id)
        assert signals.scaffold_novel is False, (
            f"{target_id} reports a scaffold-novel query for a compound in its own reference"
        )
        assert signals.max_similarity == pytest.approx(1.0, abs=1e-6)


def test_unknown_target_reports_missing_signal_not_in_domain(domain: ApplicabilityDomain):
    signals = domain.signals_for(Chem.MolFromSmiles("CCO"), "TGT_NOT_TRAINED")
    assert signals.max_similarity is None
    assert signals.scaffold_novel is None
    assert any("max_similarity" in m for m in signals.missing)
    # The descriptor axis is still measured for an untrained target, and it says "far".
    # Worst-axis-wins therefore gives out_of_domain, not unknown: only a *missing* signal
    # produces unknown, and reporting out-of-domain here is the conservative reading.
    assert signals.descriptor_z is not None
    assert domain.judge(signals).tier == TIER_OUT


def test_all_signals_missing_is_unknown_not_in_domain():
    """With no axis measurable there is no verdict — and unknown is not in-domain."""
    bare = ApplicabilityDomain()  # no ligand sets, no descriptor stats
    signals = bare.signals_for(Chem.MolFromSmiles("CCO"), "TGT_NOT_TRAINED")
    assert signals.max_similarity is None
    assert signals.descriptor_z is None
    assert len(signals.missing) >= 2
    verdict = bare.judge(signals)
    assert verdict.tier == TIER_UNKNOWN
    assert verdict.in_domain is None


# ---------------------------------------------------------------------------
# 4. validation_status is enforced at construction and survives serialisation
# ---------------------------------------------------------------------------


def test_validated_status_without_protocol_raises():
    with pytest.raises(ValueError, match="validation_protocol"):
        DomainThresholds(
            max_similarity_low=0.2,
            max_similarity_high=0.45,
            descriptor_z_high=3.0,
            descriptor_z_low=2.0,
            min_positives_for_reliable=50,
            validation_status=VALIDATION_VALIDATED,
            validated_population="CNS ChEMBL v1, scaffold-held-out",
        )


def test_validated_status_without_population_raises():
    with pytest.raises(ValueError, match="validated_population"):
        DomainThresholds(
            max_similarity_low=0.2,
            max_similarity_high=0.45,
            descriptor_z_high=3.0,
            descriptor_z_low=2.0,
            min_positives_for_reliable=50,
            validation_status=VALIDATION_VALIDATED,
            validation_protocol="scaffold 5-fold, AUC per tier",
        )


def test_validated_status_with_empty_strings_raises():
    """An empty string is not a protocol. Whitespace is not a population."""
    with pytest.raises(ValueError):
        DomainThresholds(
            max_similarity_low=0.2,
            max_similarity_high=0.45,
            descriptor_z_high=3.0,
            descriptor_z_low=2.0,
            min_positives_for_reliable=50,
            validation_status=VALIDATION_VALIDATED,
            validation_protocol="   ",
            validated_population="  ",
        )


def test_validated_status_with_both_fields_is_accepted():
    t = DomainThresholds(
        max_similarity_low=0.2,
        max_similarity_high=0.45,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        validation_status=VALIDATION_VALIDATED,
        validation_protocol="scaffold 5-fold, per-tier AUC on held-out scaffolds",
        validated_population="CNS ChEMBL v1 actives + property_matched negatives",
    )
    assert t.is_validated


def test_unknown_status_string_raises():
    """A typo must not silently become 'not validated' or, worse, 'validated'."""
    with pytest.raises(ValueError, match="validation_status"):
        DomainThresholds(
            max_similarity_low=0.2,
            max_similarity_high=0.45,
            descriptor_z_high=3.0,
            descriptor_z_low=2.0,
            min_positives_for_reliable=50,
            validation_status="valid",
        )


def test_default_thresholds_are_not_validated():
    assert DEFAULT_THRESHOLDS.validation_status == VALIDATION_UNVALIDATED
    assert DEFAULT_THRESHOLDS.is_validated is False


def test_validation_status_survives_to_dict_round_trip():
    original = DomainThresholds(
        max_similarity_low=0.2,
        max_similarity_high=0.45,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        source="calibrated",
        validation_status=VALIDATION_PROVISIONAL,
        validation_protocol="sweep over 49 pairs, single split (confounded negatives)",
        validated_population="CNS ChEMBL v1",
    )
    payload = original.to_dict()
    assert payload["validation_status"] == VALIDATION_PROVISIONAL
    assert payload["validation_protocol"] == original.validation_protocol
    assert payload["validated_population"] == original.validated_population

    # Reconstruct from the serialised form, the way a joblib/JSON round-trip does.
    restored = DomainThresholds(
        **{k: v for k, v in payload.items() if k != "validation_status"},
        validation_status=payload["validation_status"],
    )
    assert restored == original
    assert restored.to_dict() == payload


def test_validation_status_reaches_the_verdict():
    """A tier must not travel without the status of the rule that produced it."""
    t = DomainThresholds(
        max_similarity_low=0.35,
        max_similarity_high=0.55,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        validation_status=VALIDATION_PROVISIONAL,
        validation_protocol="pending",
        validated_population="CNS ChEMBL v1",
    )
    verdict = ApplicabilityDomain(thresholds=t).judge(DomainSignals(max_similarity=0.1))
    assert verdict.tier == TIER_OUT
    assert verdict.validation_status == VALIDATION_PROVISIONAL
    assert verdict.to_dict()["validation_status"] == VALIDATION_PROVISIONAL
    assert verdict.to_dict()["thresholds"]["validation_status"] == VALIDATION_PROVISIONAL


def test_normalize_validation_status_never_promotes():
    """Missing or unrecognised input is 'unknown', never a permissive default."""
    assert normalize_validation_status(None) == "unknown"
    assert normalize_validation_status("") == "unknown"
    assert normalize_validation_status("VALIDATED ") == VALIDATION_VALIDATED
    assert normalize_validation_status("valid") == "unknown"
    assert normalize_validation_status("provisional") == VALIDATION_PROVISIONAL


# ---------------------------------------------------------------------------
# 5. B-D2: abstention is gated on validation status
# ---------------------------------------------------------------------------


def _evaluate(policy: AbstentionPolicy, **overrides):
    kwargs = dict(
        available=True,
        score=0.87,
        in_domain=False,
        domain_tier=TIER_OUT,
        n_positives=200,
        calibrated=True,
    )
    kwargs.update(overrides)
    return policy.evaluate(**kwargs)


def test_provisional_out_of_domain_does_not_abstain_but_warns():
    decision = _evaluate(AbstentionPolicy(), domain_validation_status=VALIDATION_PROVISIONAL)
    assert decision.abstained is False
    assert decision.reason is None
    assert decision.detail["domain_tier"] == TIER_OUT
    assert decision.detail["domain_validation_status"] == VALIDATION_PROVISIONAL
    assert decision.detail["domain_warning"]
    assert "provisional" in decision.detail["domain_warning"]
    assert decision.detail["domain_abstention_withheld"] is True


def test_unvalidated_out_of_domain_does_not_abstain_but_warns():
    decision = _evaluate(AbstentionPolicy(), domain_validation_status=VALIDATION_UNVALIDATED)
    assert decision.abstained is False
    assert decision.detail["domain_warning"]
    assert "unvalidated" in decision.detail["domain_warning"]


def test_missing_validation_status_does_not_abstain_but_warns():
    """`None` means unknown, and unknown is not a licence to withhold."""
    decision = _evaluate(AbstentionPolicy(), domain_validation_status=None)
    assert decision.abstained is False
    assert decision.detail["domain_warning"]
    assert "unknown" in decision.detail["domain_warning"]


def test_validated_out_of_domain_does_abstain():
    decision = _evaluate(AbstentionPolicy(), domain_validation_status=VALIDATION_VALIDATED)
    assert decision.abstained is True
    assert decision.reason is AbstentionReason.OUT_OF_DOMAIN
    assert decision.rule == "out_of_domain"
    assert decision.detail["domain_rule_validated"] is True


def test_validated_out_of_domain_respects_the_policy_switch():
    """Validation makes abstention *permitted*, not mandatory."""
    policy = AbstentionPolicy(abstain_on_out_of_domain=False)
    decision = _evaluate(policy, domain_validation_status=VALIDATION_VALIDATED)
    assert decision.abstained is False
    assert decision.detail["domain_warning"] is None


def test_detail_always_carries_the_three_domain_fields():
    for status in (None, VALIDATION_UNVALIDATED, VALIDATION_PROVISIONAL, VALIDATION_VALIDATED):
        decision = _evaluate(AbstentionPolicy(), domain_validation_status=status)
        for key in ("domain_tier", "domain_validation_status", "domain_warning"):
            assert key in decision.detail, f"{key} missing for status={status!r}"

    # ...including on the early-exit paths, which are not about the domain at all.
    failure = AbstentionPolicy().evaluate(
        available=True,
        score=None,
        in_domain=None,
        execution_error="ValueError: shape",
        domain_validation_status=VALIDATION_PROVISIONAL,
    )
    assert failure.detail["error"] == "ValueError: shape"
    assert failure.detail["domain_validation_status"] == VALIDATION_PROVISIONAL


# ---------------------------------------------------------------------------
# 6. Unknown tier is never in-domain
# ---------------------------------------------------------------------------


def test_unknown_tier_is_never_treated_as_in_domain():
    verdict = ApplicabilityDomain().judge(DomainSignals())
    assert verdict.tier == TIER_UNKNOWN
    assert verdict.in_domain is None
    assert verdict.in_domain is not True


def test_unknown_tier_does_not_abstain_but_warns():
    decision = AbstentionPolicy().evaluate(
        available=True,
        score=0.87,
        in_domain=None,
        domain_tier=TIER_UNKNOWN,
        domain_validation_status=VALIDATION_VALIDATED,
        n_positives=200,
        calibrated=True,
    )
    assert decision.abstained is False
    assert decision.detail["domain_known"] is False
    assert decision.detail["domain_warning"]
    assert "not evidence" in decision.detail["domain_warning"]


def test_unknown_tier_is_not_reported_as_in_domain_by_the_policy():
    """Even validated, an undetermined tier must not read as a clean pass."""
    decision = AbstentionPolicy().evaluate(
        available=True,
        score=0.87,
        in_domain=None,
        domain_tier=TIER_UNKNOWN,
        domain_validation_status=VALIDATION_VALIDATED,
        n_positives=200,
        calibrated=True,
    )
    assert decision.detail["domain_tier"] != TIER_IN
    assert decision.detail["domain_warning"] is not None


def test_unrecognised_tier_is_undetermined_not_in_domain():
    decision = AbstentionPolicy().evaluate(
        available=True,
        score=0.87,
        in_domain=None,
        domain_tier="probably_fine",
        domain_validation_status=VALIDATION_VALIDATED,
        n_positives=200,
        calibrated=True,
    )
    assert decision.abstained is False
    assert decision.detail["domain_known"] is False
    assert "unrecognised" in decision.detail["domain_warning"]


def test_in_domain_validated_produces_no_warning():
    decision = AbstentionPolicy().evaluate(
        available=True,
        score=0.87,
        in_domain=True,
        domain_tier=TIER_IN,
        domain_validation_status=VALIDATION_VALIDATED,
        n_positives=200,
        calibrated=True,
    )
    assert decision.abstained is False
    assert decision.detail["domain_warning"] is None


def test_marginal_still_warns_and_does_not_abstain_by_default():
    decision = AbstentionPolicy().evaluate(
        available=True,
        score=0.87,
        in_domain=False,
        domain_tier=TIER_MARGINAL,
        domain_validation_status=VALIDATION_VALIDATED,
        n_positives=200,
        calibrated=True,
    )
    assert decision.abstained is False
    assert decision.detail["domain_warning"]
    assert "edge of the applicability domain" in decision.detail["domain_warning"]


# ---------------------------------------------------------------------------
# 7. Non-domain reasons are unaffected by domain validation status
# ---------------------------------------------------------------------------


def test_other_reasons_still_abstain_regardless_of_validation_status():
    policy = AbstentionPolicy()
    cases = {
        AbstentionReason.UNSUPPORTED_TARGET: dict(available=False, score=None),
        AbstentionReason.INSUFFICIENT_TRAINING_DATA: dict(n_positives=3),
        AbstentionReason.UNCALIBRATED_OUTPUT: dict(calibrated=False),
        AbstentionReason.UNSUPPORTED_ENDPOINT: dict(endpoint_ok=False),
        AbstentionReason.EXECUTION_FAILURE: dict(execution_error="boom"),
        AbstentionReason.INVALID_INPUT: dict(invalid_input="bad SMILES"),
        AbstentionReason.MODEL_INCOMPATIBLE: dict(
            model_compatible=False, model_incompatibility="feature width 18 != 16"
        ),
    }
    for expected, overrides in cases.items():
        decision = _evaluate(
            policy, domain_validation_status=VALIDATION_PROVISIONAL, **overrides
        )
        assert decision.abstained is True, f"{expected} stopped abstaining"
        assert decision.reason is expected


# ---------------------------------------------------------------------------
# 8. The two defects together, on the frame that shows both
# ---------------------------------------------------------------------------


def test_multi_target_reference_and_provisional_thresholds_agree(frame: pd.DataFrame):
    """A shared compound scored at every target it was measured against, end to end."""
    provisional = DomainThresholds(
        max_similarity_low=0.35,
        max_similarity_high=0.55,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        source="test",
        validation_status=VALIDATION_PROVISIONAL,
        validation_protocol="single confounded split",
        validated_population="test frame",
    )
    dom = ApplicabilityDomain.from_training_frame(frame, thresholds=provisional)
    policy = AbstentionPolicy()
    shared = Chem.MolFromSmiles(COMPOUNDS["IK:SHARED1"])

    for target_id in ("TGT_A", "TGT_B", "TGT_C"):
        signals = dom.signals_for(shared, target_id, n_positives=200)
        verdict = dom.judge(signals)
        assert verdict.tier == TIER_IN, (
            f"{target_id}: a compound in this target's own reference judged {verdict.tier}"
        )
        decision = policy.evaluate(
            available=True,
            score=0.91,
            in_domain=verdict.in_domain,
            domain_tier=verdict.tier,
            domain_validation_status=verdict.validation_status,
            n_positives=200,
            calibrated=True,
        )
        assert decision.abstained is False

    # And a genuinely novel compound is flagged, but not silenced, under provisional rules.
    novel = Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCC(=O)O")
    signals = dom.signals_for(novel, "TGT_B", n_positives=200)
    verdict = dom.judge(signals)
    assert verdict.tier in (TIER_OUT, TIER_MARGINAL)
    decision = policy.evaluate(
        available=True,
        score=0.12,
        in_domain=verdict.in_domain,
        domain_tier=verdict.tier,
        domain_validation_status=verdict.validation_status,
        n_positives=200,
        calibrated=True,
    )
    assert decision.abstained is False
    assert decision.detail["domain_warning"]

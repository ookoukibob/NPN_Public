"""Evidence-model tests: the invariants that keep predictions and measurements apart."""

from __future__ import annotations

import pytest

from np_core.evidence import (
    ABSTAIN_THRESHOLD,
    DIMENSION_WEIGHTS,
    AssayContext,
    AssayTechnique,
    ComputationalEvidence,
    Endpoint,
    EvidenceKind,
    ExperimentalEvidence,
    LiteratureAssertion,
    Mechanism,
    Qualifier,
    SourceAttribution,
    assess_evidence,
    compound_key,
    find_conflicts,
    make_evidence_id,
)


def make_record(
    *,
    value: float = 10.0,
    qualifier: Qualifier = Qualifier.EXACT,
    technique: AssayTechnique = AssayTechnique.RADIOLIGAND_BINDING,
    mechanism: Mechanism = Mechanism.BINDING_ONLY,
    target_organism: str | None = "Homo sapiens",
    group: str = "DOC1",
    source: str = "chembl",
    endpoint: Endpoint = Endpoint.KI,
    confidence: int | None = 8,
    validity: str | None = None,
    flags: tuple[str, ...] = (),
) -> ExperimentalEvidence:
    return ExperimentalEvidence(
        evidence_id=make_evidence_id("t", str(value), group, technique.value),
        compound_id="IK:TEST",
        target_id="TGT_HTR2A_HUMAN",
        endpoint=endpoint,
        value=value,
        unit="nM",
        qualifier=qualifier,
        mechanism=mechanism,
        assay=AssayContext(
            technique=technique,
            target_organism=target_organism,
        ),
        attribution=SourceAttribution(
            source=source,
            source_name=source.title(),
            record_id=str(abs(hash((value, group))) % 100000),
            license_notice="CC BY-SA 3.0",
        ),
        replication_group=group,
        data_validity_comment=validity,
    )


class TestIdentity:
    def test_inchikey_identity(self):
        assert compound_key("RYYVLZVUVIJVGH-UHFFFAOYSA-N", "Cn1cnc2c1c(=O)n(C)c(=O)n2C") == (
            "IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N"
        )

    def test_smiles_fallback_is_prefixed_so_spaces_cannot_collide(self):
        key = compound_key(None, "CCO")
        assert key.startswith("CS:")
        assert compound_key(None, "CCO") == key

    def test_evidence_id_is_deterministic(self):
        a = make_evidence_id("chembl", "123", "TGT_X")
        b = make_evidence_id("chembl", "123", "TGT_X")
        assert a == b
        assert a != make_evidence_id("chembl", "124", "TGT_X")


class TestKindsAreDisjoint:
    def test_experimental_and_computational_have_different_fields(self):
        exp = make_record()
        comp = ComputationalEvidence(
            evidence_id="EV_c",
            compound_id="IK:TEST",
            target_id="TGT_HTR2A_HUMAN",
            model_id="sea_lite",
            model_version="1.0.0",
            task="target_classification",
            score=1.7,
            score_kind="z_score",
        )
        assert exp.kind is EvidenceKind.EXPERIMENTAL
        assert comp.kind is EvidenceKind.COMPUTATIONAL
        exp_keys = set(exp.to_dict())
        comp_keys = set(comp.to_dict())
        # A model score has no assay, no unit, no replication group.
        assert "assay" in exp_keys and "assay" not in comp_keys
        assert "replication_group" in exp_keys and "replication_group" not in comp_keys
        assert "unit" in exp_keys and "unit" not in comp_keys

    def test_literature_assertion_is_its_own_kind(self):
        la = LiteratureAssertion(
            evidence_id="EV_l",
            compound_id="IK:TEST",
            target_id="TGT_HTR2A_HUMAN",
            assertion="compound acts as a partial agonist at 5-HT2A",
            mechanism=Mechanism.PARTIAL_AGONIST,
            quote="…",
        )
        assert la.kind is EvidenceKind.LITERATURE_ASSERTION
        assert "assay" not in la.to_dict()

    def test_missing_uncertainty_is_none_not_zero(self):
        comp = ComputationalEvidence(
            evidence_id="EV_c", compound_id="c", target_id="t",
            model_id="m", model_version="1", task="x",
            score=0.5, score_kind="probability",
        )
        assert comp.uncertainty is None
        assert comp.to_dict()["uncertainty"] is None


class TestAssessment:
    def test_binding_claim_scores_well_with_binding_data(self):
        records = [make_record(value=v, group=f"DOC{i}") for i, v in enumerate([5.0, 7.0, 9.0])]
        a = assess_evidence(records, mechanism=Mechanism.BINDING_ONLY)
        assert a.evidence_strength > 0.5
        assert a.is_probability is False
        assert a.n_independent == 3
        names = {d.name for d in a.dimensions}
        assert names == set(DIMENSION_WEIGHTS)

    def test_agonist_claim_from_binding_data_abstains(self):
        """The core scientific invariant: binding cannot become efficacy."""
        records = [make_record(value=v, group=f"D{i}") for i, v in enumerate([5.0, 6.0])]
        a = assess_evidence(records, mechanism=Mechanism.AGONIST)
        assert a.abstain is True
        assert "cannot be promoted" in (a.abstain_reason or "")

    def test_agonist_claim_with_functional_data_does_not_abstain(self):
        records = [
            make_record(value=v, group=f"D{i}", technique=AssayTechnique.FUNCTIONAL_CAMP,
                        mechanism=Mechanism.AGONIST, endpoint=Endpoint.EC50)
            for i, v in enumerate([5.0, 6.0, 7.0])
        ]
        a = assess_evidence(records, mechanism=Mechanism.AGONIST)
        assert a.abstain is False
        direct = next(d for d in a.dimensions if d.name == "directness")
        assert direct.score == 1.0

    def test_no_records_abstains_with_reason(self):
        a = assess_evidence([], mechanism=Mechanism.BINDING_ONLY)
        assert a.abstain is True
        assert a.n_records == 0
        assert a.abstain_reason

    def test_duplicate_extractions_do_not_create_replication(self):
        # Five rows, one publication.
        many = [make_record(value=10.0 + i, group="SAME") for i in range(5)]
        rep = next(d for d in assess_evidence(many, mechanism=Mechanism.BINDING_ONLY).dimensions
                   if d.name == "reproducibility")
        assert rep.inputs["n_groups"] == 1
        assert rep.inputs["row_inflation_factor"] == 5.0
        assert rep.score < 0.5

    def test_independent_publications_raise_reproducibility(self):
        one = [make_record(value=10.0, group="A")]
        three = [make_record(value=10.0, group=g) for g in ("A", "B", "C")]
        s1 = next(d for d in assess_evidence(one, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "reproducibility").score
        s3 = next(d for d in assess_evidence(three, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "reproducibility").score
        assert s3 > s1

    def test_contradicting_records_lower_the_score(self):
        supporting = [make_record(value=10.0, group="A"), make_record(value=12.0, group="B")]
        contradicting = [make_record(value=9000.0, group="C")]
        without = assess_evidence(supporting, mechanism=Mechanism.BINDING_ONLY)
        with_contra = assess_evidence(
            supporting, mechanism=Mechanism.BINDING_ONLY, contradicting=contradicting
        )
        assert with_contra.evidence_strength < without.evidence_strength
        assert with_contra.contradicts == 1

    def test_source_validity_comment_reduces_method_quality(self):
        clean = [make_record(value=10.0, group="A")]
        flagged = [make_record(value=10.0, group="A", validity="Aggregation suspected")]
        q1 = next(d for d in assess_evidence(clean, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "method_quality").score
        q2 = next(d for d in assess_evidence(flagged, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "method_quality").score
        assert q2 < q1

    def test_censored_values_lower_method_quality(self):
        exact = [make_record(value=10.0, group="A")]
        censored = [make_record(value=10000.0, group="A", qualifier=Qualifier.GREATER_THAN)]
        q1 = next(d for d in assess_evidence(exact, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "method_quality").score
        q2 = next(d for d in assess_evidence(censored, mechanism=Mechanism.BINDING_ONLY).dimensions
                  if d.name == "method_quality").score
        assert q2 < q1

    def test_non_human_species_reduces_biological_relevance(self):
        human = [make_record(value=10.0, group="A", target_organism="Homo sapiens")]
        rat = [make_record(value=10.0, group="A", target_organism="Rattus norvegicus")]
        h = next(d for d in assess_evidence(human, mechanism=Mechanism.BINDING_ONLY).dimensions
                 if d.name == "biological_relevance").score
        r = next(d for d in assess_evidence(rat, mechanism=Mechanism.BINDING_ONLY).dimensions
                 if d.name == "biological_relevance").score
        assert h > r

    def test_strength_is_bounded(self):
        records = [make_record(value=1.0 * i, group=f"D{i}") for i in range(1, 12)]
        a = assess_evidence(records, mechanism=Mechanism.BINDING_ONLY)
        assert 0.0 <= a.evidence_strength <= 1.0
        assert a.is_probability is False

    def test_weights_are_declared_and_sum_to_one(self):
        assert abs(sum(DIMENSION_WEIGHTS.values()) - 1.0) < 1e-9
        assert ABSTAIN_THRESHOLD > 0

    def test_unassessable_dimension_is_none_and_excluded(self):
        """A dimension that cannot be assessed must not be a fabricated neutral.

        Regression: `directness` returned 0.30 for an unspecified mechanism and
        `consistency` returned 0.5 for "not assessable", and both entered the weighted
        composite at full weight as if measured.
        """
        records = [make_record(value=5.0, group="A")]
        a = assess_evidence(records, mechanism=None)
        direct = next(d for d in a.dimensions if d.name == "directness")
        cons = next(d for d in a.dimensions if d.name == "consistency")
        assert direct.score is None
        assert cons.score is None
        assert direct.inputs.get("excluded") is True
        assert any("excluded" in n for n in a.notes)
        # The composite must still be computable from the dimensions that were scored.
        assert 0.0 <= a.evidence_strength <= 1.0

    def test_weights_renormalise_over_scored_dimensions_only(self):
        records = [make_record(value=5.0, group="A"), make_record(value=6.0, group="B")]
        with_mech = assess_evidence(records, mechanism=Mechanism.BINDING_ONLY)
        without = assess_evidence(records, mechanism=None)
        # Both are computable; neither is zero just because a dimension dropped out.
        assert with_mech.evidence_strength > 0
        assert without.evidence_strength > 0
        # And they differ, because directness is a real signal.
        assert with_mech.evidence_strength != without.evidence_strength

    def test_single_record_does_not_claim_neutral_consistency(self):
        records = [make_record(value=5.0, group="A")]
        a = assess_evidence(records, mechanism=Mechanism.BINDING_ONLY)
        cons = next(d for d in a.dimensions if d.name == "consistency")
        assert cons.score is None
        assert "cannot agree or disagree" in cons.rationale


class TestConflicts:
    def test_same_endpoint_disagreement_is_a_conflict(self):
        rows = [make_record(value=5.0, group="A"), make_record(value=500.0, group="B")]
        groups = find_conflicts(rows, fold_threshold=10.0)
        assert len(groups) == 1
        assert groups[0].fold_range == pytest.approx(100.0)
        assert "no average is computed" in groups[0].note

    def test_different_endpoints_are_not_a_conflict(self):
        rows = [
            make_record(value=5.0, endpoint=Endpoint.KD),
            make_record(value=5000.0, endpoint=Endpoint.IC50),
        ]
        assert find_conflicts(rows) == []

    def test_close_values_are_not_a_conflict(self):
        rows = [make_record(value=5.0, group="A"), make_record(value=6.0, group="B")]
        assert find_conflicts(rows, fold_threshold=10.0) == []

    def test_conflict_keeps_every_value(self):
        rows = [make_record(value=v, group=f"D{i}") for i, v in enumerate([1.0, 100.0, 10000.0])]
        groups = find_conflicts(rows)
        assert len(groups) == 1
        assert len(groups[0].records) == 3

    def test_censored_value_does_not_inflate_the_fold_range(self):
        """A `>217 nM` bound must not be paired with an exact 0.16 nM as "1356-fold".

        Regression: haloperidol at DRD2 reported a 1356.2-fold Ki spread, computed from
        12 exact values plus one `>217 nM` bound. Treating the bound as an exact 217
        states a ratio the data does not support.
        """
        rows = [make_record(value=0.16, group="A"), make_record(value=0.44, group="B")]
        bound = make_record(value=217.0, group="C", qualifier=Qualifier.GREATER_THAN)
        groups = find_conflicts(rows + [bound])
        assert groups, "the combination of exact values and a contradicting bound is a conflict"
        g = groups[0]
        assert g.fold_range_is_lower_bound is True
        assert g.fold_range < 1356.0
        assert "lower bound" in g.note or "cannot both describe" in g.note

    def test_pure_bound_group_is_flagged_as_bound_only(self):
        rows = [
            make_record(value=10.0, group="A", qualifier=Qualifier.LESS_THAN),
            make_record(value=1000.0, group="B", qualifier=Qualifier.GREATER_THAN),
        ]
        groups = find_conflicts(rows)
        assert len(groups) == 1
        assert groups[0].fold_range_is_lower_bound is True
        assert "no exact value exists" in groups[0].note

    def test_exact_agreement_without_bounds_is_not_flagged_as_bound(self):
        rows = [make_record(value=5.0, group="A"), make_record(value=500.0, group="B")]
        groups = find_conflicts(rows)
        assert len(groups) == 1
        assert groups[0].fold_range_is_lower_bound is False

"""Mechanism-graph tests: epistemic status must never be laundered by composition."""

from __future__ import annotations

import pytest

from np_core.mechanism import (
    STATUS_RANK,
    MechanismEdge,
    MechanismGraph,
    build_backbone,
    link_compound_evidence,
    link_compound_predictions,
)
from np_core.evidence import (
    AssayContext,
    AssayTechnique,
    Endpoint,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    SourceAttribution,
    make_evidence_id,
)


def edge(
    edge_id: str,
    src: str,
    dst: str,
    status: str,
    *,
    src_kind: str = "compound",
    dst_kind: str = "target",
) -> MechanismEdge:
    return MechanismEdge(
        edge_id=edge_id,
        source_node=src,
        source_kind=src_kind,
        relation="rel",
        target_node=dst,
        target_kind=dst_kind,
        epistemic_status=status,  # type: ignore[arg-type]
    )


class TestGraphBasics:
    def test_add_and_count(self):
        g = MechanismGraph()
        g.add(edge("e1", "a", "b", "curated"))
        assert len(g) == 1
        assert g.status_counts() == {"curated": 1}

    def test_unknown_status_is_rejected(self):
        g = MechanismGraph()
        with pytest.raises(ValueError):
            g.add(edge("e1", "a", "b", "certain"))

    def test_no_cycles_are_followed(self):
        g = MechanismGraph()
        g.add(edge("e1", "a", "b", "curated"))
        g.add(edge("e2", "b", "a", "curated"))
        paths = g.paths_from("a")
        for p in paths:
            assert len(set(p.nodes)) == len(p.nodes)


class TestEpistemicPropagation:
    def test_single_hypothesis_edge_makes_the_path_a_hypothesis(self):
        g = MechanismGraph()
        g.add(edge("e1", "cmpd", "TGT", "experimental"))
        g.add(edge("e2", "TGT", "system", "curated", src_kind="target",
                   dst_kind="neurotransmitter_system"))
        g.add(edge("e3", "system", "phenotype", "hypothesis",
                   src_kind="neurotransmitter_system", dst_kind="phenotype"))
        paths = g.paths_from("cmpd")
        longest = max(paths, key=lambda p: len(p.edges))
        assert longest.weakest_status == "hypothesis"
        assert "hypothesis edge" in longest.caveat

    def test_all_experimental_path_still_carries_a_caveat(self):
        g = MechanismGraph()
        g.add(edge("e1", "cmpd", "TGT", "experimental"))
        g.add(edge("e2", "TGT", "phenotype", "experimental", src_kind="target",
                   dst_kind="phenotype"))
        paths = g.paths_from("cmpd")
        p = [x for x in paths if len(x.edges) == 2][0]
        assert p.weakest_status == "experimental"
        assert "not a single experiment" in p.caveat

    def test_no_path_is_ever_claimed_to_support_a_conclusion(self):
        g = build_backbone()
        g.add(edge("e1", "cmpd", "TGT_HTR2A_HUMAN", "computational"))
        for p in g.paths_from("cmpd"):
            assert p.supports_conclusion is False

    def test_status_rank_is_ordered(self):
        assert STATUS_RANK["experimental"] > STATUS_RANK["curated"] > (
            STATUS_RANK["computational"]
        ) > STATUS_RANK["hypothesis"]


class TestBackbone:
    def test_backbone_contains_all_three_layers(self):
        g = build_backbone()
        kinds = set()
        for e in g.edges:
            kinds.add(e.source_kind)
            kinds.add(e.target_kind)
        assert {"target", "neurotransmitter_system", "cellular_process", "phenotype"} <= kinds

    def test_backbone_has_no_experimental_edges(self):
        g = build_backbone()
        assert "experimental" not in g.status_counts()

    def test_backbone_phenotype_edges_are_hypotheses(self):
        g = build_backbone()
        for e in g.edges:
            if e.target_kind == "phenotype":
                assert e.epistemic_status == "hypothesis"

    def test_known_target_resolves_to_its_system(self):
        g = build_backbone()
        downstream = g.downstream_nodes("TGT_HTR2A_HUMAN")
        assert "serotonergic" in downstream.get("neurotransmitter_system", set())


class TestCompoundLinks:
    def test_prediction_edge_is_computational_and_carries_model_identity(self):
        g = MechanismGraph()
        link_compound_predictions(
            g,
            compound_id="IK:TEST",
            target_predictions=[
                {
                    "target_id": "TGT_HTR2A_HUMAN",
                    "model_id": "sea_lite",
                    "model_version": "1.0.0",
                    "score": 2.1,
                    "score_kind": "z_score",
                    "in_domain": True,
                }
            ],
        )
        e = g.edges[0]
        assert e.epistemic_status == "computational"
        assert e.evidence["model_id"] == "sea_lite"
        assert "not a measurement" in e.confidence_statement

    def test_evidence_edge_is_experimental_and_carries_source(self):
        g = MechanismGraph()
        rec = ExperimentalEvidence(
            evidence_id=make_evidence_id("x"),
            compound_id="IK:TEST",
            target_id="TGT_HTR2A_HUMAN",
            endpoint=Endpoint.KI,
            value=5.0,
            unit="nM",
            qualifier=Qualifier.EXACT,
            mechanism=Mechanism.BINDING_ONLY,
            assay=AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING),
            attribution=SourceAttribution(
                source="chembl", source_name="ChEMBL", record_id="1"
            ),
        )
        link_compound_evidence(g, compound_id="IK:TEST", evidence_records=[rec])
        e = g.edges[0]
        assert e.epistemic_status == "experimental"
        assert e.evidence["source"] == "chembl"
        assert e.evidence["value"] == 5.0

    def test_a_target_with_both_kinds_keeps_two_distinct_edges(self):
        """Prediction and measurement must not merge into one stronger claim."""
        g = MechanismGraph()
        link_compound_predictions(
            g,
            compound_id="IK:TEST",
            target_predictions=[{"target_id": "T", "model_id": "m", "model_version": "1",
                                 "score": 1.0, "score_kind": "z_score"}],
        )
        rec = ExperimentalEvidence(
            evidence_id=make_evidence_id("y"), compound_id="IK:TEST", target_id="T",
            endpoint=Endpoint.KI, value=5.0, unit="nM", qualifier=Qualifier.EXACT,
            mechanism=Mechanism.BINDING_ONLY,
            assay=AssayContext(technique=AssayTechnique.RADIOLIGAND_BINDING),
            attribution=SourceAttribution(source="chembl", source_name="ChEMBL", record_id="2"),
        )
        link_compound_evidence(g, compound_id="IK:TEST", evidence_records=[rec])
        statuses = {e.epistemic_status for e in g.edges}
        assert statuses == {"computational", "experimental"}

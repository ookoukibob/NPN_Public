"""CNS mechanism graph — compound → target → signalling → system → process → hypothesis.

Every edge is typed by its epistemic status, and the status is *never* upgraded by
composition. A path of four curated edges is still a curated path, not an
experimental finding; a path that contains one computational edge is labelled as
containing one. The graph therefore cannot launder uncertainty: the weakest edge
on a path determines what the path can support.

Edge kinds
----------
``experimental``    measured relationship (e.g. this compound inhibits this enzyme)
``curated``         a database's or review's assertion about biology
``computational``   a model's prediction
``hypothesis``      reasoned, unproven

Why SQLite and not a graph database
-----------------------------------
The graph has thousands of edges with a handful of node types; the traversals we
actually perform are bounded (depth ≤ 5) and always start from one compound. A
recursive walk in Python over an in-memory adjacency map answers those in
microseconds. A Neo4j deployment would add an operational service, a second backup
story, and a licence question, for no analytical capability this workload needs.
Recorded as a decision, not an oversight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

EpistemicStatus = Literal["experimental", "curated", "computational", "hypothesis"]

STATUS_RANK: dict[str, int] = {
    "experimental": 4,
    "curated": 3,
    "computational": 2,
    "hypothesis": 1,
}

NODE_KINDS = (
    "compound",
    "target",
    "signalling",
    "neurotransmitter_system",
    "cellular_process",
    "neural_circuit",
    "phenotype",
)


@dataclass(frozen=True)
class MechanismEdge:
    edge_id: str
    source_node: str
    source_kind: str
    relation: str
    target_node: str
    target_kind: str
    epistemic_status: EpistemicStatus
    evidence: dict[str, Any] = field(default_factory=dict)
    #: Plain-language statement of exactly how confident this edge licenses us to be.
    confidence_statement: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_node": self.source_node,
            "source_kind": self.source_kind,
            "relation": self.relation,
            "target_node": self.target_node,
            "target_kind": self.target_kind,
            "epistemic_status": self.epistemic_status,
            "evidence": dict(self.evidence),
            "confidence_statement": self.confidence_statement,
        }


@dataclass
class MechanismPath:
    """One traversal from a compound to a downstream node."""

    nodes: list[str]
    edges: list[MechanismEdge]
    weakest_status: str
    supports_conclusion: bool
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [e.to_dict() for e in self.edges],
            "weakest_status": self.weakest_status,
            "supports_conclusion": self.supports_conclusion,
            "caveat": self.caveat,
        }


class MechanismGraph:
    """In-memory typed graph with epistemic-status-preserving traversal."""

    def __init__(self) -> None:
        self._edges: list[MechanismEdge] = []
        self._adjacency: dict[str, list[MechanismEdge]] = {}
        #: Why a link call dropped records, if it dropped any. Silence here would hide a
        #: filter that excluded data.
        self.last_link_note: str | None = None

    def add(self, edge: MechanismEdge) -> None:
        if edge.epistemic_status not in STATUS_RANK:
            raise ValueError(f"unknown epistemic status: {edge.epistemic_status}")
        self._edges.append(edge)
        self._adjacency.setdefault(edge.source_node, []).append(edge)

    def add_many(self, edges: Iterable[MechanismEdge]) -> None:
        for e in edges:
            self.add(e)

    def __len__(self) -> int:
        return len(self._edges)

    @property
    def edges(self) -> list[MechanismEdge]:
        return list(self._edges)

    def status_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self._edges:
            out[e.epistemic_status] = out.get(e.epistemic_status, 0) + 1
        return out

    def paths_from(self, start: str, *, max_depth: int = 4, max_paths: int = 200) -> list[MechanismPath]:
        """Enumerate simple paths, propagating the weakest edge's status."""
        results: list[MechanismPath] = []

        def walk(node: str, nodes: list[str], edges: list[MechanismEdge]) -> None:
            if len(results) >= max_paths:
                return
            if len(edges) >= max_depth:
                return
            for edge in self._adjacency.get(node, []):
                if edge.target_node in nodes:
                    continue
                new_edges = edges + [edge]
                new_nodes = nodes + [edge.target_node]
                weakest = min(new_edges, key=lambda e: STATUS_RANK[e.epistemic_status])
                results.append(
                    MechanismPath(
                        nodes=new_nodes,
                        edges=new_edges,
                        weakest_status=weakest.epistemic_status,
                        supports_conclusion=False,
                        caveat=_caveat_for(new_edges, weakest.epistemic_status),
                    )
                )
                walk(edge.target_node, new_nodes, new_edges)

        walk(start, [start], [])
        # Longest, most informative paths first, but never re-order across statuses.
        results.sort(key=lambda p: (-len(p.edges), -STATUS_RANK[p.weakest_status]))
        return results[:max_paths]

    def downstream_nodes(self, start: str, *, statuses: set[str] | None = None) -> dict[str, set[str]]:
        """All reachable nodes grouped by kind, filtered by allowed edge status."""
        out: dict[str, set[str]] = {}
        frontier = [start]
        seen = {start}
        while frontier:
            node = frontier.pop()
            for edge in self._adjacency.get(node, []):
                if statuses and edge.epistemic_status not in statuses:
                    continue
                out.setdefault(edge.target_kind, set()).add(edge.target_node)
                if edge.target_node not in seen:
                    seen.add(edge.target_node)
                    frontier.append(edge.target_node)
        return out


def _caveat_for(edges: list[MechanismEdge], weakest: str) -> str:
    if any(e.relation == "source_action_annotation_on_binding_measurement" for e in edges):
        return (
            "this path includes a binding-category measurement whose action word is a "
            "source-level annotation, not a functional effect demonstrated by that assay; "
            "the compound-target relationship is a binding observation"
        )
    if weakest == "experimental":
        return (
            "every edge on this path is experimentally established, but the path as a "
            "whole is a chain of separate findings — it is not a single experiment "
            "demonstrating the full causal chain"
        )
    if weakest == "curated":
        return (
            "this path relies on curated biological relationships, which are established "
            "in aggregate but not demonstrated for this compound"
        )
    if weakest == "computational":
        return (
            "this path contains a computational edge; the downstream biology is real but "
            "the link from this compound to it is predicted, not measured"
        )
    return (
        "this path contains a hypothesis edge: it is a proposed mechanism, and the "
        "conclusion it reaches is not supported as a finding"
    )


# ---------------------------------------------------------------------------
# Seeded neuroscience backbone
# ---------------------------------------------------------------------------

#: Curated target → neurotransmitter-system edges. These are uncontroversial
#: textbook relationships, and are marked `curated` with the IUPHAR reference
#: class as provenance, NOT as experimental findings about any compound.
TARGET_SYSTEM_LINKS: list[tuple[str, str, str]] = [
    ("HTR1A", "serotonergic", "5-HT1A is a serotonin receptor"),
    ("HTR2A", "serotonergic", "5-HT2A is a serotonin receptor"),
    ("HTR2C", "serotonergic", "5-HT2C is a serotonin receptor"),
    ("SLC6A4", "serotonergic", "SERT clears synaptic serotonin"),
    ("DRD2", "dopaminergic", "D2 is a dopamine receptor"),
    ("SLC6A3", "dopaminergic", "DAT clears synaptic dopamine"),
    ("SLC6A2", "noradrenergic", "NET clears synaptic noradrenaline"),
    ("ADRA2A", "noradrenergic", "alpha-2A is an autoreceptor on noradrenergic terminals"),
    ("CHRM1", "cholinergic", "M1 is a muscarinic acetylcholine receptor"),
    ("ACHE", "cholinergic", "AChE terminates acetylcholine signalling"),
    ("GABRA1", "gabaergic", "GABA-A alpha-1 mediates fast inhibitory transmission"),
    ("SLC6A1", "gabaergic", "GAT-1 clears synaptic GABA"),
    ("GRIN2B", "glutamatergic", "NR2B-containing NMDA receptors mediate excitatory transmission"),
    ("GRM5", "glutamatergic", "mGlu5 modulates glutamatergic transmission"),
    ("OPRM1", "opioidergic", "mu opioid receptor mediates opioid analgesia"),
    ("CNR1", "endocannabinoid", "CB1 mediates endocannabinoid retrograde signalling"),
    ("ADORA2A", "adenosinergic", "A2A adenosine receptors modulate striatal activity"),
    ("MAOA", "serotonergic", "MAO-A degrades serotonin and noradrenaline"),
    ("MAOB", "dopaminergic", "MAO-B degrades dopamine"),
    ("COMT", "dopaminergic", "COMT degrades catecholamines"),
    ("HRH3", "histaminergic", "H3 is a histamine autoreceptor"),
    ("TAAR1", "dopaminergic", "TAAR1 modulates dopamine neuron activity"),
]

#: Neurotransmitter system → cellular process.
SYSTEM_PROCESS_LINKS: list[tuple[str, str, str]] = [
    ("serotonergic", "synaptic_plasticity", "serotonergic signalling modulates plasticity"),
    ("dopaminergic", "reward_learning", "dopamine encodes reward prediction error"),
    ("noradrenergic", "arousal", "noradrenaline modulates arousal and attention"),
    ("cholinergic", "attention", "acetylcholine supports attentional selection"),
    ("gabaergic", "network_inhibition", "GABAergic transmission shapes network inhibition"),
    ("glutamatergic", "excitatory_transmission", "glutamate is the main excitatory transmitter"),
    ("opioidergic", "pain_modulation", "opioid signalling modulates nociception"),
    ("endocannabinoid", "synaptic_suppression", "endocannabinoids suppress transmitter release"),
    ("adenosinergic", "sleep_pressure", "adenosine accumulates with wakefulness"),
    ("histaminergic", "wakefulness", "histamine promotes wakefulness"),
]

#: Process → phenotypic hypothesis (explicitly hypotheses).
PROCESS_PHENOTYPE_LINKS: list[tuple[str, str, str]] = [
    ("synaptic_plasticity", "antidepressant_like_effect", "plasticity is hypothesised to underlie antidepressant response"),
    ("reward_learning", "motivational_effects", "reward signalling is linked to motivational states"),
    ("arousal", "alertness", "arousal systems modulate alertness"),
    ("attention", "cognitive_enhancement", "attentional systems are targeted for cognitive effects"),
    ("network_inhibition", "anxiolytic_like_effect", "enhanced inhibition is hypothesised to reduce anxiety"),
    ("excitatory_transmission", "seizure_liability", "altered excitatory balance is linked to seizure risk"),
    ("pain_modulation", "analgesia", "nociceptive modulation produces analgesia"),
    ("synaptic_suppression", "appetite_effects", "CB1 signalling modulates appetite"),
    ("sleep_pressure", "sedation", "adenosinergic tone contributes to sedation"),
    ("wakefulness", "insomnia_risk", "histaminergic tone opposes sleep"),
]


def build_backbone() -> MechanismGraph:
    """The curated neuroscience backbone, with every edge's status declared."""
    graph = MechanismGraph()
    for gene, system, note in TARGET_SYSTEM_LINKS:
        graph.add(
            MechanismEdge(
                edge_id=f"E_TGT_{gene}_{system}",
                source_node=f"TGT_{gene}_HUMAN",
                source_kind="target",
                relation="belongs_to_system",
                target_node=system,
                target_kind="neurotransmitter_system",
                epistemic_status="curated",
                evidence={
                    "source": "IUPHAR/BPS Guide to PHARMACOLOGY (nomenclature)",
                    "note": note,
                },
                confidence_statement=(
                    "textbook receptor–transmitter assignment; it says nothing about any "
                    "particular compound's action"
                ),
            )
        )
    for system, process, note in SYSTEM_PROCESS_LINKS:
        graph.add(
            MechanismEdge(
                edge_id=f"E_SYS_{system}_{process}",
                source_node=system,
                source_kind="neurotransmitter_system",
                relation="modulates_process",
                target_node=process,
                target_kind="cellular_process",
                epistemic_status="curated",
                evidence={"note": note, "source": "standard neuroscience review literature"},
                confidence_statement=(
                    "system-level biology, established in aggregate; effect direction and "
                    "magnitude depend on the specific perturbation"
                ),
            )
        )
    for process, phenotype, note in PROCESS_PHENOTYPE_LINKS:
        graph.add(
            MechanismEdge(
                edge_id=f"E_PROC_{process}_{phenotype}",
                source_node=process,
                source_kind="cellular_process",
                relation="hypothesised_to_produce",
                target_node=phenotype,
                target_kind="phenotype",
                epistemic_status="hypothesis",
                evidence={"note": note, "source": "mechanistic hypothesis, not a finding"},
                confidence_statement=(
                    "a hypothesis about a class of drugs, not a prediction for this compound"
                ),
            )
        )
    return graph


def link_compound_predictions(
    graph: MechanismGraph,
    *,
    compound_id: str,
    target_predictions: Iterable[dict[str, Any]],
) -> int:
    """Add compound → target edges from model output, stamped `computational`.

    Target confidence is recorded on the edge; the edge is never upgraded even when
    a target also has experimental evidence — that case produces a *second*,
    separate edge, so both remain visible.
    """
    added = 0
    for pred in target_predictions:
        graph.add(
            MechanismEdge(
                edge_id=f"E_{compound_id}_{pred['target_id']}_comp_{pred.get('model_id','?')}",
                source_node=compound_id,
                source_kind="compound",
                relation="predicted_to_act_on",
                target_node=pred["target_id"],
                target_kind="target",
                epistemic_status="computational",
                evidence={
                    "model_id": pred.get("model_id"),
                    "model_version": pred.get("model_version"),
                    "score": pred.get("score"),
                    "score_kind": pred.get("score_kind"),
                    "in_domain": pred.get("in_domain"),
                },
                confidence_statement=(
                    "a model prediction about this compound; it is not a measurement and "
                    "carries the model's applicability limits"
                ),
            )
        )
        added += 1
    return added


def link_compound_evidence(
    graph: MechanismGraph,
    *,
    compound_id: str,
    evidence_records: Iterable[Any],
    min_value_nM: float | None = None,
) -> int:
    """Add compound → target edges backed by experimental records.

    The potency filter applies **only to molar records**. It previously read
    `if record.unit == "nM": if record.value > threshold`, so a `95 %` inhibition record
    skipped the filter entirely and survived a "≤100 nM" cutoff — comparing a percentage
    against a molar threshold is not a comparison at all. A non-molar record that is asked
    to satisfy a molar filter is now excluded and counted, and the caller can see why.
    """
    added = 0
    skipped_non_molar = 0
    for rec in evidence_records:
        if min_value_nM is not None:
            if getattr(rec, "unit", "") != "nM":
                skipped_non_molar += 1
                continue
            if rec.value > min_value_nM:
                continue
        scope = getattr(rec, "mechanism_scope", "unclassified")
        if scope == "source_action_annotation_only":
            # The assay measured binding; the action word is a source annotation attached to
            # that record, not a functional effect demonstrated by the measurement.
            relation = "source_action_annotation_on_binding_measurement"
            epistemic_status = "experimental"
            confidence_statement = (
                "a binding-category measurement carrying a source-level action annotation; "
                "the annotation is not an agonism, antagonism or enzyme-inhibition effect "
                "demonstrated by this assay"
            )
        elif scope == "binding_observation":
            relation = "experimentally_measured_binding_observation"
            epistemic_status = "experimental"
            confidence_statement = (
                "a reported binding-category measurement; it establishes a binding observation, "
                "not a functional effect"
            )
        elif scope == "functional_effect_supported":
            relation = "experimentally_reported_functional_effect"
            epistemic_status = "experimental"
            confidence_statement = (
                "a functional-assay measurement with an explicit source-supported functional "
                "effect; its strength depends on assay, species and replication"
            )
        elif scope == "functional_effect_unknown":
            relation = "experimentally_measured_functional_effect_unknown"
            epistemic_status = "experimental"
            confidence_statement = (
                "a functional-category measurement whose specific pharmacological effect is "
                "explicitly unknown"
            )
        else:
            relation = "experimentally_reported_observation"
            epistemic_status = "experimental"
            confidence_statement = (
                "a reported measurement without recorded modality/effect semantics; no "
                "functional mechanism is asserted by this edge"
            )
        graph.add(
            MechanismEdge(
                edge_id=f"E_{compound_id}_{rec.target_id}_exp_{rec.evidence_id}",
                source_node=compound_id,
                source_kind="compound",
                relation=relation,
                target_node=rec.target_id,
                target_kind="target",
                epistemic_status=epistemic_status,
                evidence={
                    "evidence_id": rec.evidence_id,
                    "endpoint": rec.endpoint.value,
                    "value": rec.value,
                    "unit": rec.unit,
                    "qualifier": rec.qualifier.value,
                    "mechanism": rec.mechanism.value,
                    "mechanism_scope": scope,
                    "source_action_type": getattr(rec, "source_action_type", None),
                    "target_family": getattr(rec, "target_family", None),
                    "assay_modality": getattr(rec, "assay_modality", None),
                    "functional_effect": getattr(rec, "functional_effect", None),
                    "source": rec.attribution.source if rec.attribution else None,
                    "source_record_id": rec.attribution.record_id if rec.attribution else None,
                },
                confidence_statement=confidence_statement,
            )
        )
        added += 1
    if skipped_non_molar:
        graph.last_link_note = (
            f"{skipped_non_molar} non-molar record(s) were excluded because a molar potency "
            f"filter (≤{min_value_nM} nM) cannot be applied to a percentage or count"
        )
    return added

"""CNS Target Profile — the composition layer.

This is where the pieces are assembled into what the platform actually promises:
given a structure, a profile that separates, visibly and structurally,

    * what was measured (experimental evidence),
    * what was predicted (computational evidence),
    * what is a mechanistic hypothesis (graph paths that end in `hypothesis`),
    * what cannot be said (abstentions, with reasons).

Assembly is deliberately not a merge. Different epistemic kinds never land in the
same array, and no arithmetic ever combines an experimental value with a model
score.

Output shape
------------
A `CNSProfile` is a plain, JSON-serialisable dataclass tree. Every number in it is
traceable to a record id, a model version, or an explicit computation recorded in
`provenance`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from ..chem.descriptors import cns_drug_likeness
from ..chem.standardize import StandardizedStructure
from ..evidence.model import ExperimentalEvidence, Mechanism
from ..evidence.scoring import EvidenceAssessment, assess_evidence, find_conflicts
from ..mechanism.graph import MechanismGraph, build_backbone, link_compound_evidence, link_compound_predictions
from ..models.applicability import (
    ApplicabilityAssessment,
    DomainCheck,
    assess_applicability,
    derive_applicability,
)
from ..models.base import Prediction
from ..models.ensemble import EnsembleResult


@dataclass
class TargetProfile:
    """One target's entry in the compound's CNS profile."""

    target_id: str
    gene_symbol: str
    protein_name: str
    family: str
    subfamily: str
    systems: list[str]
    #: Model predictions, one per contributing model. Never merged into one number.
    predictions: list[Prediction] = field(default_factory=list)
    #: The ensemble verdict, with its own abstention state.
    ensemble: EnsembleResult | None = None
    #: Experimental measurements, verbatim.
    experimental: list[ExperimentalEvidence] = field(default_factory=list)
    #: Multi-dimensional evidence assessment for the best-supported mechanism.
    assessment: EvidenceAssessment | None = None
    #: Quantitative disagreements, preserved.
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    #: Applicability of the predictions for this molecule at this target.
    applicability: ApplicabilityAssessment | None = None
    #: Human-readable statement of what this entry does and does not claim.
    claim: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "gene_symbol": self.gene_symbol,
            "protein_name": self.protein_name,
            "family": self.family,
            "subfamily": self.subfamily,
            "systems": list(self.systems),
            "predictions": [p.to_dict() for p in self.predictions],
            "ensemble": self.ensemble.to_dict() if self.ensemble else None,
            "experimental": [e.to_dict() for e in self.experimental],
            "assessment": self.assessment.to_dict() if self.assessment else None,
            "conflicts": list(self.conflicts),
            "applicability": self.applicability.to_dict() if self.applicability else None,
            "claim": self.claim,
        }


@dataclass
class CNSProfile:
    compound: dict[str, Any]
    cns_descriptors: dict[str, Any]
    targets: list[TargetProfile]
    mechanisms: list[dict[str, Any]]
    abstentions: list[dict[str, Any]]
    provenance: dict[str, Any]
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound": self.compound,
            "cns_descriptors": self.cns_descriptors,
            "targets": [t.to_dict() for t in self.targets],
            "mechanisms": self.mechanisms,
            "abstentions": self.abstentions,
            "provenance": self.provenance,
            "limitations": self.limitations,
        }

    def summary(self, top_n: int = 10) -> dict[str, Any]:
        """Compact ranked view for a UI list. Ranking is by evidence *type* first."""
        def key(t: TargetProfile) -> tuple[int, float]:
            has_exp = 1 if t.experimental else 0
            score = t.ensemble.ensemble_score if (t.ensemble and t.ensemble.ensemble_score is not None) else -1.0
            return (has_exp, score)

        ranked = sorted(self.targets, key=key, reverse=True)[:top_n]
        return {
            "compound": self.compound,
            "cns_descriptors": self.cns_descriptors,
            "top_targets": [
                {
                    "target_id": t.target_id,
                    "gene_symbol": t.gene_symbol,
                    "protein_name": t.protein_name,
                    "family": t.family,
                    "has_experimental_evidence": bool(t.experimental),
                    "experimental_record_count": len(t.experimental),
                    "ensemble_score": t.ensemble.ensemble_score if t.ensemble else None,
                    "ensemble_abstained": bool(t.ensemble.abstain) if t.ensemble else None,
                    "abstain_reason": t.ensemble.abstain_reason if t.ensemble else None,
                    "evidence_strength": t.assessment.evidence_strength if t.assessment else None,
                    "in_domain": t.applicability.in_domain if t.applicability else None,
                }
                for t in ranked
            ],
            "abstention_count": len(self.abstentions),
            "limitations": self.limitations,
        }


def build_profile(
    *,
    structure: StandardizedStructure,
    compound_id: str,
    target_records: list[dict[str, Any]],
    predictions_by_model: dict[str, list[Prediction]],
    ensemble_results: dict[str, EnsembleResult],
    experimental: list[ExperimentalEvidence],
    domain_checks_by_target: dict[str, list[DomainCheck]] | None = None,
    models_used: list[dict[str, Any]] | None = None,
    dataset_manifest: dict[str, Any] | None = None,
) -> CNSProfile:
    """Assemble the profile from already-computed pieces.

    Everything passed in has been computed elsewhere and is echoed unchanged; this
    function performs no inference of its own beyond grouping and assessment.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(structure.canonical_smiles)
    cns = cns_drug_likeness(mol) if mol is not None else {"score": None, "components": {}}

    exp_by_target: dict[str, list[ExperimentalEvidence]] = {}
    for rec in experimental:
        exp_by_target.setdefault(rec.target_id, []).append(rec)

    profiles: list[TargetProfile] = []
    abstentions: list[dict[str, Any]] = []
    mechanisms: list[dict[str, Any]] = []

    graph = build_backbone()
    if experimental:
        link_compound_evidence(graph, compound_id=compound_id, evidence_records=experimental)

    for target in target_records:
        tid = target["target_id"]
        preds = []
        for model_id, plist in predictions_by_model.items():
            for p in plist:
                if p.target_id == tid:
                    preds.append(p)
        ens = ensemble_results.get(tid)
        exp = exp_by_target.get(tid, [])
        conflicts = [c.to_dict() for c in find_conflicts(exp)] if exp else []

        assessment: EvidenceAssessment | None = None
        if exp:
            mechanism = _dominant_mechanism(exp)
            assessment = assess_evidence(
                exp, compound_id=compound_id, target_id=tid, mechanism=mechanism
            )

        app: ApplicabilityAssessment | None = None
        checks = (domain_checks_by_target or {}).get(tid)
        if checks:
            # Caller-supplied checks (e.g. a real Tanimoto / Mahalanobis measurement) win.
            app = assess_applicability(checks)
        elif preds:
            app = derive_applicability(preds)

        claim = _claim_statement(preds, ens, exp, assessment)
        profiles.append(
            TargetProfile(
                target_id=tid,
                gene_symbol=target["gene_symbol"],
                protein_name=target["protein_name"],
                family=target["family"],
                subfamily=target["subfamily"],
                systems=list(target.get("systems", [])),
                predictions=preds,
                ensemble=ens,
                experimental=exp,
                assessment=assessment,
                conflicts=conflicts,
                applicability=app,
                claim=claim,
            )
        )

        if ens is not None and ens.abstain:
            abstentions.append(
                {
                    "target_id": tid,
                    "gene_symbol": target["gene_symbol"],
                    "reason": ens.abstain_reason,
                    "kind": "ensemble_abstention",
                }
            )

    # Compound-level mechanism paths, restricted to targets that have any signal.
    signal_targets = {
        p.target_id for p in profiles if p.experimental or (p.ensemble and not p.ensemble.abstain)
    }
    if signal_targets:
        pred_edges = []
        for p in profiles:
            if p.target_id not in signal_targets:
                continue
            for pred in p.predictions:
                if not getattr(pred, "available", True):
                    # An unavailable prediction has no score; carrying its placeholder into
                    # an edge would state a value the model never produced.
                    continue
                pred_edges.append(
                    {
                        "target_id": pred.target_id,
                        "model_id": pred.model_id,
                        "model_version": pred.model_version,
                        "score": pred.score,
                        "score_kind": pred.score_kind,
                        "in_domain": pred.in_domain,
                    }
                )
        if pred_edges:
            link_compound_predictions(graph, compound_id=compound_id, target_predictions=pred_edges)
        for path in graph.paths_from(compound_id, max_depth=4, max_paths=40):
            mechanisms.append(path.to_dict())

    # Model-level failures are abstentions of a kind, and the profile must say so rather
    # than presenting a narrower answer as the scientific result.
    for model in models_used or []:
        if model.get("available") is False:
            abstentions.append(
                {
                    "target_id": "*",
                    "gene_symbol": "*",
                    "kind": "model_unavailable",
                    "model_id": model.get("model_id"),
                    "reason": model.get("error") or model.get("note"),
                }
            )

    limitations = [
        "Predictions are hypotheses derived from structure and training data; they are not measurements.",
        "Docking and structure-based scores, when present, are estimates and not experimental affinities.",
        "An ensemble score is not a probability of clinical effect, and not a dose recommendation.",
        "Absent evidence is reported as absent: it is not evidence of inactivity.",
        "Experimental values are reproduced as reported, including their assay context; "
        "conflicting values are preserved rather than averaged.",
    ]

    return CNSProfile(
        compound={
            "compound_id": compound_id,
            "canonical_smiles": structure.canonical_smiles,
            "inchikey": structure.inchikey,
            "molecular_formula": structure.molecular_formula,
            "molecular_weight": structure.molecular_weight,
            "formal_charge": structure.formal_charge,
            "undefined_stereo_centres": structure.undefined_stereo_centres,
            "input_format": structure.input_format,
            "standardization_transforms": [t.to_dict() for t in structure.transforms],
            "standardization_warnings": list(structure.warnings),
        },
        cns_descriptors=cns,
        targets=profiles,
        mechanisms=mechanisms,
        abstentions=abstentions,
        provenance={
            "models": models_used or [],
            "dataset": dataset_manifest,
            "registry_targets_considered": len(target_records),
            "notes": [
                "every prediction carries its model id, version and applicability state",
                "every experimental record carries its source record id and licence",
            ],
        },
        limitations=limitations,
    )


def _dominant_mechanism(records: list[ExperimentalEvidence]) -> Mechanism:
    """The mechanism with the most supporting records; ties resolve to BINDING_ONLY.

    Resolution to the least committal mechanism is deliberate: when the data do not
    single out a functional mode, claiming one would be an invention.
    """
    counts: dict[Mechanism, int] = {}
    for r in records:
        counts[r.mechanism] = counts.get(r.mechanism, 0) + 1
    if not counts:
        return Mechanism.UNKNOWN
    best = max(counts.items(), key=lambda kv: (kv[1], kv[0] is Mechanism.BINDING_ONLY))
    return best[0]


def _claim_statement(
    predictions: list[Prediction],
    ensemble: EnsembleResult | None,
    experimental: list[ExperimentalEvidence],
    assessment: EvidenceAssessment | None,
) -> str:
    """A precise sentence about what this target entry licenses."""
    if experimental and assessment is not None:
        n_groups = assessment.n_independent
        return (
            f"{len(experimental)} experimental measurement(s) from {n_groups} independent "
            f"publication group(s) are recorded. Evidence strength "
            f"{assessment.evidence_strength:.2f} (a descriptive index, not a probability). "
            + (
                "The assessment abstains: the available evidence cannot support a claim."
                if assessment.abstain
                else "The assessment supports a claim within the stated assay context."
            )
        )
    if ensemble is not None and not ensemble.abstain and ensemble.ensemble_score is not None:
        return (
            f"No experimental measurement is held for this compound–target pair. The ensemble "
            f"estimates {ensemble.ensemble_score:.3f} from {len(ensemble.contributions)} model(s); "
            "this is a prediction, not a finding."
        )
    usable = [p for p in predictions if getattr(p, "available", True)]
    if not usable and not experimental:
        return (
            "No model covers this target and no measurement is held: this pair is unassessed. "
            "The absence of a prediction here is not a prediction of inactivity."
        )
    if ensemble is None and usable:
        return (
            f"No experimental measurement is held, and no ensemble is loaded, so the "
            f"{len(usable)} individual model score(s) below stand alone. They are shown for "
            "inspection and must not be read as a combined claim."
        )
    if usable:
        return (
            "Models returned scores but the ensemble abstained; the individual scores are shown "
            "for inspection only and do not constitute a combined claim."
        )
    return "No evidence and no prediction: this target is unassessed for this compound."

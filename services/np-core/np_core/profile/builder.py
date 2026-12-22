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
from ..evidence.semantics import is_functional_effect_record
from ..evidence.scoring import EvidenceAssessment, assess_evidence, find_conflicts
from ..mechanism.graph import MechanismGraph, build_backbone, link_compound_evidence, link_compound_predictions
from ..models import policy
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
    #:
    #: Raw `Prediction` objects, because the profile still needs to *reason* about them (the
    #: claim statement, the applicability derivation, the mechanism edges). They are never
    #: serialised directly: `to_dict()` goes through `np_core.models.policy.serialize`, so the
    #: abstention policy is applied at the boundary and a withheld score cannot reach a
    #: response. `serialized_predictions()` is the accessor for anything that needs the
    #: response form rather than the object.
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

    def serialized_predictions(self) -> list[dict[str, Any]]:
        """The predictions in response form, with the abstention policy applied."""
        return [policy.serialize(p) for p in self.predictions]

    def serialized_ensemble(self) -> dict[str, Any] | None:
        """The ensemble result in response form, built from the declared ensemble schema.

        `EnsembleContribution.to_dict()` carries `raw_score` and `calibrated_score` copied
        straight from the base `Prediction`, and `feature_values` carries the same number again
        as a stacker feature. The ensemble legitimately *used* those numbers — that is what a
        stacker does — but publishing them re-exposes exactly the values the per-prediction
        policy withheld, in a different part of the same response.

        **`ensemble_score` is not published when any contributing score was withheld.** An
        earlier version argued it was "a separate quantity with its own abstention state", and
        that was wrong: the stacker is a published deterministic function (logistic, with
        `coef` and feature importances exposed by `/api/models`), so its output is an invertible
        transform of the withheld feature. Given every other feature, one published
        `ensemble_score` recovers the withheld base score algebraically. Publishing a function
        of a withheld value publishes the value.

        The construction lives in `np_core.api.schemas.build_public_ensemble`, which declares
        the block field by field and derives the withheld features from the **declared model
        ids** — `m_<model>_score` is built from `contributions[].model_id`, so the release
        decision is no longer a `m_*_score` name pattern. What stays here is the *structure*:
        which models were withheld, and the flags that say the ensemble score was withheld
        rather than never computed.

        The ensemble is only presented when **no** contributing prediction was withheld.
        """
        from ..api.schemas import build_public_ensemble

        return build_public_ensemble(self.ensemble, withheld_models=self.withheld_model_ids())

    def serialized_ensemble_audit(self) -> dict[str, Any] | None:
        """The ensemble result including the withheld numbers, for offline records only.

        The counterpart to `serialized_ensemble`, mirroring `policy.serialize_audit`. Not
        reachable from any route: nothing in `api/main.py` calls it, and
        `tests/test_release_boundary.py` asserts that over `app.routes`.

        `ensemble_score` is restored to the value the stacker produced, and each withheld
        contribution carries `withheld_raw_score` / `withheld_ensemble_score` — the exact field
        names Phase 3.1 published to clients, now confined to the audit artefact.
        """
        if self.ensemble is None:
            return None
        payload = self.ensemble.to_dict()
        withheld_models = self.withheld_model_ids()
        for contribution in payload.get("contributions") or []:
            if contribution.get("model_id") in withheld_models:
                contribution["withheld_by_policy"] = True
                contribution["withheld_raw_score"] = contribution.get("raw_score")
        if withheld_models:
            payload["ensemble_withheld_models"] = sorted(withheld_models)
            if payload.get("ensemble_score") is not None:
                payload["withheld_ensemble_score"] = payload["ensemble_score"]
        payload["audit_record"] = True
        return payload

    def withheld_model_ids(self) -> set[str]:
        """The models whose scores the policy *withheld* for this target.

        One derivation, used by both serialisations, so the response and the audit record can
        never disagree about which contributions were withheld.

        **`value_withheld`, not `abstained`.** An abstention covers two different facts: a model
        that produced a number the policy refused to publish, and a model that had no number to
        begin with because the target is outside its coverage. Only the first is a withholding.
        Conflating them — the first Phase 3.2 integration did — measured on the real registry:
        **107 of 147 targets** reported "a contributing model's score was withheld by the
        abstention policy, so no ensemble estimate is reported", when in fact nothing was
        withheld and no ensemble number existed to expose. That is the coverage-gap-as-limitation
        error, reported as a policy decision.
        """
        return {
            p["model_id"]
            for p in self.serialized_predictions()
            if p.get("value_withheld") is True and p["model_id"]
        }

    def to_dict(self) -> dict[str, Any]:
        """This target's entry, constructed from the declared public schema.

        Built by `np_core.api.schemas.build_target_profile`, which reads only declared fields:
        `predictions` goes through `policy.serialize` (never `p.to_dict()`) — this one line was
        the P0, where the profile route returned every score the policy withheld — and every
        other block is projected against a declared shape, so a field the schema does not name
        cannot reach a client by riding along in this dict.
        """
        from ..api.schemas import build_target_profile

        return build_target_profile(self)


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
        """The full profile document, assembled from the declared schemas.

        Predictions inside it are already `policy.serialize` records; the surrounding blocks are
        projected by `schemas.build_profile_body`, which also accumulates the quarantine ledger
        for anything an adapter wrote outside the declared shapes.
        """
        from ..api.schemas import build_profile_body

        return build_profile_body(self)

    def summary(self, top_n: int = 10) -> dict[str, Any]:
        """Compact ranked view for a UI list. Ranking is by evidence *type* first.

        Phase 3.2: `ensemble_score` is read from `serialized_ensemble()`, not from
        ``t.ensemble.ensemble_score``. The old direct read was a third publishing channel for
        exactly the number `serialized_ensemble` had just refused to publish: when a contributing
        base score was withheld, the full profile's ``targets[].ensemble.ensemble_score`` was
        null while ``summary.top_targets[].ensemble_score`` — in the *same response*, from
        `/api/profile` — carried the stacker output, which is an invertible function of the
        withheld feature. One response cannot answer both ways.

        Ranking still uses the raw score, because ordering is not publishing: the withheld value
        moves a target's position in a list, which reveals far less than the number itself and is
        needed for the list to stay meaningful. The published field is the redacted one, read
        from the declared summary entry builder — never from the `EnsembleResult`.
        """
        from ..api.schemas import build_summary_entry

        def key(t: TargetProfile) -> tuple[int, float]:
            has_exp = 1 if t.experimental else 0
            score = t.ensemble.ensemble_score if (t.ensemble and t.ensemble.ensemble_score is not None) else -1.0
            return (has_exp, score)

        ranked = sorted(self.targets, key=key, reverse=True)[:top_n]
        top_targets = [build_summary_entry(t, t.serialized_ensemble()) for t in ranked]
        return {
            "compound": self.compound,
            "cns_descriptors": self.cns_descriptors,
            "top_targets": top_targets,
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

        # Which contributing models the policy withheld, derived once and shared by the claim
        # text and the ensemble block so the two cannot disagree about the same target.
        withheld_models = {
            p.model_id
            for p in preds
            if p.model_id and policy.decide(p).abstained
        }
        claim = _claim_statement(preds, ens, exp, assessment, withheld_models)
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
                # Serialised through the policy layer *before* it becomes edge evidence.
                # `MechanismEdge.to_dict()` copies `evidence` verbatim into the response, so an
                # edge built from `pred.score` was a second path by which a withheld score
                # reached the client — the score appeared in `profile.mechanisms[].edges[].evidence`
                # while `profile.targets[].predictions[].score` correctly said null.
                serialized = policy.serialize(pred)
                if not serialized["available"]:
                    # No score to carry. The edge still records that the model was asked and
                    # what the policy decided, because "no prediction" is a fact about this
                    # pair, not an absence of one.
                    continue
                pred_edges.append(
                    {
                        "target_id": serialized["target_id"],
                        "model_id": serialized["model_id"],
                        "model_version": serialized["model_version"],
                        "score": serialized["score"],
                        "score_kind": serialized["score_kind"],
                        "in_domain": serialized["in_domain"],
                        "abstention": serialized["abstention"],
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
    """The best-supported functional mechanism from eligible functional evidence only.

    A binding-category assay's `mechanism` may carry a source action annotation; it is not
    an effect that assay demonstrated, so it is never counted here (Phase 3.9.1.1). Eligible
    records are functional-modality rows whose `functional_effect` is explicit (not NULL and
    not "unknown") and whose `mechanism` is a functional class. Ties resolve to UNKNOWN.
    If no functional mechanism is eligible but binding observations exist, BINDING_ONLY is
    returned as the least committal descriptor of what was actually measured; otherwise
    UNKNOWN. Legacy rows without modality metadata are not treated as functional evidence.
    """
    counts: dict[Mechanism, int] = {}
    has_binding_observation = False
    has_functional_unknown = False
    for r in records:
        scope = r.mechanism_scope
        if is_functional_effect_record(r):
            counts[r.mechanism] = counts.get(r.mechanism, 0) + 1
        elif scope in ("binding_observation", "source_action_annotation_only"):
            has_binding_observation = True
        elif scope == "functional_effect_unknown":
            has_functional_unknown = True
    if counts:
        top = max(counts.values())
        winners = [m for m, n in counts.items() if n == top]
        if len(winners) == 1:
            return winners[0]
        return Mechanism.UNKNOWN
    if has_functional_unknown:
        return Mechanism.UNKNOWN
    if has_binding_observation:
        return Mechanism.BINDING_ONLY
    return Mechanism.UNKNOWN


def _claim_statement(
    predictions: list[Prediction],
    ensemble: EnsembleResult | None,
    experimental: list[ExperimentalEvidence],
    assessment: EvidenceAssessment | None,
    withheld_models: set[str] | None = None,
) -> str:
    """A precise sentence about what this target entry licenses.

    ``withheld_models`` exists because a formatted string is a publishing channel: the ensemble
    sentence below interpolates ``ensemble.ensemble_score`` to three decimal places, so when a
    contributing base score was withheld the claim text reproduced a deterministic function of
    that score in prose while ``targets[].ensemble.ensemble_score`` correctly said null. A
    redaction that only covers numeric fields leaves every ``f"{value:.3f}"`` untouched.
    """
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
    if withheld_models:
        return (
            "A contributing model's score for this pair was withheld by the abstention policy, so "
            "no ensemble estimate is reported: the stacker's output is a deterministic function "
            "of the withheld input and would expose it. The individual model entries below state "
            "their own decisions."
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

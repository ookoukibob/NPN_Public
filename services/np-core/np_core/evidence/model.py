"""The evidence model.

This is the scientific core of the platform: every claim about a compound–target
relationship is an *independently assessable* entity, never a row in a matrix.

Design decisions that matter
----------------------------
* **Experimental and computational evidence are different types.** They cannot be
  sorted into one list and compared by value. `EvidenceRecord` is the base;
  `ExperimentalEvidence` and `ComputationalEvidence` are disjoint branches.
* **Missing data is missing.** Every optional field is `None` when absent, never
  0, never `False`, never "unknown" collapsed into a category.
* **Conflicts are preserved.** Two measurements that disagree are two records;
  there is no `mean_ki` field anywhere in this module.
* **Independence is tracked explicitly.** ChEMBL re-exports a single publication
  as many activity rows; `replication_group` lets the scorer count *publications*,
  not rows, so a triple-extracted paper is not mistaken for triple replication.
* **Every record carries its licence and retrieval timestamp** so an exported
  research report is legally and scientifically traceable.

The module is pure: dataclasses and validation. Persistence lives in `store`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Controlled vocabularies
# ---------------------------------------------------------------------------


class EvidenceKind(str, Enum):
    """The epistemic class of a record. Never inferred; always declared."""

    EXPERIMENTAL = "experimental"        # measured in this world
    CURATED = "curated"                  # a curated database's assertion
    COMPUTATIONAL = "computational"      # a model's output
    LITERATURE_ASSERTION = "literature_assertion"  # stated in text, not measured here
    MECHANISTIC_HYPOTHESIS = "mechanistic_hypothesis"  # reasoned, unproven


class Mechanism(str, Enum):
    """Functional mode. `BINDING_ONLY` is emphatically not an agonist call."""

    BINDING_ONLY = "binding_only"
    AGONIST = "agonist"
    PARTIAL_AGONIST = "partial_agonist"
    ANTAGONIST = "antagonist"
    INVERSE_AGONIST = "inverse_agonist"
    POSITIVE_ALLOSTERIC_MODULATOR = "positive_allosteric_modulator"
    NEGATIVE_ALLOSTERIC_MODULATOR = "negative_allosteric_modulator"
    ALLOSTERIC_MODULATOR_UNSPECIFIED = "allosteric_modulator_unspecified"
    TRANSPORTER_SUBSTRATE = "transporter_substrate"
    TRANSPORTER_INHIBITOR = "transporter_inhibitor"
    TRANSPORTER_RELEASER = "transporter_releaser"
    CHANNEL_BLOCKER = "channel_blocker"
    CHANNEL_OPENER = "channel_opener"
    ENZYME_INHIBITOR = "enzyme_inhibitor"
    ENZYME_SUBSTRATE = "enzyme_substrate"
    UNKNOWN = "unknown"


class Endpoint(str, Enum):
    """Measurement endpoints that are NOT interchangeable."""

    KI = "ki"
    KD = "kd"
    IC50 = "ic50"
    EC50 = "ec50"
    AC50 = "ac50"
    POTENCY = "potency"
    PERCENT_INHIBITION = "percent_inhibition"
    PERCENT_ACTIVATION = "percent_activation"
    EMAX = "emax"
    HILL_SLOPE = "hill_slope"
    KON = "kon"
    KOFF = "koff"
    KINACT = "kinact"
    T_HALF = "t_half"
    UPTAKE_INHIBITION = "uptake_inhibition"


class Qualifier(str, Enum):
    EXACT = "="
    LESS_THAN = "<"
    GREATER_THAN = ">"
    LESS_EQUAL = "<="
    GREATER_EQUAL = ">="
    APPROXIMATE = "~"


class AssayTechnique(str, Enum):
    RADIOLIGAND_BINDING = "radioligand_binding"
    FILTER_BINDING = "filter_binding"
    SPA_BINDING = "spa_binding"
    FRET_BINDING = "fret_binding"
    FUNCTIONAL_CAMP = "functional_camp"
    FUNCTIONAL_CALCIUM = "functional_calcium"
    FUNCTIONAL_GCAMP = "functional_gcamp"
    FUNCTIONAL_ARRESTIN = "functional_arrestin"
    FUNCTIONAL_GTP_GAMMA_S = "functional_gtp_gamma_s"
    ELECTROPHYSIOLOGY = "electrophysiology"
    TRANSPORTER_UPTAKE = "transporter_uptake"
    TRANSPORTER_RELEASE = "transporter_release"
    ENZYME_ACTIVITY = "enzyme_activity"
    PHENOTYPIC = "phenotypic"
    UNKNOWN = "unknown"


#: Which mechanisms each assay technique can legitimately support. Used by the
#: scorer to penalise a mechanism claim whose technique cannot observe it — for
#: example, a radioligand binding assay cannot establish agonism.
TECHNIQUE_SUPPORTS: dict[AssayTechnique, frozenset[Mechanism]] = {
    AssayTechnique.RADIOLIGAND_BINDING: frozenset(
        {Mechanism.BINDING_ONLY, Mechanism.ALLOSTERIC_MODULATOR_UNSPECIFIED}
    ),
    AssayTechnique.FILTER_BINDING: frozenset({Mechanism.BINDING_ONLY}),
    AssayTechnique.SPA_BINDING: frozenset({Mechanism.BINDING_ONLY}),
    AssayTechnique.FRET_BINDING: frozenset({Mechanism.BINDING_ONLY}),
    AssayTechnique.FUNCTIONAL_CAMP: frozenset(
        {
            Mechanism.AGONIST,
            Mechanism.PARTIAL_AGONIST,
            Mechanism.ANTAGONIST,
            Mechanism.INVERSE_AGONIST,
            Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
        }
    ),
    AssayTechnique.FUNCTIONAL_CALCIUM: frozenset(
        {
            Mechanism.AGONIST,
            Mechanism.PARTIAL_AGONIST,
            Mechanism.ANTAGONIST,
            Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
        }
    ),
    AssayTechnique.FUNCTIONAL_GCAMP: frozenset(
        {Mechanism.AGONIST, Mechanism.PARTIAL_AGONIST, Mechanism.ANTAGONIST}
    ),
    AssayTechnique.FUNCTIONAL_ARRESTIN: frozenset(
        {Mechanism.AGONIST, Mechanism.PARTIAL_AGONIST, Mechanism.ANTAGONIST}
    ),
    AssayTechnique.FUNCTIONAL_GTP_GAMMA_S: frozenset(
        {Mechanism.AGONIST, Mechanism.PARTIAL_AGONIST, Mechanism.ANTAGONIST, Mechanism.INVERSE_AGONIST}
    ),
    AssayTechnique.ELECTROPHYSIOLOGY: frozenset(
        {
            Mechanism.AGONIST,
            Mechanism.PARTIAL_AGONIST,
            Mechanism.ANTAGONIST,
            Mechanism.CHANNEL_BLOCKER,
            Mechanism.CHANNEL_OPENER,
            Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
        }
    ),
    AssayTechnique.TRANSPORTER_UPTAKE: frozenset(
        {Mechanism.TRANSPORTER_INHIBITOR, Mechanism.TRANSPORTER_SUBSTRATE, Mechanism.BINDING_ONLY}
    ),
    AssayTechnique.TRANSPORTER_RELEASE: frozenset(
        {Mechanism.TRANSPORTER_RELEASER, Mechanism.TRANSPORTER_SUBSTRATE}
    ),
    AssayTechnique.ENZYME_ACTIVITY: frozenset(
        {Mechanism.ENZYME_INHIBITOR, Mechanism.ENZYME_SUBSTRATE}
    ),
    AssayTechnique.PHENOTYPIC: frozenset({Mechanism.UNKNOWN}),
    AssayTechnique.UNKNOWN: frozenset({Mechanism.BINDING_ONLY, Mechanism.UNKNOWN}),
}


# ---------------------------------------------------------------------------
# Core records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceAttribution:
    """Where a record came from, with its licence and the moment it was read."""

    source: str                       #: 'chembl', 'bindingdb', 'iuphar', 'pubchem', 'internal'
    source_name: str                  #: human label, e.g. 'ChEMBL'
    record_id: str                    #: the exact source record identifier
    record_url: str | None = None
    retrieved_at: str = field(default_factory=_utcnow)
    source_version: str | None = None
    license_notice: str | None = None
    license_url: str | None = None
    citation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_name": self.source_name,
            "record_id": self.record_id,
            "record_url": self.record_url,
            "retrieved_at": self.retrieved_at,
            "source_version": self.source_version,
            "license_notice": self.license_notice,
            "license_url": self.license_url,
            "citation": self.citation,
        }


@dataclass(frozen=True)
class AssayContext:
    """Everything that determines whether a measurement means what it appears to.

    A `Ki` from a radioligand displacement assay at a mutant receptor in a
    non-human species is not the same claim as a `Ki` at the human wild type.
    The fields are separate so the scorer can weight them separately.
    """

    technique: AssayTechnique = AssayTechnique.UNKNOWN
    assay_type_raw: str | None = None          #: verbatim source assay type
    assay_description: str | None = None
    species: str | None = None                 #: species of the *target* material
    target_variant: str | None = None          #: e.g. 'wild type', 'T25N mutant'
    cell_system: str | None = None
    radiologand: str | None = None             #: radioligand used, binding assays
    temperature_c: float | None = None
    ph: float | None = None
    #: ChEMBL 'assay_confidence' score, when reported. Kept as the source's own
    #: number, not converted to our scale.
    source_assay_confidence: int | None = None
    #: Free-text flags the source attached (e.g. 'Potential aggregation').
    source_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique": self.technique.value,
            "assay_type_raw": self.assay_type_raw,
            "assay_description": self.assay_description,
            "species": self.species,
            "target_variant": self.target_variant,
            "cell_system": self.cell_system,
            "radiologand": self.radiologand,
            "temperature_c": self.temperature_c,
            "ph": self.ph,
            "source_assay_confidence": self.source_assay_confidence,
            "source_flags": list(self.source_flags),
        }


@dataclass
class ExperimentalEvidence:
    """One measurement, as reported. Never averaged, never imputed."""

    evidence_id: str
    compound_id: str
    target_id: str
    endpoint: Endpoint
    value: float
    unit: str
    qualifier: Qualifier = Qualifier.EXACT
    mechanism: Mechanism = Mechanism.UNKNOWN
    assay: AssayContext = field(default_factory=AssayContext)
    attribution: SourceAttribution | None = None
    #: Identifier of the publication/patent this measurement ultimately derives
    #: from. Two rows with the same group are ONE independent observation.
    replication_group: str | None = None
    publication_doi: str | None = None
    publication_pmid: str | None = None
    #: The source's own statement that this record is unreliable, if any.
    data_validity_comment: str | None = None
    #: Verbatim activity comment from the source.
    activity_comment: str | None = None
    #: Provenance of any transformation applied since retrieval.
    transform_chain: tuple[str, ...] = ()
    kind: Literal[EvidenceKind.EXPERIMENTAL] = EvidenceKind.EXPERIMENTAL

    @property
    def is_censored(self) -> bool:
        return self.qualifier is not Qualifier.EXACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind.value,
            "compound_id": self.compound_id,
            "target_id": self.target_id,
            "endpoint": self.endpoint.value,
            "value": self.value,
            "unit": self.unit,
            "qualifier": self.qualifier.value,
            "mechanism": self.mechanism.value,
            "assay": self.assay.to_dict(),
            "attribution": self.attribution.to_dict() if self.attribution else None,
            "replication_group": self.replication_group,
            "publication_doi": self.publication_doi,
            "publication_pmid": self.publication_pmid,
            "data_validity_comment": self.data_validity_comment,
            "activity_comment": self.activity_comment,
            "transform_chain": list(self.transform_chain),
        }


@dataclass
class ComputationalEvidence:
    """One model's output for one compound–target pair.

    Deliberately disjoint from `ExperimentalEvidence`: a score has no
    `unit` in the molar sense, no `assay`, and no `replication_group`. It carries
    its model identity, feature-set version, and its own uncertainty instead.
    """

    evidence_id: str
    compound_id: str
    target_id: str
    model_id: str
    model_version: str
    task: str                       #: 'target_classification' | 'affinity_regression' | ...
    score: float
    score_kind: Literal["probability", "regression", "rank", "z_score", "p_value"]
    #: Per-record uncertainty. `None` when the model provides none — never 0.0.
    uncertainty: float | None = None
    uncertainty_kind: str | None = None   #: 'std', 'ci95_halfwidth', 'conformal_width'
    #: Applicability-domain decision for this specific molecule.
    in_domain: bool | None = None
    domain_detail: dict[str, Any] = field(default_factory=dict)
    feature_set_version: str | None = None
    inputs_hash: str | None = None
    created_at: str = field(default_factory=_utcnow)
    kind: Literal[EvidenceKind.COMPUTATIONAL] = EvidenceKind.COMPUTATIONAL
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind.value,
            "compound_id": self.compound_id,
            "target_id": self.target_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "task": self.task,
            "score": self.score,
            "score_kind": self.score_kind,
            "uncertainty": self.uncertainty,
            "uncertainty_kind": self.uncertainty_kind,
            "in_domain": self.in_domain,
            "domain_detail": dict(self.domain_detail),
            "feature_set_version": self.feature_set_version,
            "inputs_hash": self.inputs_hash,
            "created_at": self.created_at,
            "notes": self.notes,
        }


@dataclass
class LiteratureAssertion:
    """A claim stated in the literature that we have not independently measured.

    Kept as its own kind so it can never be silently promoted to experimental
    evidence. `quote` is the supporting sentence; without one the assertion is
    downgraded by the scorer.
    """

    evidence_id: str
    compound_id: str | None
    target_id: str | None
    assertion: str
    mechanism: Mechanism = Mechanism.UNKNOWN
    quote: str | None = None
    publication_doi: str | None = None
    publication_pmid: str | None = None
    attribution: SourceAttribution | None = None
    verdict: Literal["supports", "contradicts", "inconclusive"] = "inconclusive"
    kind: Literal[EvidenceKind.LITERATURE_ASSERTION] = EvidenceKind.LITERATURE_ASSERTION

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind.value,
            "compound_id": self.compound_id,
            "target_id": self.target_id,
            "assertion": self.assertion,
            "mechanism": self.mechanism.value,
            "quote": self.quote,
            "publication_doi": self.publication_doi,
            "publication_pmid": self.publication_pmid,
            "attribution": self.attribution.to_dict() if self.attribution else None,
            "verdict": self.verdict,
        }


AnyEvidence = ExperimentalEvidence | ComputationalEvidence | LiteratureAssertion


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def make_evidence_id(*parts: str) -> str:
    """Deterministic evidence id.

    Determinism matters: re-ingesting the same source must produce the same ids,
    so idempotent upserts are possible and duplicate detection is trivial.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return f"EV_{digest[:20]}"


def compound_key(inchikey: str | None, canonical_smiles: str) -> str:
    """Compound identity key.

    InChIKey when available; otherwise a prefixed canonical SMILES hash so the
    two identity spaces can never collide.
    """
    if inchikey:
        return f"IK:{inchikey}"
    digest = hashlib.sha256(canonical_smiles.encode("utf-8")).hexdigest()[:24]
    return f"CS:{digest}"


def now_iso() -> str:
    return _utcnow()


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

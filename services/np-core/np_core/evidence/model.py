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
    #: An *apparent* dissociation constant - measured under conditions where the true Kd is not
    #: isolated (e.g. Kinobeads, competition without a stated Hill correction). Deliberately a
    #: distinct member: filing it as `KD` would present a conditional estimate as a binding constant.
    KD_APPARENT = "kd_apparent"
    #: An apparent inhibition constant, conditional on the assay system. Same reasoning as
    #: `KD_APPARENT`; 143 snapshot records carry an apparent-Ki source type.
    KI_APPARENT = "ki_apparent"
    #: Functional antagonist potency: the negative log of the antagonist concentration that produces
    #: a two-fold rightward shift in an agonist dose-response curve (Schild analysis). A *functional*
    #: quantity, not a binding affinity. 1,195 snapshot records carry `type = 'pA2'` under
    #: `standard_type = 'Kd'`; filing them as Kd conflated a functional potency with a dissociation
    #: constant and put 1,159 of them into the Kd label pool.
    PA2 = "pa2"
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
    #: The source reported a number without stating how it relates to the true value.
    #: This is neither an equality (the source never made that claim) nor a bound (the
    #: censoring is not known), so it is its own state. `is_censored` treats it as not
    #: exact, which is the conservative reading: a value whose relation is unstated must
    #: not be compared as a precise equality.
    UNSPECIFIED = "unspecified"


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
    # UNKNOWN carries no explicit method evidence. It cannot directly support a
    # mechanism; modality-level binding annotation is modeled separately in
    # scoring.directness so it is never confused with technique-level evidence.
    AssayTechnique.UNKNOWN: frozenset({Mechanism.UNKNOWN}),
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
    #: Which source evidence justified ``technique``. When the source carries no
    #: explicit method statement, technique is UNKNOWN and this records why.
    technique_basis: str | None = None
    assay_type_raw: str | None = None          #: verbatim source assay type
    assay_description: str | None = None
    #: The organism declared for the **ChEMBL target**, verbatim from `target_organism`.
    #:
    #: This is a property of the target record, NOT of the assay system. An assay that measures a
    #: human clone expressed in rat tissue declares `Homo sapiens` here while the biological
    #: system was rat. Conflating the two is how a previous phase produced an unsupported
    #: "7.72% non-human" claim. Any assay-system species is a separate, inferred field.
    target_organism: str | None = None
    target_variant: str | None = None          #: e.g. 'wild type', 'T25N mutant'
    #: UniProt accession the variant refers to, when the source states one. Distinct from
    #: `target_variant`: one is the reading, the other the identifier it applies to.
    target_variant_accession: str | None = None
    #: The assay-format ontology label, verbatim from `bao_label`.
    #:
    #: Values in this corpus are assay formats: "cell-based format", "single protein format",
    #: "cell membrane format", "cell-free format". This is NOT a cell system and must not be
    #: named as one; it classifies how the assay was run, not what biological material it used.
    bao_label: str | None = None
    radiologand: str | None = None             #: radioligand used, binding assays
    temperature_c: float | None = None
    ph: float | None = None
    # NOTE on two removed fields.
    #
    # `source_assay_confidence` was permanently None: ChEMBL's activity payload has no
    # `assay_confidence` key (verified across the corpus), so the field could never hold a value
    # and naming it `source_*` implied a provenance it did not have.
    #
    # `source_flags` was populated by copying `activity_comment`, which overloaded two
    # semantically different fields: a flag asserts something about data quality, a comment is
    # free text. `activity_comment` is carried on `ExperimentalEvidence` in its own right.

    def to_dict(self) -> dict[str, Any]:
        return {
            "technique": self.technique.value,
            "technique_basis": self.technique_basis,
            "assay_type_raw": self.assay_type_raw,
            "assay_description": self.assay_description,
            "target_organism": self.target_organism,
            "target_variant": self.target_variant,
            "target_variant_accession": self.target_variant_accession,
            "bao_label": self.bao_label,
            "radiologand": self.radiologand,
            "temperature_c": self.temperature_c,
            "ph": self.ph,
        }


@dataclass
class ExperimentalEvidence:
    """One measurement, as reported. Never averaged, never imputed."""

    evidence_id: str
    compound_id: str
    target_id: str | None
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

    # --- Phase 3.3.9: fields v1 parsed and then discarded ------------------
    #
    # Each of these exists in the raw ChEMBL payload. Version 1 either never parsed it or parsed
    # it and did not emit it, so the shipped artifact could not answer basic questions about its
    # own rows: which assay a measurement came from, what the source said the relation was before
    # normalisation, or whether the source had already flagged the row as a duplicate.
    #
    # They are additive with defaults, so existing construction sites keep working.

    #: The source's own statement of direction for screen-level results.
    #:
    #: **These two fields are currently unreachable and carry no data.** `text_value` and
    #: `standard_text_value` are populated only where `standard_value` is null — the two channels
    #: are perfectly mutually exclusive (measured: 2,522 records with text and a value, 0 records
    #: with both) — and the parser drops every record with a null `standard_value` as `no_value`
    #: before an `ExperimentalEvidence` exists. So an observation that carries a text verdict has
    #: no row to carry it.
    #:
    #: They are declared rather than removed for two reasons: the parser now reads them so a future
    #: build that *does* create rows for text-only records will populate them, and deleting the
    #: fields would hide the question instead of answering it. Any analysis of source-declared
    #: direction must therefore read `activity_comment`, which IS reachable, or construct a
    #: separate text-only evidence type. See phase-03.3.9-v2-build-report.md.
    standard_text_value: str | None = None
    text_value: str | None = None
    standard_text_value_normalized: str | None = None
    text_value_normalized: str | None = None

    #: The source's duplicate flag. Always present in this payload, never consulted by v1.
    potential_duplicate: int | None = None

    #: The specific assay this measurement came from. v1 could not trace a row to its assay,
    #: which makes assay-level heterogeneity impossible to measure.
    assay_chembl_id: str | None = None

    #: The publication record. Distinct from `replication_group`, which is our derived grouping:
    #: several documents can belong to one group.
    document_chembl_id: str | None = None

    #: Source's own activity identifier `record_id`, distinct from `activity_id`. Conflating the
    #: two was a prior audit defect; they are kept separately.
    source_record_id_secondary: str | None = None

    #: ChEMBL's binding-assay ontologies, when present.
    bao_endpoint: str | None = None
    bao_label: str | None = None

    #: Source-depositor id, so a systematic depositor artefact is attributable.
    src_id: str | None = None

    #: Source-computed potency on a log scale. Never a replacement for `value`; a cross-check.
    pchembl_value: float | None = None

    # --- Phase 3.9.1 G-02/G-03: semantic axes kept separate from mechanism ----------
    #: The source's raw action_type text, unwrapped but not normalised or re-cased.
    source_action_type: str | None = None
    #: Authoritative target-registry family, or "unknown" when not supplied. Never guessed.
    target_family: str | None = None
    #: Assay modality derived from raw assay_type: binding/functional/adme/toxicity/
    #: physicochemical/unknown. This describes the assay, not a pharmacological effect.
    assay_modality: str | None = None
    #: Source-supported functional effect for functional assays only. `None` on binding/
    #: unknown assays; `"unknown"` when a functional assay lacks a usable source action.
    functional_effect: str | None = None

    # --- Phase 3.9.7: canonical target namespace and raw/normalized provenance -----------
    #: ChEMBL target identifier, kept separate from the NPN internal ``target_id``.
    target_chembl_id: str | None = None
    #: RESOLVED / UNRESOLVED / AMBIGUOUS / REJECTED. None only for legacy direct construction.
    target_identity_status: str | None = None
    #: The deterministic rule that produced ``target_identity_status``.
    target_identity_rule: str | None = None
    #: Raw source endpoint label (standard_type) before endpoint normalization.
    endpoint_raw: str | None = None
    #: Raw source ``type`` label (used for pA2 / apparent overrides and log labels).
    type_raw: str | None = None
    #: Raw source text fields. Normalized columns are emitted beside these.
    activity_comment_raw: str | None = None
    data_validity_comment_raw: str | None = None
    assay_description_raw: str | None = None
    #: Source molecule identifiers, kept separately from the derived compound_key.
    molecule_chembl_id: str | None = None
    parent_molecule_chembl_id: str | None = None
    # --- Phase 3.9.7: full raw source scalar fields ---------------------------------
    #: Raw source action_type as serialized text (dict/list values included), beside
    #: the unwrapped `source_action_type`.
    action_type_raw: str | None = None
    activity_properties_json: str | None = None
    bao_format: str | None = None
    canonical_smiles: str | None = None
    data_validity_description: str | None = None
    document_journal: str | None = None
    document_year: str | None = None
    ligand_efficiency_json: str | None = None
    modality_raw: str | None = None
    molecule_pref_name: str | None = None
    qudt_units: str | None = None
    standard_flag: str | None = None
    standard_upper_value: str | None = None
    target_pref_name: str | None = None
    target_tax_id: str | None = None
    toid: str | None = None
    source_units_raw: str | None = None
    uo_units: str | None = None
    upper_value: str | None = None
    source_value_raw: str | None = None
    standard_relation_raw: str | None = None
    relation_source_raw: str | None = None
    relation_field: str | None = None
    pchembl_value_raw: str | None = None
    #: Canonical JSON serialisation of the raw source activity dict, byte-preserving
    #: the source field values as parsed from the frozen cache. Included so a
    #: quarantined row (measurement_present=False) retains every source field.
    raw_activity_json: str | None = None

    @property
    def mechanism_scope(self) -> str:
        """How `mechanism` may be read for this record (see semantics.mechanism_scope_for)."""
        from ..evidence.semantics import mechanism_scope_for

        return mechanism_scope_for(
            assay_modality=self.assay_modality,
            functional_effect=self.functional_effect,
            mechanism=self.mechanism.value if self.mechanism else None,
            source_action_type=self.source_action_type,
        )

    def bounds_nm(self) -> tuple[float | None, float | None]:
        """The concentration interval this observation supports, in nM.

        ChEMBL does **not** provide an upper-bound column: `standard_upper_value` is null in 100%
        of this payload. An interval is therefore *constructed* from (`qualifier`, `value`), and
        that construction is what this method encodes.

        Returns `(lower, upper)` where either may be `None` for an unbounded side. An exact
        measurement returns `(v, v)`. A relation whose direction is not established returns
        `(None, None)` rather than pretending to an interval it cannot support.

        Returns `(None, None)` for any value that cannot describe a concentration at all — zero,
        negative, NaN or infinite. This matters: the shipped v1 artifact contains 198 such rows
        (194 zeros and 4 negatives, 197 of them with qualifier `=`), and returning `(0.0, 0.0)`
        for them would state that the compound binds at zero nanomolar. An impossible measurement
        has no interval; it is a data defect to be quarantined, not a bound.

        Potency direction, which callers must get right: concentration and potency are inversely
        related, so a `>` on concentration means the true potency is **at most** the nominal value.
        """
        if self.value is None:
            return (None, None)
        v = float(self.value)
        if not (v == v) or v in (float("inf"), float("-inf")):
            return (None, None)
        if v <= 0.0:
            # A concentration must be positive. Zero and negatives are not measurable quantities.
            return (None, None)
        match self.qualifier:
            case Qualifier.EXACT:
                return (v, v)
            case Qualifier.GREATER_THAN | Qualifier.GREATER_EQUAL:
                return (v, None)          # concentration is at least v; potency at most
            case Qualifier.LESS_THAN | Qualifier.LESS_EQUAL:
                return (None, v)          # concentration is at most v; potency at least
            case Qualifier.APPROXIMATE:
                # Deliberately *not* (v, v). `~` concedes an unknown error, so the observation is
                # bounded by an uncertainty we do not have. Callers must check `qualifier` before
                # treating this as a point; returning a degenerate interval invited exactly the
                # silent-exactness this project forbids.
                return (None, None)
            case _:
                return (None, None)       # unspecified: no direction may be inferred

    def is_usable_point(self) -> bool:
        """Whether this observation may contribute a point value to a point-valued label.

        Exact values only. `~` is approximate, bounds are censored, `unspecified` has no direction.
        """
        return (
            self.qualifier is Qualifier.EXACT
            and self.value is not None
            and float(self.value) > 0.0
            and float(self.value) == float(self.value)
        )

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
            # Phase 3.3.9 additions
            "standard_text_value": self.standard_text_value,
            "text_value": self.text_value,
            "standard_text_value_normalized": self.standard_text_value_normalized,
            "text_value_normalized": self.text_value_normalized,
            "potential_duplicate": self.potential_duplicate,
            "assay_chembl_id": self.assay_chembl_id,
            "document_chembl_id": self.document_chembl_id,
            "source_record_id_secondary": self.source_record_id_secondary,
            "bao_endpoint": self.bao_endpoint,
            "bao_label": self.bao_label,
            "src_id": self.src_id,
            "pchembl_value": self.pchembl_value,
            "source_action_type": self.source_action_type,
            "target_family": self.target_family,
            "assay_modality": self.assay_modality,
            "functional_effect": self.functional_effect,
            "mechanism_scope": self.mechanism_scope,
            "target_chembl_id": self.target_chembl_id,
            "target_identity_status": self.target_identity_status,
            "target_identity_rule": self.target_identity_rule,
            "endpoint_raw": self.endpoint_raw,
            "type_raw": self.type_raw,
            "activity_comment_raw": self.activity_comment_raw,
            "data_validity_comment_raw": self.data_validity_comment_raw,
            "assay_description_raw": self.assay_description_raw,
            "molecule_chembl_id": self.molecule_chembl_id,
            "parent_molecule_chembl_id": self.parent_molecule_chembl_id,
            "action_type_raw": self.action_type_raw,
            "activity_properties_json": self.activity_properties_json,
            "bao_format": self.bao_format,
            "canonical_smiles": self.canonical_smiles,
            "data_validity_description": self.data_validity_description,
            "document_journal": self.document_journal,
            "document_year": self.document_year,
            "ligand_efficiency_json": self.ligand_efficiency_json,
            "modality_raw": self.modality_raw,
            "molecule_pref_name": self.molecule_pref_name,
            "qudt_units": self.qudt_units,
            "standard_flag": self.standard_flag,
            "standard_upper_value": self.standard_upper_value,
            "target_pref_name": self.target_pref_name,
            "target_tax_id": self.target_tax_id,
            "toid": self.toid,
            "source_units_raw": self.source_units_raw,
            "uo_units": self.uo_units,
            "upper_value": self.upper_value,
            "source_value_raw": self.source_value_raw,
            "standard_relation_raw": self.standard_relation_raw,
            "relation_source_raw": self.relation_source_raw,
            "relation_field": self.relation_field,
            "pchembl_value_raw": self.pchembl_value_raw,
            "units_raw_source": self.source_units_raw,
            "raw_activity_json": self.raw_activity_json,
            "record_id": self.source_record_id_secondary,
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

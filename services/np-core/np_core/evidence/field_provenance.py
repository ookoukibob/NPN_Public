"""Field provenance registry: every exported column must be traceable or absent.

This exists because three separate phases lost fields between the payload, the dataclass, the
DataFrame and the artifact, and every time the loss was invisible:

  * `activity_comment` was parsed and never emitted (v1)
  * `assay_confidence` was emitted but never existed in the payload (invented)
  * `assay_variant_accession` sat behind a `hasattr` guard on a non-existent attribute
  * `assay_description` was parsed, never emitted, and its absence hid species heterogeneity

A provenance entry is one of:

  ``source``     a top-level key of the raw ChEMBL activity payload
  ``derived``    computed by code from other fields, with the function named
  ``joined``     taken from another table by a key
  ``constant``   a fixed value, with its justification

A column whose provenance cannot be stated must not be exported. ``validate_against()`` checks this
against a real payload, so an invented field is caught rather than reviewed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

ProvenanceKind = Literal["source", "derived", "joined", "constant"]


@dataclass(frozen=True)
class FieldProvenance:
    column: str
    kind: ProvenanceKind
    #: For `source`: the raw payload key. For `derived`/`joined`: a short description naming the
    #: function and its inputs. For `constant`: the value and why.
    detail: str


#: Every column `evidence_to_frame()` emits, with its provenance.
#:
#: This table is the contract. A test asserts that the set of emitted columns equals the set of
#: keys here, so adding an emitted column without declaring it fails, and declaring one that is not
#: emitted also fails.
FIELD_PROVENANCE: tuple[FieldProvenance, ...] = (
    # --- identity -----------------------------------------------------------------
    FieldProvenance("evidence_id", "derived", "make_evidence_id(source, activity_id, target, compound)"),
    FieldProvenance("activity_id", "source", "activity_id"),
    FieldProvenance("source_record_id", "source", "activity_id (legacy alias; NOT ChEMBL record_id)"),
    FieldProvenance("source_record_id_secondary", "source", "record_id"),
    FieldProvenance("compound_key", "derived", "compound_key(inchikey, canonical_smiles)"),
    FieldProvenance("target_id", "joined", "registry: chembl_target_id -> target_id"),
    # --- measurement --------------------------------------------------------------
    FieldProvenance("endpoint", "derived", "STANDARD_TYPE_MAP + TYPE_MAP over standard_type/type"),
    FieldProvenance("value", "derived", "parse_measurement(...).quantity, normalised to nM"),
    FieldProvenance("unit", "derived", "parse_measurement(...).unit_stored"),
    FieldProvenance("qualifier", "derived", "parse_measurement(...).relation -> Qualifier"),
    FieldProvenance("value_raw", "source", "standard_value"),
    FieldProvenance("units_raw", "source", "standard_units"),
    FieldProvenance("relation_raw", "source", "standard_relation"),
    FieldProvenance("relation_outcome", "derived", "parse_measurement provenance"),
    FieldProvenance("pchembl_value", "source", "pchembl_value"),
    FieldProvenance("log_form", "derived", "parse_measurement provenance"),
    FieldProvenance("exponent_raw", "derived", "parse_measurement provenance"),
    FieldProvenance("value_published_nm", "derived", "parse_measurement provenance"),
    FieldProvenance("value_reconstructed_nm", "derived", "parse_measurement provenance"),
    FieldProvenance("reconstruction_ratio", "derived", "parse_measurement provenance"),
    FieldProvenance("parse_status", "derived", "parse_measurement(...).parse_status"),
    FieldProvenance("transform_chain", "derived", "ordered normalisation steps"),
    # --- annotation ---------------------------------------------------------------
    FieldProvenance("activity_comment", "source", "activity_comment"),
    FieldProvenance("standard_text_value", "source", "standard_text_value"),
    FieldProvenance("text_value", "source", "text_value"),
    FieldProvenance("data_validity_comment", "source", "data_validity_comment"),
    # --- assay context ------------------------------------------------------------
    FieldProvenance("assay_chembl_id", "source", "assay_chembl_id"),
    FieldProvenance("document_chembl_id", "source", "document_chembl_id"),
    FieldProvenance("assay_type", "source", "assay_type"),
    FieldProvenance("assay_description", "source", "assay_description"),
    #: NOT a cell system. `bao_label` is an assay-FORMAT ontology: "cell-based format",
    #: "single protein format", "cell-free format". It classifies how an assay was run.
    FieldProvenance("bao_label", "source", "bao_label (assay-format ontology)"),
    FieldProvenance("bao_endpoint", "source", "bao_endpoint"),
    #: The organism declared for the ChEMBL TARGET, uniformly "Homo sapiens" here. It is NOT an
    #: assay-system species; a human clone assayed in rat tissue is still a human target.
    FieldProvenance("target_organism", "source", "target_organism"),
    FieldProvenance("assay_variant_mutation", "source", "assay_variant_mutation"),
    FieldProvenance("assay_variant_accession", "source", "assay_variant_accession"),
    FieldProvenance("technique", "derived", "_technique(activity): assay_type + description cues"),
    FieldProvenance("mechanism", "derived", "_mechanism_from_activity(activity, endpoint, target_family); mapping rules cns-mechanism-mapping-1.3.0"),
    FieldProvenance("source_action_type", "source", "action_type (unwrapped; verbatim text, no re-casing)"),
    FieldProvenance("target_family", "joined", "registry family passed to activity_to_evidence; outside domain -> unknown"),
    FieldProvenance("assay_modality", "derived", "assay_type -> binding/functional/adme/toxicity/physicochemical/unknown"),
    FieldProvenance("functional_effect", "derived", "source action_type only when assay_modality=functional; None otherwise, unknown if lacking action"),
    # --- provenance ---------------------------------------------------------------
    FieldProvenance("replication_group", "source", "document_chembl_id"),
    FieldProvenance("src_id", "source", "src_id"),
    FieldProvenance("source", "constant", "'chembl' - this pipeline reads only ChEMBL"),
    FieldProvenance("license_notice", "constant", "CHEMBL_LICENSE (CC BY-SA 3.0)"),
    FieldProvenance("potential_duplicate", "source", "potential_duplicate"),
)


#: Columns that were removed because they had no valid provenance. Kept as a record so the removal
#: is auditable and a future contributor does not re-add them.
REMOVED_FIELDS: tuple[tuple[str, str], ...] = (
    ("assay_confidence",
     "INVENTED: not a key in the ChEMBL activity payload; AssayContext hardcoded it to None, so the "
     "column was null on every row that ever existed."),
    ("cell_system",
     "MISNAMED: was populated from bao_label, an assay-FORMAT ontology, not a cell system."),
    ("species",
     "MISNAMED: was populated from target_organism, conflating the target's organism with an "
     "assay-system species."),
    ("source_flags",
     "OVERLOADED: was populated by copying activity_comment, merging a free-text comment with a "
     "data-quality flag concept."),
    ("source_assay_confidence",
     "DEAD: permanently None because the payload carries no confidence field."),
)


#: Columns the *dataset builder* adds by joining the target registry. Declared separately because
#: vidence_to_frame() does not emit them - conflating the two made the contract claim fields the
#: parser never produces, which is the mirror image of the original defect.
BUILDER_JOINED_EVIDENCE_FRAME: tuple[FieldProvenance, ...] = (
    # target_family is emitted by evidence_to_frame (Phase 3.9.1 G-02) from the
    # authoritative registry family passed into activity_to_evidence.
    FieldProvenance("target_subfamily", "joined", "registry: subfamily"),
    FieldProvenance("gene_symbol", "joined", "registry: gene_symbol"),
)


def declared_columns() -> set[str]:
    return {p.column for p in FIELD_PROVENANCE}


def validate_against(columns: Iterable[str]) -> dict[str, list[str]]:
    """Compare an emitted column set against the registry.

    Returns undeclared (emitted but not registered) and unemitted (registered but absent). Either is
    a failure: the first means an untraceable field shipped, the second means the contract drifted.
    """
    emitted = set(columns)
    declared = declared_columns()
    removed = {name for name, _ in REMOVED_FIELDS}
    return {
        "undeclared": sorted(emitted - declared),
        "unemitted": sorted(declared - emitted),
        "resurrected_removed": sorted(emitted & removed),
    }


def validate_against_payload(payload: dict) -> dict[str, list[str]]:
    """Check every `source`-kind column against a real payload's keys.

    This is what catches an invented field: if a column claims `source` provenance but its key is
    absent from the payload, the claim is false.
    """
    keys = set(payload)
    missing = sorted(
        p.column for p in FIELD_PROVENANCE if p.kind == "source" and p.detail.split()[0] not in keys
    )
    return {"source_claims_absent_from_payload": missing}

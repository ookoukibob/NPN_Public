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
    FieldProvenance("target_id", "joined", "registry: chembl_target_id -> NPN internal target_id (TGT_*); null unless RESOLVED"),
    FieldProvenance("target_chembl_id", "source", "target_chembl_id"),
    FieldProvenance("target_identity_status", "derived", "np_core.targets.identity.resolve_target_identity -> RESOLVED/UNRESOLVED/AMBIGUOUS/REJECTED"),
    FieldProvenance("target_identity_rule", "derived", "deterministic resolution rule name"),
    # --- measurement --------------------------------------------------------------
    FieldProvenance("endpoint", "derived", "STANDARD_TYPE_MAP + TYPE_MAP over standard_type/type"),
    FieldProvenance("endpoint_raw", "source", "standard_type"),
    FieldProvenance("type_raw", "source", "type"),
    FieldProvenance("value", "derived", "parse_measurement(...).quantity, normalised to nM"),
    FieldProvenance("unit", "derived", "parse_measurement(...).unit_stored"),
    FieldProvenance("qualifier", "derived", "parse_measurement(...).relation -> Qualifier"),
    FieldProvenance("value_raw", "source", "standard_value"),
    FieldProvenance("units_raw", "source", "standard_units"),
    FieldProvenance("source_value_raw", "source", "value"),
    FieldProvenance("source_units_raw", "source", "units"),
    FieldProvenance("standard_relation_raw", "source", "standard_relation"),
    FieldProvenance("relation_source_raw", "source", "relation"),
    FieldProvenance("relation_field", "derived", "which source field the relation was read from"),
    FieldProvenance("relation_raw", "source", "standard_relation"),
    FieldProvenance("relation_outcome", "derived", "parse_measurement provenance"),
    FieldProvenance("pchembl_value", "source", "pchembl_value"),
    FieldProvenance("pchembl_value_raw", "source", "pchembl_value (verbatim text)"),
    FieldProvenance("log_form", "derived", "parse_measurement provenance"),
    FieldProvenance("exponent_raw", "derived", "parse_measurement provenance"),
    FieldProvenance("value_published_nm", "derived", "parse_measurement provenance"),
    FieldProvenance("value_reconstructed_nm", "derived", "parse_measurement provenance"),
    FieldProvenance("reconstruction_ratio", "derived", "parse_measurement provenance"),
    FieldProvenance("parse_status", "derived", "parse_measurement(...).parse_status"),
    FieldProvenance("transform_chain", "derived", "ordered normalisation steps"),
    # --- annotation ---------------------------------------------------------------
    FieldProvenance("activity_comment", "source", "activity_comment (field-aware normalised)"),
    FieldProvenance("activity_comment_raw", "source", "activity_comment (verbatim source text)"),
    FieldProvenance("standard_text_value", "source", "standard_text_value (verbatim source text)"),
    FieldProvenance("text_value", "source", "text_value (verbatim source text)"),
    FieldProvenance("standard_text_value_normalized", "derived", "field-aware normalise_text(standard_text_value)"),
    FieldProvenance("text_value_normalized", "derived", "field-aware normalise_text(text_value)"),
    FieldProvenance("data_validity_comment", "source", "data_validity_comment (field-aware normalised)"),
    FieldProvenance("data_validity_comment_raw", "source", "data_validity_comment (verbatim source text)"),
    # --- assay context ------------------------------------------------------------
    FieldProvenance("assay_chembl_id", "source", "assay_chembl_id"),
    FieldProvenance("document_chembl_id", "source", "document_chembl_id"),
    FieldProvenance("assay_type", "source", "assay_type"),
    FieldProvenance("assay_description", "source", "assay_description (normalised whitespace)"),
    FieldProvenance("assay_description_raw", "source", "assay_description (verbatim source text)"),
    FieldProvenance("bao_label", "source", "bao_label (assay-format ontology)"),
    FieldProvenance("bao_endpoint", "source", "bao_endpoint"),
    FieldProvenance("bao_format", "source", "bao_format"),
    FieldProvenance("target_organism", "source", "target_organism"),
    FieldProvenance("assay_variant_mutation", "source", "assay_variant_mutation"),
    FieldProvenance("assay_variant_accession", "source", "assay_variant_accession"),
    FieldProvenance("technique", "derived", "np_core.data.technique.classify_technique: explicit method phrase only; UNKNOWN otherwise"),
    FieldProvenance("technique_basis", "derived", "why technique was assigned or left UNKNOWN"),
    FieldProvenance("mechanism", "derived", "_mechanism_from_activity(activity, endpoint, target_family); mapping rules cns-mechanism-mapping-1.3.0"),
    FieldProvenance("source_action_type", "source", "action_type (unwrapped; verbatim text, no re-casing)"),
    FieldProvenance("action_type_raw", "source", "action_type (verbatim source serialisation)"),
    FieldProvenance("target_family", "joined", "registry family passed to activity_to_evidence; outside domain -> unknown"),
    FieldProvenance("assay_modality", "derived", "assay_type -> binding/functional/adme/toxicity/physicochemical/unknown"),
    FieldProvenance("functional_effect", "derived", "source action_type only when assay_modality=functional; None otherwise, unknown if lacking action"),
    # --- molecule / document / raw source context ---------------------------------
    FieldProvenance("molecule_chembl_id", "source", "molecule_chembl_id"),
    FieldProvenance("parent_molecule_chembl_id", "source", "parent_molecule_chembl_id"),
    FieldProvenance("activity_properties_json", "source", "activity_properties (canonical JSON)"),
    FieldProvenance("canonical_smiles", "source", "canonical_smiles"),
    FieldProvenance("data_validity_description", "source", "data_validity_description"),
    FieldProvenance("document_journal", "source", "document_journal"),
    FieldProvenance("document_year", "source", "document_year"),
    FieldProvenance("ligand_efficiency_json", "source", "ligand_efficiency (canonical JSON)"),
    FieldProvenance("modality_raw", "source", "modality"),
    FieldProvenance("molecule_pref_name", "source", "molecule_pref_name"),
    FieldProvenance("qudt_units", "source", "qudt_units"),
    FieldProvenance("standard_flag", "source", "standard_flag"),
    FieldProvenance("standard_upper_value", "source", "standard_upper_value"),
    FieldProvenance("target_pref_name", "source", "target_pref_name"),
    FieldProvenance("target_tax_id", "source", "target_tax_id"),
    FieldProvenance("toid", "source", "toid"),
    FieldProvenance("uo_units", "source", "uo_units"),
    FieldProvenance("upper_value", "source", "upper_value"),
    # --- provenance ---------------------------------------------------------------
    FieldProvenance("replication_group", "source", "document_chembl_id"),
    FieldProvenance("src_id", "source", "src_id"),
    FieldProvenance("source", "constant", "'chembl' - this pipeline reads only ChEMBL"),
    FieldProvenance("license_notice", "constant", "CHEMBL_LICENSE (CC BY-SA 3.0)"),
    FieldProvenance("potential_duplicate", "source", "potential_duplicate"),
    FieldProvenance("raw_activity_json", "source", "entire raw activity object (canonical JSON); preserves every source field"),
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

    This catches an invented field: if a column claims `source` provenance but its
    source key is absent from the payload, the claim is false.  Columns whose detail
    names an explicit derived source in parentheses (e.g. raw JSON serialisations of
    an existing key) map to their underlying source key.
    """
    keys = set(payload)
    aliases = {
        "raw_activity_json": "activity_id",
        "activity_properties_json": "activity_properties",
        "ligand_efficiency_json": "ligand_efficiency",
        "action_type_raw": "action_type",
        "source_value_raw": "value",
        "source_units_raw": "units",
        "standard_relation_raw": "standard_relation",
        "relation_source_raw": "relation",
    }
    missing = []
    for p in FIELD_PROVENANCE:
        if p.kind != "source":
            continue
        key = aliases.get(p.column, p.detail.split()[0])
        if key not in keys:
            missing.append(p.column)
    return {"source_claims_absent_from_payload": sorted(missing)}

"""Semantic versioning for NPN candidate datasets — five separate axes, not one string.

WHY THIS EXISTS

Phase 3.8.7 changed the qualifier vocabulary for 79,464 rows and the text normalisation for 42 rows while
`CANDIDATE_SCHEMA_VERSION` stayed `cns-candidate-1.0.0`. A version that does not move when the output's
**meaning** moves cannot distinguish the outputs.

THE FIVE AXES

  schema_version            structural layout only: column names, types, nullability. A new column, a removed
                            column, a retyped column changes this.
  semantic_contract_version the MEANING of values: what `qualifier='unspecified'` means, what
                            `measurement_present=False` means, whether a placeholder becomes NULL.
  transformation_version    the implementation of the normalisation / transformation rules.
  dataset_id                the immutable identity of one generated dataset.
  source_snapshot_id        the identity of the source population it was built from.

RULES (documented so an increment is not a judgement call)

  structural change (column add/remove/rename/retype)  -> schema_version increments
  meaning change (vocabulary, null semantics, qualifier representation, measurement-presence meaning,
      endpoint normalisation, eligible-population definition) -> semantic_contract_version increments
  implementation change with identical output semantics -> transformation_version may increment alone
  any emission change -> a new dataset_id, never reuse an old one

Phase 3.9.1 (G-02/G-03): schema 1.1.0 adds four explicit semantic columns; semantic
1.2.0 defines target-family-aware mechanism and modality/effect separation; transform
1.2.0 is the builder implementation. The frozen 1.0.0/1.1.0/1.1.0 candidate is kept
readable and byte-unchanged; new output goes to a new dataset id.

Phase 3.9.1.1: mapping review removes unsupported receptor-family ACTIVATOR->agonist and
BLOCKER/OPENER->channel mappings (they stay UNKNOWN; source_action_type preserved). This
changes 82 candidate mechanism values, so semantic 1.3.0 and transform 1.3.0 are new
versions; schema 1.1.0 is unchanged. The 2026-12-18 candidate (1.2.0) remains readable.
  source changes -> a new source_snapshot_id
"""
from __future__ import annotations

import re
from typing import Any, Final

__all__ = [
    "SCHEMA_VERSION",
    "SEMANTIC_CONTRACT_VERSION",
    "TRANSFORMATION_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "SUPPORTED_SEMANTIC_VERSIONS",
    "SUPPORTED_TRANSFORMATION_VERSIONS",
    "QUALIFIER_DOMAIN",
    "DISPOSITION_DOMAIN",
    "REQUIRED_COLUMNS",
    "FORBIDDEN_COLUMNS",
    "VERSION_FIELDS",
    "compatibility",
    "validate_manifest_versions",
    "validate_frame_contract",
    "SEMVER_RE",
]

#: Structural layout of the candidate frame: 49 columns, fixed dtypes.
#: 1.1.0 adds four explicit semantic axes (source_action_type, target_family,
#: assay_modality, functional_effect) for Phase 3.9.1 G-02/G-03; the historical
#: 1.0.0 layout remains readable and its pointer still verifies.
SCHEMA_VERSION: Final[str] = "cns-candidate-2.0.0"

#: Meaning of the values. 1.0.0 was the implicit Phase 3.8.6 semantics (qualifier from the old emitter
#: vocabulary, literal placeholder kept). 1.1.0 is: absent relation -> `unspecified` (never `=`); the two
#: artifact-prone text fields drop the serialisation literal; quarantined rows carry the same qualifier
#: vocabulary as accepted rows. 1.2.0 separates assay modality, functional effect, target family and source
#: action type from mechanism, and makes mechanism class/assay-aware (G-02/G-03).
SEMANTIC_CONTRACT_VERSION: Final[str] = "cns-semantics-2.1.0"

#: Implementation of the normalisation / transformation rules.
TRANSFORMATION_VERSION: Final[str] = "cns-transform-2.1.0"

#: Historical versions remain readable (frozen historical candidates keep verifying).
SUPPORTED_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"cns-candidate-1.0.0", "cns-candidate-1.1.0", SCHEMA_VERSION})
SUPPORTED_SEMANTIC_VERSIONS: Final[frozenset[str]] = frozenset({"cns-semantics-1.1.0", "cns-semantics-1.2.0", "cns-semantics-1.3.0", "cns-semantics-2.0.0", SEMANTIC_CONTRACT_VERSION})
SUPPORTED_TRANSFORMATION_VERSIONS: Final[frozenset[str]] = frozenset({"cns-transform-1.1.0", "cns-transform-1.2.0", "cns-transform-1.3.0", "cns-transform-2.0.0", TRANSFORMATION_VERSION})

#: Closed vocabulary. A value outside this set is not silently a valid category.
QUALIFIER_DOMAIN: Final[frozenset[str]] = frozenset({"=", "<", ">", "<=", ">=", "~", "unspecified"})

DISPOSITION_DOMAIN: Final[frozenset[str]] = frozenset({
    "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW",
    "QUARANTINED_UNRESOLVED_SEMANTICS",
    "EXCLUDED_BY_APPROVED_RULE",
    "MISSING_REQUIRED_SOURCE_INFORMATION",
    "NOT_EVALUATED",
})

#: Columns the semantic contract guarantees are present in the 1.0.0 layout.
_REQUIRED_COLUMNS_1_0_0: Final[tuple[str, ...]] = (
    "source_record_id", "activity_id", "compound_key", "target_id", "endpoint",
    "value", "unit", "qualifier", "activity_comment", "data_validity_comment",
    "assay_type", "assay_description", "assay_chembl_id", "document_chembl_id",
    "assay_variant_mutation", "assay_variant_accession", "target_organism",
    "pchembl_value", "measurement_present", "drop_reason", "disposition",
)
_REQUIRED_COLUMNS_1_1_0: Final[tuple[str, ...]] = _REQUIRED_COLUMNS_1_0_0 + (
    "source_action_type", "target_family", "assay_modality", "functional_effect",
)
#: Current required columns (schema 2.0.0: canonical target namespace and raw provenance).
_REQUIRED_COLUMNS_2_0_0: Final[tuple[str, ...]] = _REQUIRED_COLUMNS_1_1_0 + (
    "target_chembl_id", "target_identity_status", "target_identity_rule",
    "technique_basis", "endpoint_raw", "raw_activity_json",
)
REQUIRED_COLUMNS: Final[tuple[str, ...]] = _REQUIRED_COLUMNS_2_0_0

#: Target identity status vocabulary for schema 2.0.0+.
TARGET_IDENTITY_STATUS_DOMAIN: Final[frozenset[str]] = frozenset(
    {"RESOLVED", "UNRESOLVED", "AMBIGUOUS", "REJECTED"}
)

#: A candidate that carries one of these has made a decision this project has not made.
FORBIDDEN_COLUMNS: Final[tuple[str, ...]] = ("label",)

VERSION_FIELDS: Final[tuple[str, ...]] = (
    "schema_version", "semantic_contract_version", "transformation_version",
)

SEMVER_RE: Final[re.Pattern[str]] = re.compile(r"(\d+\.\d+\.\d+)$")


def _has_semver_suffix(value: str) -> bool:
    """True if the string ends in MAJOR.MINOR.PATCH. The prefix names the axis (e.g. cns-candidate-)."""
    return bool(SEMVER_RE.search(value))


def compatibility(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a small compatibility report for a manifest dict (does not raise)."""
    out: dict[str, Any] = {"readable": False, "problems": []}
    for field, supported in (
        ("schema_version", SUPPORTED_SCHEMA_VERSIONS),
        ("semantic_contract_version", SUPPORTED_SEMANTIC_VERSIONS),
        ("transformation_version", SUPPORTED_TRANSFORMATION_VERSIONS),
    ):
        v = manifest.get(field)
        if v is None:
            out["problems"].append(f"{field} is missing")
        elif v not in supported:
            out["problems"].append(
                f"{field}={v!r} is not supported by this consumer (supports {sorted(supported)})")
    out["readable"] = not out["problems"]
    return out


def validate_manifest_versions(manifest: dict[str, Any]) -> list[str]:
    """Fail closed on a missing or unsupported version axis. Returns a list of problems."""
    problems: list[str] = []
    for field in VERSION_FIELDS:
        v = manifest.get(field)
        if not isinstance(v, str) or not v:
            problems.append(f"manifest lacks `{field}`")
        elif not _has_semver_suffix(v):
            problems.append(f"`{field}` is not a version: {v!r}")
    problems.extend(compatibility(manifest)["problems"])
    return problems


def validate_frame_contract(frame: Any, manifest: dict[str, Any]) -> list[str]:
    """Check a loaded candidate frame against its manifest contract.

    Structural (required columns present, forbidden columns absent, column set matches),
    enumerated (qualifier, disposition in their closed vocabularies) and manifest-bound (row count).
    """
    problems: list[str] = []
    cols = [str(c) for c in frame.columns]

    schema_version = manifest.get("schema_version")
    if schema_version == "cns-candidate-1.0.0":
        required = _REQUIRED_COLUMNS_1_0_0
    elif schema_version == "cns-candidate-1.1.0":
        required = _REQUIRED_COLUMNS_1_1_0
    else:
        required = REQUIRED_COLUMNS
    for c in required:
        if c not in cols:
            problems.append(f"required column missing: {c}")
    for c in FORBIDDEN_COLUMNS:
        if c in cols:
            problems.append(f"forbidden column present: {c}")

    declared = manifest.get("columns")
    if declared is not None and sorted(map(str, declared)) != sorted(cols):
        problems.append("column set does not match the manifest")

    if "qualifier" in cols:
        bad = sorted(set(map(str, frame["qualifier"].dropna().unique())) - QUALIFIER_DOMAIN)
        if bad:
            problems.append(f"qualifier values outside the closed domain: {bad[:5]}")
    if "disposition" in cols:
        bad = sorted(set(map(str, frame["disposition"].dropna().unique())) - DISPOSITION_DOMAIN)
        if bad:
            problems.append(f"disposition values outside the closed domain: {bad[:5]}")

    if schema_version == SCHEMA_VERSION:
        if "target_identity_status" in cols:
            bad = sorted(set(map(str, frame["target_identity_status"].dropna().unique()))
                         - TARGET_IDENTITY_STATUS_DOMAIN)
            if bad:
                problems.append(f"target_identity_status values outside the closed domain: {bad[:5]}")
        if "target_id" in cols:
            nonnull = frame["target_id"].dropna().astype(str)
            chembl_like = sorted(set(nonnull[nonnull.str.upper().str.match(r"^CHEMBL\d+$")].unique()))
            if chembl_like:
                problems.append(
                    "target_id contains ChEMBL identifiers in a canonical schema: "
                    f"{chembl_like[:5]} (use target_chembl_id)"
                )
        if "target_id" in cols and "target_identity_status" in cols:
            ids = frame["target_id"]
            status = frame["target_identity_status"].astype(str)
            unresolved_with_id = frame[ids.notna() & (status != "RESOLVED")]
            resolved_without_id = frame[ids.isna() & (status == "RESOLVED")]
            if len(unresolved_with_id):
                problems.append(
                    "unresolved/ambiguous/rejected target_identity_status rows carry a target_id: "
                    f"{len(unresolved_with_id)} rows"
                )
            if len(resolved_without_id):
                problems.append(
                    "RESOLVED rows are missing target_id: "
                    f"{len(resolved_without_id)} rows"
                )

    pop = manifest.get("population") or {}
    if pop.get("rows_total") is not None and pop["rows_total"] != len(frame):
        problems.append(f"rows_total {pop['rows_total']} != actual {len(frame)}")

    problems.extend(validate_manifest_versions(manifest))
    return problems

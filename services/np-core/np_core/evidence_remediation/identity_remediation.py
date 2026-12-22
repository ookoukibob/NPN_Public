"""Workstream B — molecular identity remediation over the existing Layer A index/resolver.

This module does not implement a new resolver and does not relax exact identity. It audits the
persisted ``layer-a-identity-index-v3`` (policy ``layer-a-identity-v3``) and classifies every
frozen source molecule into distinct resolution states. Exact vs related vs ambiguous remain
separate states; source structures are never fetched from an external database.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from .models import (
    IDENTITY_REMEDIATION_VERSION,
    IdentityResolutionAudit,
    MoleculeIdentityAuditRecord,
    MoleculeIdentityState,
)

_ISOTOPE_RE = re.compile(r"\[\d+[A-Z][a-z]?")


def _has_multi_fragment(smiles: Any) -> bool:
    return isinstance(smiles, str) and "." in smiles


def _has_isotope(smiles: Any) -> bool:
    return isinstance(smiles, str) and bool(_ISOTOPE_RE.search(smiles))


def audit_molecule(row: dict[str, Any], *, activity_count: int = 0) -> MoleculeIdentityAuditRecord:
    """Classify one persisted identity-index row into a distinct remediation state.

    States remain separate: identifier resolved is not structure retrieved; structure retrieved
    is not parsed/standardized; parsed is not exact; related/ambiguous are never exact.
    """
    molecule_id = str(row.get("molecule_id"))
    status = str(row.get("status") or "")
    raw_smiles = row.get("raw_canonical_smiles")
    raw_smiles_text = raw_smiles if isinstance(raw_smiles, str) else None
    parent_id = row.get("parent_molecule_id")
    parent_text = str(parent_id) if parent_id is not None else None
    parent_differs = bool(parent_text and parent_text != molecule_id)
    multi = _has_multi_fragment(raw_smiles_text)
    isotope = _has_isotope(raw_smiles_text)

    structure_present = raw_smiles_text is not None and raw_smiles_text != ""
    flags: list[str] = []
    if multi:
        flags.append("B18_MIXTURE_POLICY_G08_PROVISIONAL")
    if isotope:
        flags.append("B14_ISOTOPE_POLICY_PROVISIONAL")
    requires_review = bool(multi or isotope)

    if status == "SOURCE_STRUCTURE_CONFLICT":
        state = MoleculeIdentityState.SOURCE_STRUCTURE_CONFLICT
        requires_review = True
    elif status == "SOURCE_PARENT_CONFLICT":
        state = MoleculeIdentityState.SOURCE_PARENT_CONFLICT
        requires_review = True
    elif status == "SOURCE_STRUCTURE_UNAVAILABLE":
        state = MoleculeIdentityState.STRUCTURE_NOT_AVAILABLE
        requires_review = True
    elif status == "PARSE_OR_STANDARDIZE_FAILED":
        state = MoleculeIdentityState.STRUCTURE_PARSE_FAILED
        requires_review = True
    elif status == "OK":
        state = MoleculeIdentityState.STRUCTURE_PARSED
    else:
        state = MoleculeIdentityState.IDENTITY_UNSUPPORTED
        requires_review = True

    return MoleculeIdentityAuditRecord(
        molecule_id=molecule_id,
        identity_index_version=str(row.get("index_version") or "layer-a-identity-index-v3"),
        identity_policy_version="layer-a-identity-v3",
        source_molecule_id_status=state,
        source_structure_present=structure_present,
        source_structure_sha256=(
            hashlib.sha256(raw_smiles_text.encode("utf-8")).hexdigest()
            if raw_smiles_text is not None else None
        ),
        structure_raw_smiles=raw_smiles_text,
        index_status=status,
        error_code=row.get("error_code") if isinstance(row.get("error_code"), str) else None,
        parent_molecule_id=parent_text,
        parent_differs=parent_differs,
        multi_fragment=multi,
        isotope_flagged=isotope,
        full_inchikey=row.get("full_inchikey") if isinstance(row.get("full_inchikey"), str) else None,
        parent_inchikey=row.get("parent_inchikey") if isinstance(row.get("parent_inchikey"), str) else None,
        full_smiles=row.get("full_smiles") if isinstance(row.get("full_smiles"), str) else None,
        full_formal_charge=row.get("full_formal_charge") if isinstance(row.get("full_formal_charge"), (int,)) and not isinstance(row.get("full_formal_charge"), bool) else None,
        full_specified_stereo=row.get("full_specified_stereo") if isinstance(row.get("full_specified_stereo"), int) else None,
        full_unspecified_stereo=row.get("full_unspecified_stereo") if isinstance(row.get("full_unspecified_stereo"), int) else None,
        provisional_policy_flags=flags,
        requires_human_review=requires_review,
        activity_count=activity_count,
        note=(
            "State is a classification of the existing index row. It does not assert exact "
            "identity; this molecule's structure was not changed, re-standardized or fetched."
        ),
    )


def build_resolution_audit(
    *,
    total_molecules: int,
    state_counts: dict[str, int],
    coverage: dict[str, int],
    static_benchmark: dict[str, Any],
) -> IdentityResolutionAudit:
    return IdentityResolutionAudit(
        audit_version=IDENTITY_REMEDIATION_VERSION,
        identity_index_version="layer-a-identity-index-v3",
        identity_policy_version="layer-a-identity-v3",
        molecule_states=dict(sorted(state_counts.items())),
        source_molecule_id_coverage=dict(coverage),
        exact_vs_related_note=(
            "Exact identity requires full standardized structure, InChIKey, formal charge, zero "
            "unspecified stereo, identical fragment selection and chiral graph isomorphism. "
            "Parent/salt, protonation, tautomer, stereo-related, isotope and mixture entities are "
            "related or provisional, never exact."
        ),
        resolver_reuse=(
            "No new resolver. Existing np_core.layer_a.identity/resolver and persisted "
            "layer-a-identity-index-v3 are used read-only; identity-policy-v3 semantics unchanged."
        ),
        static_benchmark=static_benchmark,
        unresolved_policy_questions=[
            "B13 tautomer identity policy",
            "B14 isotope identity policy",
            "B18/G-08 mixture and largest-fragment parent policy",
            "Axial/planar stereochemistry representation",
            "Whether missing-structure molecules should be enriched from a separately approved snapshot",
        ],
    )


__all__ = [
    "IDENTITY_REMEDIATION_VERSION",
    "audit_molecule",
    "build_resolution_audit",
]

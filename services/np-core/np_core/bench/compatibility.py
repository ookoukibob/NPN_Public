"""Version-aware compatibility adapters for historical candidate schemas.

Historical candidates (schema 1.0.0 and 1.1.0) placed the ChEMBL target id in the
column named ``target_id``.  The canonical namespace introduced by schema 1.2.0 is
strict and different:

* ``target_id``        = NPN internal registry id (``TGT_*``) or null;
* ``target_chembl_id`` = ChEMBL target identifier;
* ``target_identity_status`` = RESOLVED / UNRESOLVED / AMBIGUOUS / REJECTED.

The adapter lets a consumer read those historical artifacts without pretending the
historical bytes changed and without leaving a ChEMBL id in ``target_id``.  It never
mutates the caller's frame.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..targets.identity import (
    TargetIdentityStatus,
    resolve_target_identity,
)

__all__ = [
    "LEGACY_TARGET_ID_IS_CHEMBL_SCHEMA_VERSIONS",
    "CANONICAL_TARGET_SCHEMA_VERSIONS",
    "adapt_candidate_frame",
    "target_namespace_contract",
]

#: Historical layouts where target_id held a ChEMBL target id.
LEGACY_TARGET_ID_IS_CHEMBL_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {"cns-candidate-1.0.0", "cns-candidate-1.1.0"}
)

#: Layouts whose target_id column is already the canonical NPN internal id.
CANONICAL_TARGET_SCHEMA_VERSIONS: frozenset[str] = frozenset({"cns-candidate-2.0.0"})


def target_namespace_contract(schema_version: str | None) -> dict[str, Any]:
    """Return the target-namespace contract a given schema version follows."""
    if schema_version in LEGACY_TARGET_ID_IS_CHEMBL_SCHEMA_VERSIONS:
        return {
            "schema_version": schema_version,
            "target_id_meaning": "legacy_chEMBL_target_id",
            "canonical": False,
            "requires_adapter": True,
        }
    if schema_version in CANONICAL_TARGET_SCHEMA_VERSIONS:
        return {
            "schema_version": schema_version,
            "target_id_meaning": "npn_internal_target_id",
            "target_chembl_id_meaning": "chembl_target_id",
            "target_identity_status_domain": [
                s.value for s in TargetIdentityStatus
            ],
            "canonical": True,
            "requires_adapter": False,
        }
    return {
        "schema_version": schema_version,
        "canonical": False,
        "requires_adapter": True,
        "note": "unknown schema version; no target-namespace assumption is made",
    }


def adapt_candidate_frame(
    frame: pd.DataFrame,
    *,
    schema_version: str | None,
    registry: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a canonical-view frame and an adapter report.

    * For schema 1.2.0+ the frame is returned as a copy with no semantic rewrite.
    * For legacy schema 1.0.0/1.1.0, the legacy ``target_id`` is preserved as
      ``target_chembl_id``.  A canonical ``target_id`` is filled only when a
      registry is supplied and the match is unique; otherwise ``target_id`` is
      null and ``target_identity_status`` is UNRESOLVED/AMBIGUOUS/REJECTED.
    """
    if frame is None:
        raise ValueError("frame is required")
    out = frame.copy()
    info: dict[str, Any] = {
        "input_schema_version": schema_version,
        "adapter": "none",
        "canonical_target_namespace": False,
        "notes": [],
    }

    if schema_version in CANONICAL_TARGET_SCHEMA_VERSIONS:
        info["adapter"] = "canonical-passthrough"
        info["canonical_target_namespace"] = True
        if "target_id" in out.columns and out["target_id"].notna().any():
            bad = out["target_id"].dropna().astype(str)
            bad = bad[bad.str.upper().str.match(r"^CHEMBL\d+$")]
            if not bad.empty:
                info["notes"].append(
                    "canonical schema frame still carries a ChEMBL-looking target_id; "
                    "verification must be run before use"
                )
        return out, info

    if schema_version not in LEGACY_TARGET_ID_IS_CHEMBL_SCHEMA_VERSIONS:
        info["notes"].append(
            "unknown schema version: target_id was not adapted; consumer must reject"
        )
        return out, info

    info["adapter"] = "legacy-chembl-target-id-to-canonical"
    info["source_target_column"] = "target_id"
    info["notes"].append(
        "legacy target_id held a ChEMBL target id; preserved as target_chembl_id"
    )

    if "target_id" not in out.columns:
        info["notes"].append("legacy frame has no target_id column to adapt")
        return out, info

    legacy = out["target_id"]
    out = out.rename(columns={"target_id": "target_chembl_id"})
    if "target_chembl_id" in out.columns and "target_chembl_id" in frame.columns:
        # A frame that already has both columns is not a pure legacy layout.
        info["notes"].append(
            "frame already carried target_chembl_id; legacy target_id was kept as raw source"
        )
        raw_values = legacy
    else:
        raw_values = legacy

    # Preserve the raw legacy identifier as text (and null where it was null).
    out["target_chembl_id"] = [
        None if pd.isna(v) else str(v) for v in raw_values
    ]

    if registry is None:
        out["target_id"] = [None] * len(out)
        out["target_identity_status"] = [TargetIdentityStatus.UNRESOLVED.value] * len(out)
        out["target_identity_rule"] = ["adapter_no_registry_supplied"] * len(out)
        if "target_family" not in out.columns:
            out["target_family"] = ["unknown"] * len(out)
        info["notes"].append(
            "no registry supplied: target_id is null and status is UNRESOLVED (never the ChEMBL id)"
        )
    else:
        identities = [
            resolve_target_identity(v, registry)
            if not pd.isna(v)
            else resolve_target_identity(None, registry)
            for v in raw_values
        ]
        out["target_id"] = [i.target_id for i in identities]
        out["target_identity_status"] = [i.status.value for i in identities]
        out["target_identity_rule"] = [i.rule for i in identities]
        if "target_family" not in out.columns:
            out["target_family"] = [i.family for i in identities]
        info["notes"].append(
            "canonical target_id populated only from unique registry matches"
        )

    info["canonical_target_namespace"] = True
    return out, info

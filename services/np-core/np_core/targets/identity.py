"""Canonical target identity resolution.

The candidate dataset has two distinct target identifiers and they must never be
conflated:

* ``target_id`` is the NPN internal registry id (``TGT_*``);
* ``target_chembl_id`` is the ChEMBL target identifier (``CHEMBL*``).

Resolution is deterministic and fail-closed.  A ChEMBL identifier is resolved only
when it matches exactly one registry record.  Any other outcome is recorded as an
explicit status: ``UNRESOLVED`` (no registry match), ``AMBIGUOUS`` (more than one
registry match), or ``REJECTED`` (missing / malformed identifier).  An unresolved
row always keeps its raw ``target_chembl_id`` and never puts that ChEMBL id into
``target_id``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "TARGET_IDENTITY_STATUS_DOMAIN",
    "TargetIdentityStatus",
    "TargetIdentity",
    "resolve_target_identity",
    "resolve_target_identity_map",
]

_CHEMBL_TARGET_RE = re.compile(r"^CHEMBL\d+$")


class TargetIdentityStatus(str, Enum):
    RESOLVED = "RESOLVED"
    UNRESOLVED = "UNRESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    REJECTED = "REJECTED"


TARGET_IDENTITY_STATUS_DOMAIN: frozenset[str] = frozenset(s.value for s in TargetIdentityStatus)


@dataclass(frozen=True)
class TargetIdentity:
    """Result of resolving a source target identifier against the registry."""

    target_id: str | None
    target_chembl_id: str | None
    status: TargetIdentityStatus
    rule: str
    detail: str | None = None
    family: str = "unknown"
    candidates: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.status is TargetIdentityStatus.RESOLVED and self.target_id is not None

    def as_fields(self) -> dict[str, Any]:
        """The canonical identity fields written into a candidate row."""
        return {
            "target_id": self.target_id,
            "target_chembl_id": self.target_chembl_id,
            "target_identity_status": self.status.value,
            "target_identity_rule": self.rule,
            "target_family": self.family,
        }


def _raw_chembl(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    return text or None


def resolve_target_identity(chembl_target_id: Any, registry: Any) -> TargetIdentity:
    """Resolve one ChEMBL target id against a ``TargetRegistry``.

    ``registry`` is any object exposing ``records`` (the real ``TargetRegistry`` does).
    The lookup scans all records so duplicate ChEMBL ids become ``AMBIGUOUS`` rather
    than silently selecting one by iteration order.
    """
    raw = _raw_chembl(chembl_target_id)
    if raw is None:
        return TargetIdentity(
            target_id=None,
            target_chembl_id=None,
            status=TargetIdentityStatus.REJECTED,
            rule="missing_target_chembl_id",
            detail="source target_chembl_id is missing or empty",
        )
    if not _CHEMBL_TARGET_RE.match(raw.upper()):
        return TargetIdentity(
            target_id=None,
            target_chembl_id=raw,
            status=TargetIdentityStatus.REJECTED,
            rule="invalid_chembl_target_id",
            detail="source target_chembl_id does not match ^CHEMBL[0-9]+$",
        )

    key = raw.upper()
    matches = [
        record
        for record in getattr(registry, "records", [])
        if str(getattr(record, "chembl_target_id", "") or "").strip().upper() == key
    ]
    if not matches:
        return TargetIdentity(
            target_id=None,
            target_chembl_id=raw,
            status=TargetIdentityStatus.UNRESOLVED,
            rule="registry_no_match",
            detail="no registry record carries this ChEMBL target id",
        )
    if len(matches) > 1:
        ids = tuple(sorted(str(r.target_id) for r in matches))
        return TargetIdentity(
            target_id=None,
            target_chembl_id=raw,
            status=TargetIdentityStatus.AMBIGUOUS,
            rule="registry_multiple_matches",
            detail="more than one registry record carries this ChEMBL target id",
            candidates=ids,
        )

    record = matches[0]
    return TargetIdentity(
        target_id=str(record.target_id),
        target_chembl_id=raw,
        status=TargetIdentityStatus.RESOLVED,
        rule="registry_exact_unique",
        detail=None,
        family=str(getattr(record, "family", "unknown") or "unknown"),
        candidates=(str(record.target_id),),
    )


def resolve_target_identity_map(chembl_ids: Any, registry: Any) -> dict[str, TargetIdentity]:
    """Resolve a sequence of ids, returning one result per distinct raw string."""
    out: dict[str, TargetIdentity] = {}
    for value in chembl_ids:
        raw = _raw_chembl(value)
        if raw is None or raw in out:
            continue
        out[raw] = resolve_target_identity(raw, registry)
    return out

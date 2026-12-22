"""Read-only source-consistency audit across the frozen activity cache.

Every molecule ID's activity records are grouped and all observed structure/parent variants are
kept. The audit is deterministic: files and activity IDs are sorted, variants are ordered by a
stable key, and no variant is discarded.

This module does not standardize or judge chemical equivalence: a variant difference is reported
as a source inconsistency, never resolved by picking one representative.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

AUDIT_VERSION = "layer-a-source-consistency-audit-v1"


def _variant_key(value: Any) -> str:
    if value is None:
        return "<null>"
    text = str(value)
    return text if text != "" else "<empty-string>"


def audit_cache_molecule_consistency(cache_dir: Path) -> dict[str, Any]:
    """Return a deterministic audit report over every activity payload in ``cache_dir``.

    For each ``molecule_chembl_id``:
      * activity_count;
      * distinct ``canonical_smiles`` including null;
      * distinct ``parent_molecule_chembl_id`` including null;
      * structure_availability_differs (null/empty and non-empty structures both present);
      * variants with their sorted activity IDs and source cache files.
    """
    cache_dir = Path(cache_dir)
    molecules: dict[str, dict[str, Any]] = {}
    files = sorted(cache_dir.glob("*.json"))
    total_activities = 0
    missing_molecule_id = 0
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            total_activities += 1
            mid = activity.get("molecule_chembl_id")
            if not mid:
                missing_molecule_id += 1
                continue
            mid = str(mid)
            rec = molecules.setdefault(
                mid,
                {
                    "activity_count": 0,
                    "structure_variants": {},
                    "parent_variants": {},
                    "files": set(),
                },
            )
            rec["activity_count"] += 1
            rec["files"].add(f.name)
            aid = str(activity.get("activity_id"))
            smiles = activity.get("canonical_smiles")
            parent = activity.get("parent_molecule_chembl_id")
            sk = _variant_key(smiles)
            pk = _variant_key(parent)
            sv = rec["structure_variants"].setdefault(
                sk, {"value": smiles, "activity_ids": [], "files": set()}
            )
            sv["activity_ids"].append(aid)
            sv["files"].add(f.name)
            pv = rec["parent_variants"].setdefault(
                pk, {"value": parent, "activity_ids": [], "files": set()}
            )
            pv["activity_ids"].append(aid)
            pv["files"].add(f.name)

    structure_conflicts: list[dict[str, Any]] = []
    parent_conflicts: list[dict[str, Any]] = []
    availability_conflicts: list[dict[str, Any]] = []
    clean_molecules = 0
    for mid in sorted(molecules):
        rec = molecules[mid]
        sv = rec["structure_variants"]
        pv = rec["parent_variants"]
        distinct_structures = len(sv)
        distinct_parents = len(pv)
        values = [v["value"] for v in sv.values()]
        has_missing = any(v is None or str(v).strip() == "" for v in values)
        has_present = any(v is not None and str(v).strip() != "" for v in values)
        availability_differs = bool(has_missing and has_present)
        if distinct_structures > 1 or distinct_parents > 1 or availability_differs:
            entry: dict[str, Any] = {
                "molecule_id": mid,
                "activity_count": rec["activity_count"],
                "distinct_canonical_smiles_including_null": distinct_structures,
                "distinct_parent_molecule_chembl_id_including_null": distinct_parents,
                "structure_availability_differs": availability_differs,
                "source_files": sorted(rec["files"]),
                "structure_variants": [
                    {
                        "canonical_smiles": sv[k]["value"],
                        "activity_ids": sorted(sv[k]["activity_ids"]),
                        "files": sorted(sv[k]["files"]),
                    }
                    for k in sorted(sv)
                ],
                "parent_variants": [
                    {
                        "parent_molecule_chembl_id": pv[k]["value"],
                        "activity_ids": sorted(pv[k]["activity_ids"]),
                        "files": sorted(pv[k]["files"]),
                    }
                    for k in sorted(pv)
                ],
            }
            if distinct_structures > 1:
                structure_conflicts.append(entry)
            if distinct_parents > 1:
                parent_conflicts.append(entry)
            if availability_differs:
                availability_conflicts.append(entry)
        else:
            clean_molecules += 1

    return {
        "audit_version": AUDIT_VERSION,
        "cache_dir_files": len(files),
        "activities_total": total_activities,
        "molecule_ids_audited": len(molecules),
        "activities_without_molecule_id": missing_molecule_id,
        "clean_molecule_ids": clean_molecules,
        "structure_conflict_count": len(structure_conflicts),
        "parent_conflict_count": len(parent_conflicts),
        "availability_conflict_count": len(availability_conflicts),
        "structure_conflicts": structure_conflicts,
        "parent_conflicts": parent_conflicts,
        "availability_conflicts": availability_conflicts,
    }


def molecule_records_from_cache(cache_dir: Path, *, audit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Deterministic molecule records preserving all observed variants and conflict metadata.

    For consistent molecules this returns one record per molecule. For a conflicting molecule,
    all observed variants are passed to the index builder (which marks the ID as a source
    conflict instead of selecting a representative).
    """
    cache_dir = Path(cache_dir)
    molecules: dict[str, dict[str, Any]] = {}
    for f in sorted(cache_dir.glob("*.json")):
        payload = json.loads(f.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            mid = activity.get("molecule_chembl_id")
            if not mid:
                continue
            mid = str(mid)
            rec = molecules.setdefault(
                mid,
                {
                    "molecule_id": mid,
                    "structure_values": set(),
                    "parent_values": set(),
                    "structure_variants": set(),
                    "parent_variants": set(),
                },
            )
            s = activity.get("canonical_smiles")
            p = activity.get("parent_molecule_chembl_id")
            rec["structure_values"].add(s)
            rec["parent_values"].add(p)
            rec["structure_variants"].add(_variant_key(s))
            rec["parent_variants"].add(_variant_key(p))
    out: list[dict[str, Any]] = []
    for mid in sorted(molecules):
        rec = molecules[mid]
        s_vals = sorted(rec["structure_values"], key=_variant_key)
        p_vals = sorted(rec["parent_values"], key=_variant_key)
        conflict = len(s_vals) > 1 or len(p_vals) > 1
        out.append(
            {
                "molecule_id": mid,
                "parent_molecule_id": None if len(p_vals) > 1 else p_vals[0],
                "raw_canonical_smiles": None if len(s_vals) > 1 else s_vals[0],
                "structure_variants": [x["value"] for x in sorted(
                    (
                        {"key": _variant_key(v), "value": v}
                        for v in s_vals
                    ),
                    key=lambda x: x["key"],
                )],
                "parent_variants": [x["value"] for x in sorted(
                    (
                        {"key": _variant_key(v), "value": v}
                        for v in p_vals
                    ),
                    key=lambda x: x["key"],
                )],
                "has_structure_conflict": len(s_vals) > 1,
                "has_parent_conflict": len(p_vals) > 1,
                "conflict": conflict,
            }
        )
    return out

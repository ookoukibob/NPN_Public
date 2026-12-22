"""Versioned identity index built from the frozen ChEMBL cache's molecule structures.

The index is a *derived* artifact. It records molecule structure availability and standardization
outcomes, including failures, and never silently drops a molecule from the ledger. Retrieval
buckets are lookup aids only; candidate comparison is always verified structurally by the
resolver.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..chem.errors import ChemError
from ..chem.standardize import standardize
from . import IDENTITY_POLICY_VERSION
from .identity import skeleton_key, stereo_signature

IDENTITY_INDEX_VERSION = "layer-a-identity-index-v3"


def _rdkit_version() -> str | None:
    try:
        import rdkit
        return str(rdkit.__version__)
    except Exception:  # noqa: BLE001
        return None

INDEX_COLUMNS = (
    "molecule_id",
    "parent_molecule_id",
    "raw_canonical_smiles",
    "status",
    "error_code",
    "error_message",
    "full_smiles",
    "full_inchikey",
    "full_connectivity",
    "full_formal_charge",
    "full_specified_stereo",
    "full_unspecified_stereo",
    "full_fragments",
    "parent_smiles",
    "parent_inchikey",
    "parent_connectivity",
    "parent_formal_charge",
    "parent_specified_stereo",
    "parent_unspecified_stereo",
    "removed_fragments",
    "parent_skeleton_key",
    "skeleton_key",
    "structure_variants",
    "parent_variants",
)

VALID_STATUSES = (
    "OK",
    "SOURCE_STRUCTURE_UNAVAILABLE",
    "PARSE_OR_STANDARDIZE_FAILED",
    "SOURCE_STRUCTURE_CONFLICT",
    "SOURCE_PARENT_CONFLICT",
)

def _variant_key(value: Any) -> str:
    if value is None:
        return "<null>"
    text = str(value)
    return text if text != "" else "<empty-string>"


class IndexValidationError(ValueError):
    """Raised when a persisted identity index fails manifest/schema/provenance validation."""


@dataclass
class IndexedMolecule:
    molecule_id: str
    parent_molecule_id: str | None
    raw_canonical_smiles: str | None
    status: str  # one of VALID_STATUSES
    error_code: str | None = None
    error_message: str | None = None
    full_smiles: str | None = None
    full_inchikey: str | None = None
    full_connectivity: str | None = None
    full_formal_charge: int | None = None
    full_specified_stereo: int | None = None
    full_unspecified_stereo: int | None = None
    full_fragments: tuple[str, ...] = ()
    parent_smiles: str | None = None
    parent_inchikey: str | None = None
    parent_connectivity: str | None = None
    parent_formal_charge: int | None = None
    parent_specified_stereo: int | None = None
    parent_unspecified_stereo: int | None = None
    removed_fragments: tuple[str, ...] = ()
    parent_skeleton_key: str | None = None
    skeleton_key: str | None = None
    structure_variants: list[str | None] = field(default_factory=list)
    parent_variants: list[str | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.full_fragments = tuple(self.full_fragments or ())
        self.removed_fragments = tuple(self.removed_fragments or ())
        self.structure_variants = list(self.structure_variants or [])
        self.parent_variants = list(self.parent_variants or [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "molecule_id": self.molecule_id,
            "parent_molecule_id": self.parent_molecule_id,
            "raw_canonical_smiles": self.raw_canonical_smiles,
            "status": self.status,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "full_smiles": self.full_smiles,
            "full_inchikey": self.full_inchikey,
            "full_connectivity": self.full_connectivity,
            "full_formal_charge": self.full_formal_charge,
            "full_specified_stereo": self.full_specified_stereo,
            "full_unspecified_stereo": self.full_unspecified_stereo,
            "full_fragments": list(self.full_fragments),
            "parent_smiles": self.parent_smiles,
            "parent_inchikey": self.parent_inchikey,
            "parent_connectivity": self.parent_connectivity,
            "parent_formal_charge": self.parent_formal_charge,
            "parent_specified_stereo": self.parent_specified_stereo,
            "parent_unspecified_stereo": self.parent_unspecified_stereo,
            "removed_fragments": list(self.removed_fragments),
            "parent_skeleton_key": self.parent_skeleton_key,
            "skeleton_key": self.skeleton_key,
            "structure_variants": json.dumps(self.structure_variants, ensure_ascii=False),
            "parent_variants": json.dumps(self.parent_variants, ensure_ascii=False),
        }


def standardize_molecule(molecule_id: str, parent_id: str | None, raw_smiles: str | None) -> IndexedMolecule:
    """Standardize one source molecule with explicit failure capture.

    Two standardized views are stored:

    * ``full_*``: the complete source structure with all fragments retained
      (``keep_all_fragments=True``), so salts and mixtures are not silently reduced;
    * ``parent_*``: the fragment-selected parent structure (derived; ``keep_all_fragments=False``).
    """
    if not raw_smiles:
        return IndexedMolecule(
            molecule_id=molecule_id,
            parent_molecule_id=parent_id,
            raw_canonical_smiles=None,
            status="SOURCE_STRUCTURE_UNAVAILABLE",
        )
    try:
        full = standardize(raw_smiles, keep_all_fragments=True, compute_tautomer=False)
    except ChemError as exc:
        return IndexedMolecule(
            molecule_id=molecule_id,
            parent_molecule_id=parent_id,
            raw_canonical_smiles=raw_smiles,
            status="PARSE_OR_STANDARDIZE_FAILED",
            error_code=exc.code.value,
            error_message=exc.message[:300],
        )
    if len(full.fragments) > 1:
        parent = standardize(raw_smiles, keep_all_fragments=False, compute_tautomer=False)
    else:
        parent = full
    full_stereo = stereo_signature(full.canonical_smiles)
    parent_stereo = stereo_signature(parent.canonical_smiles)
    return IndexedMolecule(
        molecule_id=molecule_id,
        parent_molecule_id=parent_id,
        raw_canonical_smiles=raw_smiles,
        status="OK",
        full_smiles=full.canonical_smiles,
        full_inchikey=full.inchikey,
        full_connectivity=full.inchikey_skeleton,
        full_formal_charge=int(full.formal_charge),
        full_specified_stereo=int(full_stereo.get("specified_count", 0)),
        full_unspecified_stereo=int(full_stereo.get("unspecified_count", 0)),
        full_fragments=tuple(full.fragments),
        parent_smiles=parent.canonical_smiles,
        parent_inchikey=parent.inchikey,
        parent_connectivity=parent.inchikey_skeleton,
        parent_formal_charge=int(parent.formal_charge),
        parent_specified_stereo=int(parent_stereo.get("specified_count", 0)),
        parent_unspecified_stereo=int(parent_stereo.get("unspecified_count", 0)),
        removed_fragments=tuple(parent.removed_fragments),
        parent_skeleton_key=skeleton_key(parent.canonical_smiles),
        skeleton_key=skeleton_key(full.canonical_smiles),
    )


class IdentityIndex:
    """In-memory identity index with explicit retrieval buckets and a versioned manifest."""

    def __init__(self, entries: Iterable[IndexedMolecule], manifest: dict[str, Any] | None = None) -> None:
        self.entries: dict[str, IndexedMolecule] = {e.molecule_id: e for e in sorted(entries, key=lambda x: x.molecule_id)}
        self.manifest: dict[str, Any] = manifest or {}
        self._build_buckets()

    def _build_buckets(self) -> None:
        self.by_parent_inchikey: dict[str, list[str]] = {}
        self.by_parent_connectivity: dict[str, list[str]] = {}
        self.by_full_inchikey: dict[str, list[str]] = {}
        self.by_full_connectivity: dict[str, list[str]] = {}
        self.by_parent_smiles: dict[str, list[str]] = {}
        self.by_full_smiles: dict[str, list[str]] = {}
        self.by_parent_skeleton: dict[str, list[str]] = {}
        self.by_full_skeleton: dict[str, list[str]] = {}
        # Conflict entries are indexed by the keys of every observed source variant so that a
        # query matching any variant reaches the explicit conflict state instead of NO_MATCH.
        # The conflict entry itself is never used for exact identity.
        self.conflicted_ids: set[str] = set()
        for entry in self.entries.values():
            if entry.status == "OK":
                keys_list = [(entry, entry)]
            elif entry.status in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
                self.conflicted_ids.add(entry.molecule_id)
                keys_list = []
                for raw in (entry.structure_variants or [entry.raw_canonical_smiles]):
                    if raw is None:
                        continue
                    try:
                        probe = standardize_molecule(f"{entry.molecule_id}::variant", None, raw)
                    except Exception:  # noqa: BLE001
                        continue
                    if probe.status == "OK":
                        keys_list.append((entry, probe))
            else:
                continue
            for entry_obj, key_obj in keys_list:
                for bucket, key in (
                    (self.by_parent_inchikey, key_obj.parent_inchikey),
                    (self.by_parent_connectivity, key_obj.parent_connectivity),
                    (self.by_full_inchikey, key_obj.full_inchikey),
                    (self.by_full_connectivity, key_obj.full_connectivity),
                    (self.by_parent_smiles, key_obj.parent_smiles),
                    (self.by_full_smiles, key_obj.full_smiles),
                    (self.by_parent_skeleton, key_obj.parent_skeleton_key),
                    (self.by_full_skeleton, key_obj.skeleton_key),
                ):
                    if key:
                        bucket.setdefault(key, []).append(entry_obj.molecule_id)

    @classmethod
    def build_from_molecule_records(
        cls,
        records: Iterable[dict[str, Any]],
        *,
        source_provenance: dict[str, Any],
        allow_rebuild: bool = False,
    ) -> "IdentityIndex":
        """Build entries from molecule records and compute a self-describing manifest.

        Each record needs ``molecule_id``. Variants may be passed either as ``structure_variants``
        and ``parent_variants`` lists (all observed source values, including null) or as singular
        ``raw_canonical_smiles`` / ``parent_molecule_id``. Duplicate molecule IDs with differing
        variants are NOT resolved first-seen-wins: every observed variant is preserved in the
        index and the molecule is explicitly marked ``SOURCE_STRUCTURE_CONFLICT`` (and/or
        ``SOURCE_PARENT_CONFLICT``), which makes the resolver abstain. Records that repeat the
        same value are accepted as one consistent entry.
        """
        import sys
        import time

        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            mid = str(rec["molecule_id"])
            grouped.setdefault(mid, []).append(rec)

        def _values(recs: list[dict[str, Any]], key_list: str, key_single: str) -> list[Any]:
            vals: list[Any] = []
            for rec in recs:
                if key_list in rec and rec[key_list] is not None:
                    for v in rec[key_list]:
                        vals.append(v)
                elif key_list in rec and rec[key_list] == []:
                    continue
                elif key_single in rec:
                    vals.append(rec.get(key_single))
            # unique preserving sorted deterministic order; None/empty-string key kept distinct
            uniq: dict[str, Any] = {}
            for v in vals:
                uniq[_variant_key(v)] = v
            return [uniq[k] for k in sorted(uniq)]

        entries: list[IndexedMolecule] = []
        total = len(grouped)
        t0 = time.time()
        for i, mid in enumerate(sorted(grouped), 1):
            recs = grouped[mid]
            s_vals = _values(recs, "structure_variants", "raw_canonical_smiles")
            p_vals = _values(recs, "parent_variants", "parent_molecule_id")
            s_conflict = len(s_vals) > 1
            p_conflict = len(p_vals) > 1
            if s_conflict or p_conflict:
                if s_conflict:
                    status = "SOURCE_STRUCTURE_CONFLICT"
                    reason = f"source molecule has {len(s_vals)} distinct canonical_smiles variants"
                else:
                    status = "SOURCE_PARENT_CONFLICT"
                    reason = f"source molecule has {len(p_vals)} distinct parent_molecule_chembl_id variants"
                entries.append(
                    IndexedMolecule(
                        molecule_id=mid,
                        parent_molecule_id=None if p_conflict else (p_vals[0] if p_vals else None),
                        raw_canonical_smiles=None if s_conflict else (s_vals[0] if s_vals else None),
                        status=status,
                        error_code=status,
                        error_message=reason,
                        structure_variants=s_vals,
                        parent_variants=p_vals,
                    )
                )
            else:
                entry = standardize_molecule(
                    mid,
                    p_vals[0] if p_vals else None,
                    s_vals[0] if s_vals else None,
                )
                entry.structure_variants = s_vals
                entry.parent_variants = p_vals
                entries.append(entry)
            if i % 25000 == 0:
                print(f"identity index: standardized {i}/{total} in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        index = cls(entries)
        index.manifest = index._compute_manifest(source_provenance)
        return index

    def _compute_manifest(self, source_provenance: dict[str, Any]) -> dict[str, Any]:
        entries = list(self.entries.values())
        ok = [e for e in entries if e.status == "OK"]
        missing = [e for e in entries if e.status == "SOURCE_STRUCTURE_UNAVAILABLE"]
        failed = [e for e in entries if e.status == "PARSE_OR_STANDARDIZE_FAILED"]
        s_conflicts = [e for e in entries if e.status == "SOURCE_STRUCTURE_CONFLICT"]
        p_conflicts = [e for e in entries if e.status == "SOURCE_PARENT_CONFLICT"]

        full_ik_buckets = self.by_full_inchikey
        parent_ik_buckets = self.by_parent_inchikey
        full_smiles_buckets: dict[str, list[str]] = {}
        parent_smiles_buckets: dict[str, list[str]] = {}
        for e in ok:
            if e.full_smiles:
                full_smiles_buckets.setdefault(e.full_smiles, []).append(e.molecule_id)
            if e.parent_smiles:
                parent_smiles_buckets.setdefault(e.parent_smiles, []).append(e.molecule_id)

        def dup(buckets: dict[str, list[str]]) -> dict[str, Any]:
            groups = {k: v for k, v in buckets.items() if len(v) > 1}
            return {
                "duplicate_groups": len(groups),
                "rows_in_duplicate_groups": sum(len(v) for v in groups.values()),
                "largest_group": max((len(v) for v in groups.values()), default=0),
                "examples": [
                    {"key": k, "molecule_ids": sorted(v)[:12]}
                    for k, v in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
                ],
            }

        parent_map: dict[str, set[str]] = {}
        for e in entries:
            if e.parent_molecule_id:
                parent_map.setdefault(e.parent_molecule_id, set()).add(e.molecule_id)
        multi_parent = {p: sorted(v) for p, v in parent_map.items() if len(v) > 1}
        parent_differs = [e for e in entries if e.parent_molecule_id and e.parent_molecule_id != e.molecule_id]
        parents_present = [p for p in parent_map if p in self.entries]

        manifest = {
            "index_version": IDENTITY_INDEX_VERSION,
            "identity_policy_version": IDENTITY_POLICY_VERSION,
            "rdkit_version": _rdkit_version(),
            "python_version": __import__("platform").python_version(),
            "pandas_version": __import__("pandas").__version__,
            "numpy_version": __import__("numpy").__version__,
            "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_provenance": dict(source_provenance),
            "counts": {
                "molecules_total": len(entries),
                "ok": len(ok),
                "source_structure_unavailable": len(missing),
                "parse_or_standardize_failed": len(failed),
                "with_raw_canonical_smiles": sum(1 for e in entries if e.raw_canonical_smiles),
                "with_full_inchikey": sum(1 for e in ok if e.full_inchikey),
                "source_structure_conflicts": len(s_conflicts),
                "source_parent_conflicts": len(p_conflicts),
            },
            "failure_codes": {
                code: sum(1 for e in failed if e.error_code == code)
                for code in sorted({e.error_code for e in failed if e.error_code})
            },
            "conflict_examples": [
                {"molecule_id": e.molecule_id, "status": e.status,
                 "structure_variants": list(e.structure_variants),
                 "parent_variants": list(e.parent_variants)}
                for e in (s_conflicts + p_conflicts)[:10]
            ],
            "relationships": {
                "distinct_parent_ids": len(parent_map),
                "parent_ids_with_multiple_molecule_ids": len(multi_parent),
                "molecules_where_parent_differs": len(parent_differs),
                "parent_ids_present_as_molecule_records": len(parents_present),
                "parent_multiple_examples": [
                    {"parent_id": p, "molecule_ids": v[:12]}
                    for p, v in sorted(multi_parent.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
                ],
            },
            "duplicate_checks": {
                "full_inchikey": dup(full_ik_buckets),
                "parent_inchikey": dup(parent_ik_buckets),
                "full_smiles": dup(full_smiles_buckets),
                "parent_smiles": dup(parent_smiles_buckets),
            },
            "missing_structure_examples": sorted(e.molecule_id for e in missing)[:10],
            "failure_examples": [
                {"molecule_id": e.molecule_id, "code": e.error_code, "message": e.error_message}
                for e in failed[:10]
            ],
        }
        return manifest

    def get(self, molecule_id: str) -> IndexedMolecule | None:
        return self.entries.get(molecule_id)

    def candidate_ids(self, keys: dict[str, str | None]) -> list[str]:
        ids: set[str] = set()
        lookups = (
            (self.by_parent_inchikey, keys.get("parent_inchikey")),
            (self.by_parent_connectivity, keys.get("parent_connectivity")),
            (self.by_full_inchikey, keys.get("full_inchikey")),
            (self.by_full_connectivity, keys.get("full_connectivity")),
            (self.by_parent_smiles, keys.get("parent_smiles")),
            (self.by_full_smiles, keys.get("full_smiles")),
            (self.by_parent_skeleton, keys.get("parent_skeleton_key")),
            (self.by_full_skeleton, keys.get("full_skeleton_key")),
        )
        for bucket, key in lookups:
            if key and key in bucket:
                ids.update(bucket[key])
        return sorted(ids)

    # --- persistence -----------------------------------------------------

    def save_parquet(self, path: Path, manifest_path: Path) -> None:
        """Serialize the index parquet and write its self-describing manifest.

        The manifest records the parquet SHA256, row/column counts and the source provenance
        inherited from the build. Saving never rewrites any source artifact.
        """
        import hashlib

        import pandas as pd

        path = Path(path)
        manifest_path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for e in self.entries.values():
            d = e.to_dict()
            d["full_fragments"] = json.dumps(list(e.full_fragments))
            d["removed_fragments"] = json.dumps(list(e.removed_fragments))
            d["structure_variants"] = json.dumps(list(e.structure_variants), ensure_ascii=False)
            d["parent_variants"] = json.dumps(list(e.parent_variants), ensure_ascii=False)
            payload.append(d)
        df = pd.DataFrame(payload, columns=list(INDEX_COLUMNS))
        df.to_parquet(path, index=False)
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        manifest = dict(self.manifest)
        manifest["outputs"] = {
            "parquet_path": str(path),
            "parquet_sha256": h.hexdigest(),
            "rows": int(len(df)),
            "columns": len(INDEX_COLUMNS),
            "columns_list": list(INDEX_COLUMNS),
            "bytes": int(path.stat().st_size),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self.manifest = manifest

    @staticmethod
    def validate_persisted(
        path: Path,
        manifest_path: Path | None,
        *,
        expected_source: dict[str, Any],
        expected_snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate a persisted parquet+manifest against the frozen artifacts, failing closed.

        Rules:
          * manifest file must exist and be valid JSON object;
          * parquet must exist and SHA256 must equal manifest outputs.parquet_sha256;
          * row/column counts must equal manifest outputs.rows/columns and columns_list must
            equal the required INDEX_COLUMNS exactly (no missing and no unexpected columns);
          * index_version and identity_policy_version must be the supported constants;
          * manifest must record the RDKit version and the build source provenance:
            snapshot_id, cache content/manifest hashes, candidate hash/manifest hash;
          * every recorded source hash must equal the currently loaded frozen artifacts;
          * every row must have a non-empty, unique molecule_id and a valid status;
          * OK rows must have full standardized fields and internally consistent states;
          * conflict rows must keep at least two distinct observed variants and no resolved
            raw structure representative.
        Returns a validation summary dict. Raises ``IndexValidationError`` on any failure.
        """
        import hashlib

        import pandas as pd

        path = Path(path)
        if manifest_path is None:
            raise IndexValidationError("persisted index requires a manifest path; missing manifest")
        manifest_path = Path(manifest_path)
        if not path.is_file():
            raise IndexValidationError(f"persisted index parquet missing: {path}")
        if not manifest_path.is_file():
            raise IndexValidationError(f"persisted index manifest missing: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise IndexValidationError(f"manifest is not valid JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise IndexValidationError("manifest root must be a JSON object")
        output = manifest.get("outputs")
        if not isinstance(output, dict):
            raise IndexValidationError("manifest has no outputs block (missing output hash)")
        expected_sha = output.get("parquet_sha256")
        if not expected_sha or not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise IndexValidationError("manifest outputs.parquet_sha256 missing or malformed")
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if actual_sha != expected_sha:
            raise IndexValidationError(
                f"parquet SHA256 mismatch: actual {actual_sha} != manifest {expected_sha}"
            )
        if manifest.get("index_version") != IDENTITY_INDEX_VERSION:
            raise IndexValidationError(
                f"unsupported index_version {manifest.get('index_version')!r}; supported is "
                f"{IDENTITY_INDEX_VERSION!r}"
            )
        if manifest.get("identity_policy_version") != IDENTITY_POLICY_VERSION:
            raise IndexValidationError(
                f"unsupported identity_policy_version {manifest.get('identity_policy_version')!r}; "
                f"supported is {IDENTITY_POLICY_VERSION!r}"
            )
        rdkit_version = manifest.get("rdkit_version")
        if not rdkit_version:
            raise IndexValidationError("manifest has no rdkit_version")
        try:
            import rdkit
            current_rdkit = str(rdkit.__version__)
        except Exception as exc:  # noqa: BLE001
            raise IndexValidationError(f"RDKit unavailable for version validation: {exc}") from exc
        if str(rdkit_version) != current_rdkit:
            raise IndexValidationError(
                f"RDKit version mismatch: index built with {rdkit_version!r}, current is {current_rdkit!r}"
            )
        source = manifest.get("source_provenance")
        if not isinstance(source, dict):
            raise IndexValidationError("manifest has no source_provenance")
        if expected_snapshot_id is not None and source.get("snapshot_id") != expected_snapshot_id:
            raise IndexValidationError(
                f"index snapshot_id {source.get('snapshot_id')!r} != frozen snapshot {expected_snapshot_id!r}"
            )
        for key in (
            "snapshot_id",
            "cache_content_sha256",
            "cache_manifest_sha256",
            "candidate_sha256",
            "candidate_manifest_sha256",
        ):
            if not expected_source.get(key):
                raise IndexValidationError(f"expected frozen source hash missing: {key}")
            if source.get(key) != expected_source.get(key):
                raise IndexValidationError(
                    f"index source provenance mismatch for {key}: "
                    f"{source.get(key)!r} != {expected_source.get(key)!r}"
                )
        try:
            df = pd.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            raise IndexValidationError(f"parquet unreadable/corrupted: {exc}") from exc
        columns = tuple(str(c) for c in df.columns)
        if columns != INDEX_COLUMNS:
            missing = [c for c in INDEX_COLUMNS if c not in columns]
            unexpected = [c for c in columns if c not in INDEX_COLUMNS]
            raise IndexValidationError(
                f"parquet schema mismatch: missing={missing} unexpected={unexpected} order_ok="
                f"{columns == INDEX_COLUMNS}"
            )
        if int(output.get("rows", -1)) != int(len(df)):
            raise IndexValidationError(
                f"row count mismatch: parquet {len(df)} != manifest outputs.rows {output.get('rows')}"
            )
        if int(output.get("columns", -1)) != len(columns):
            raise IndexValidationError(
                f"column count mismatch: parquet {len(columns)} != manifest outputs.columns {output.get('columns')}"
            )
        if list(output.get("columns_list") or []) != list(INDEX_COLUMNS):
            raise IndexValidationError("manifest outputs.columns_list does not match INDEX_COLUMNS")
        if df["molecule_id"].isna().any():
            raise IndexValidationError("parquet contains null molecule_id")
        ids = df["molecule_id"].astype(str).tolist()
        if any(not x.strip() for x in ids):
            raise IndexValidationError("parquet contains empty molecule_id")
        if len(set(ids)) != len(ids):
            raise IndexValidationError("parquet contains duplicate molecule_id rows")
        bad_status = sorted(set(df["status"].astype(str)) - set(VALID_STATUSES))
        if bad_status:
            raise IndexValidationError(f"parquet contains invalid status values: {bad_status}")
        # OK rows must have the essential standardized fields; every other row must not pretend.
        ok_mask = df["status"].astype(str) == "OK"
        ok = df[ok_mask]
        for col in ("full_smiles", "full_inchikey", "parent_smiles", "parent_inchikey",
                    "full_connectivity", "parent_connectivity", "raw_canonical_smiles"):
            if ok[col].isna().any() or (ok[col].astype(str).str.strip() == "").any():
                raise IndexValidationError(f"OK rows missing required field {col}")
        for col in ("full_formal_charge", "parent_formal_charge", "full_unspecified_stereo",
                    "parent_unspecified_stereo"):
            if ok[col].isna().any():
                raise IndexValidationError(f"OK rows missing required integer field {col}")
        non_ok_mask = ~ok_mask
        non_ok = df[non_ok_mask]
        if not non_ok.empty:
            for col in ("full_smiles", "full_inchikey", "parent_smiles", "parent_inchikey"):
                if non_ok[col].notna().any():
                    raise IndexValidationError(
                        f"non-OK rows must not carry standardized {col} values"
                    )
        for status in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
            rows = df[df["status"].astype(str) == status]
            for _, row in rows.iterrows():
                variants = json.loads(row["structure_variants"]) if status == "SOURCE_STRUCTURE_CONFLICT" else json.loads(row["parent_variants"])
                keys = {("<null>" if v is None else (str(v) if str(v) != "" else "<empty-string>")) for v in variants}
                if len(keys) < 2:
                    raise IndexValidationError(
                        f"{status} row {row['molecule_id']} does not preserve >=2 distinct variants"
                    )
                raw_val = row["raw_canonical_smiles"]
                raw_missing = raw_val is None or (isinstance(raw_val, float) and raw_val != raw_val) or raw_val is pd.NA
                if status == "SOURCE_STRUCTURE_CONFLICT" and not raw_missing:
                    raise IndexValidationError(
                        f"SOURCE_STRUCTURE_CONFLICT row {row['molecule_id']} must not select a raw structure"
                    )
                parent_val = row["parent_molecule_id"]
                parent_missing = parent_val is None or (isinstance(parent_val, float) and parent_val != parent_val) or parent_val is pd.NA
                if status == "SOURCE_PARENT_CONFLICT" and not parent_missing:
                    raise IndexValidationError(
                        f"SOURCE_PARENT_CONFLICT row {row['molecule_id']} must not select a parent"
                    )
        return {
            "ok": True,
            "parquet_sha256": actual_sha,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "rows": int(len(df)),
            "columns": len(columns),
            "index_version": manifest.get("index_version"),
            "identity_policy_version": manifest.get("identity_policy_version"),
            "rdkit_version": rdkit_version,
            "source_provenance": source,
            "status_counts": {str(k): int(v) for k, v in df["status"].astype(str).value_counts().sort_index().items()},
        }

    @classmethod
    def load_validated(
        cls,
        path: Path,
        manifest_path: Path,
        *,
        expected_source: dict[str, Any],
        expected_snapshot_id: str | None = None,
    ) -> tuple["IdentityIndex", dict[str, Any]]:
        """Load a persisted index ONLY after ``validate_persisted`` succeeds.

        Returns ``(index, validation_summary)``. No silent rebuild, no schema relaxation.
        """
        import pandas as pd

        summary = cls.validate_persisted(
            path, manifest_path, expected_source=expected_source, expected_snapshot_id=expected_snapshot_id
        )
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        df = pd.read_parquet(path)
        entries: list[IndexedMolecule] = []
        def opt_int(value):
            if value is None:
                return None
            try:
                if value != value:
                    return None
            except Exception:
                pass
            try:
                return int(value)
            except Exception:
                return None
        def opt_str(value):
            if value is None:
                return None
            try:
                if value != value:
                    return None
            except Exception:
                pass
            return None if value == "" else str(value)
        def opt_list(value):
            if value is None:
                return []
            if value != value:
                return []
            return json.loads(value)
        for row in df.to_dict("records"):
            entries.append(
                IndexedMolecule(
                    molecule_id=str(row["molecule_id"]),
                    parent_molecule_id=opt_str(row.get("parent_molecule_id")),
                    raw_canonical_smiles=opt_str(row.get("raw_canonical_smiles")),
                    status=str(row["status"]),
                    error_code=opt_str(row.get("error_code")),
                    error_message=opt_str(row.get("error_message")),
                    full_smiles=opt_str(row.get("full_smiles")),
                    full_inchikey=opt_str(row.get("full_inchikey")),
                    full_connectivity=opt_str(row.get("full_connectivity")),
                    full_formal_charge=opt_int(row.get("full_formal_charge")),
                    full_specified_stereo=opt_int(row.get("full_specified_stereo")),
                    full_unspecified_stereo=opt_int(row.get("full_unspecified_stereo")),
                    full_fragments=tuple(json.loads(row["full_fragments"])) if row.get("full_fragments") and str(row.get("full_fragments")) != "nan" else (),
                    parent_smiles=opt_str(row.get("parent_smiles")),
                    parent_inchikey=opt_str(row.get("parent_inchikey")),
                    parent_connectivity=opt_str(row.get("parent_connectivity")),
                    parent_formal_charge=opt_int(row.get("parent_formal_charge")),
                    parent_specified_stereo=opt_int(row.get("parent_specified_stereo")),
                    parent_unspecified_stereo=opt_int(row.get("parent_unspecified_stereo")),
                    removed_fragments=tuple(json.loads(row["removed_fragments"])) if row.get("removed_fragments") and str(row.get("removed_fragments")) != "nan" else (),
                    parent_skeleton_key=opt_str(row.get("parent_skeleton_key")),
                    skeleton_key=opt_str(row.get("skeleton_key")),
                    structure_variants=opt_list(row.get("structure_variants")),
                    parent_variants=opt_list(row.get("parent_variants")),
                )
            )
        index = cls(entries, manifest)
        return index, summary

    @classmethod
    def load_parquet(cls, path: Path, manifest_path: Path | None = None) -> "IdentityIndex":
        """Legacy unaudited loader; kept for backwards-compatible fixture reads only.

        Callers loading a persisted production index should use ``load_validated``. This method
        never claims the manifest matches the parquet.
        """
        import pandas as pd

        df = pd.read_parquet(path)
        entries = []
        def opt_int(value):
            if value is None:
                return None
            try:
                if value != value:
                    return None
            except Exception:
                pass
            try:
                return int(value)
            except Exception:
                return None
        def opt_str(value):
            if value is None:
                return None
            try:
                if value != value:
                    return None
            except Exception:
                pass
            return None if value == "" else str(value)
        def opt_list(value):
            if value is None:
                return []
            if value != value:
                return []
            return json.loads(value)
        for row in df.to_dict("records"):
            entries.append(
                IndexedMolecule(
                    molecule_id=str(row["molecule_id"]),
                    parent_molecule_id=opt_str(row.get("parent_molecule_id")),
                    raw_canonical_smiles=opt_str(row.get("raw_canonical_smiles")),
                    status=str(row["status"]),
                    error_code=opt_str(row.get("error_code")),
                    error_message=opt_str(row.get("error_message")),
                    full_smiles=opt_str(row.get("full_smiles")),
                    full_inchikey=opt_str(row.get("full_inchikey")),
                    full_connectivity=opt_str(row.get("full_connectivity")),
                    full_formal_charge=opt_int(row.get("full_formal_charge")),
                    full_specified_stereo=opt_int(row.get("full_specified_stereo")),
                    full_unspecified_stereo=opt_int(row.get("full_unspecified_stereo")),
                    full_fragments=tuple(json.loads(row["full_fragments"])) if row.get("full_fragments") and str(row.get("full_fragments")) != "nan" else (),
                    parent_smiles=opt_str(row.get("parent_smiles")),
                    parent_inchikey=opt_str(row.get("parent_inchikey")),
                    parent_connectivity=opt_str(row.get("parent_connectivity")),
                    parent_formal_charge=opt_int(row.get("parent_formal_charge")),
                    parent_specified_stereo=opt_int(row.get("parent_specified_stereo")),
                    parent_unspecified_stereo=opt_int(row.get("parent_unspecified_stereo")),
                    removed_fragments=tuple(json.loads(row["removed_fragments"])) if row.get("removed_fragments") and str(row.get("removed_fragments")) != "nan" else (),
                    parent_skeleton_key=opt_str(row.get("parent_skeleton_key")),
                    skeleton_key=opt_str(row.get("skeleton_key")),
                    structure_variants=opt_list(row.get("structure_variants")),
                    parent_variants=opt_list(row.get("parent_variants")),
                )
            )
        manifest = {}
        if manifest_path is not None and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(entries, manifest)

    def bucket_statistics(self) -> dict[str, Any]:
        def stats(b: dict[str, list[str]]) -> dict[str, Any]:
            sizes = [len(v) for v in b.values()]
            return {
                "buckets": len(b),
                "max_size": max(sizes, default=0),
                "mean_size": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
            }

        return {
            "parent_inchikey": stats(self.by_parent_inchikey),
            "parent_connectivity": stats(self.by_parent_connectivity),
            "full_inchikey": stats(self.by_full_inchikey),
            "full_connectivity": stats(self.by_full_connectivity),
            "parent_smiles": stats(self.by_parent_smiles),
        }

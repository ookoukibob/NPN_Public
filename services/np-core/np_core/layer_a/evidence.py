"""Offline raw evidence adapter (Layer A).

Architecture contract:

* **Frozen cache = raw source of experimental records.** The complete original activity payload
  from the cache JSON is preserved verbatim under ``raw_source_payload``. No normalization is
  applied to it.
* **Candidate artifact = population/disposition index.** Candidate-derived columns are attached
  separately under ``candidate_metadata`` and are joined on ``activity_id``. They never overwrite
  raw fields.
* **Join key**: ``activity_id``. It is verified unique and non-null in the cache at load time.
* **No external requests, no database.** Only frozen JSON files are read.

The adapter is deterministic: records are returned sorted by ``activity_id`` and both the raw
payload and the candidate metadata retain every source field (including ``None`` and empty
strings; no value is coerced, stripped, neutralized, or dropped).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from . import FROZEN_SOURCE_VERSION

LAYER_A_ADAPTER_VERSION = FROZEN_SOURCE_VERSION


class FrozenEvidenceError(RuntimeError):
    pass


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _py_value(value: Any) -> Any:
    """Convert a candidate-DataFrame scalar to a JSON-serializable Python value.

    Only used for candidate-derived metadata. Raw cache payloads are not passed through this
    function and keep exactly the JSON values loaded from disk.
    """
    if value is None or value is pd.NA:
        return None
    if _is_nan(value):
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes, dict, list)):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            return str(value)
    if isinstance(value, (str, int, bool, float, list, dict)):
        return value
    return str(value)


def load_cache_records(cache_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Load the frozen cache by activity_id, verifying uniqueness and non-null IDs.

    Returns ``(records_by_activity_id, activity_id_to_source_file, stats)``. If duplicate or null
    activity IDs exist, raises ``FrozenEvidenceError``: the join key would not be safe.
    """
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise FrozenEvidenceError(f"cache directory missing: {cache_dir}")
    records: dict[str, dict[str, Any]] = {}
    file_map: dict[str, str] = {}
    files = sorted(cache_dir.glob("*.json"))
    n_activities = 0
    for f in files:
        payload = json.loads(f.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            n_activities += 1
            aid = activity.get("activity_id")
            if aid is None or str(aid).strip() == "":
                raise FrozenEvidenceError(f"null activity_id in {f.name}")
            key = str(aid)
            if key in records:
                raise FrozenEvidenceError(f"duplicate activity_id {key} in cache")
            # Preserve every original field as loaded from JSON, untouched.
            records[key] = dict(activity)
            file_map[key] = f.name
    return records, file_map, {"files": len(files), "activities": n_activities, "unique_activity_ids": len(records)}


@dataclass
class CandidateIndex:
    """Candidate metadata keyed by activity_id, loaded read-only into compact column storage."""

    path: str
    sha256: str
    rows: int
    columns: tuple[str, ...]
    activity_ids: tuple[str, ...]
    column_values: dict[str, tuple[Any, ...]]
    id_to_position: dict[str, int]

    @classmethod
    def load(cls, parquet_path: Path) -> "CandidateIndex":
        parquet_path = Path(parquet_path)
        h = hashlib.sha256()
        with parquet_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        df = pd.read_parquet(parquet_path)
        if "activity_id" not in df.columns:
            raise FrozenEvidenceError("candidate artifact has no activity_id column")
        ids = df["activity_id"]
        if ids.isna().any():
            raise FrozenEvidenceError("candidate artifact contains null activity_id")
        ids_str = ids.astype(str).tolist()
        if len(set(ids_str)) != len(ids_str):
            raise FrozenEvidenceError("candidate artifact contains duplicate activity_id")
        columns = tuple(str(c) for c in df.columns)
        column_values = {
            str(col): tuple(_py_value(v) for v in df[col].tolist())
            for col in df.columns
            if str(col) != "activity_id"
        }
        id_to_position = {aid: i for i, aid in enumerate(ids_str)}
        return cls(
            path=str(parquet_path),
            sha256=h.hexdigest(),
            rows=int(len(df)),
            columns=columns,
            activity_ids=tuple(ids_str),
            column_values=column_values,
            id_to_position=id_to_position,
        )

    def metadata_for(self, activity_id: str) -> dict[str, Any] | None:
        pos = self.id_to_position.get(activity_id)
        if pos is None:
            return None
        return {col: values[pos] for col, values in self.column_values.items()}


class RawEvidenceStore:
    """Offline Layer A raw evidence store built from frozen files."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        candidate_path: Path,
        snapshot_id: str,
        cache_manifest_path: Path,
        candidate_manifest_path: Path,
        cache_content_sha256: str,
        cache_manifest_sha256: str,
        candidate_sha256: str,
        candidate_manifest_sha256: str,
        cache_files: int,
        cache_activities: int,
        cache_activity_ids_sha256: str,
        candidate_rows: int,
        cache_records: dict[str, dict[str, Any]],
        file_map: dict[str, str],
        candidate_index: CandidateIndex,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.candidate_path = Path(candidate_path)
        self.snapshot_id = snapshot_id
        self.cache_manifest_path = Path(cache_manifest_path)
        self.candidate_manifest_path = Path(candidate_manifest_path)
        self.cache_content_sha256 = cache_content_sha256
        self.cache_manifest_sha256 = cache_manifest_sha256
        self.candidate_sha256 = candidate_sha256
        self.candidate_manifest_sha256 = candidate_manifest_sha256
        self.cache_files = cache_files
        self.cache_activities = cache_activities
        self.cache_activity_ids_sha256 = cache_activity_ids_sha256
        self.candidate_rows = candidate_rows
        self._cache_records = cache_records
        self._file_map = file_map
        self._candidate_index = candidate_index
        self._molecule_to_activity_ids: dict[str, list[str]] = {}
        self._parent_to_activity_ids: dict[str, list[str]] = {}
        self._build_molecule_buckets()

    @classmethod
    def build(
        cls,
        *,
        cache_dir: Path,
        candidate_path: Path,
        snapshot_id: str,
        cache_manifest_path: Path,
        candidate_manifest_path: Path,
        cache_content_sha256: str,
        cache_manifest_sha256: str,
        candidate_sha256: str,
        candidate_manifest_sha256: str,
    ) -> "RawEvidenceStore":
        records, file_map, stats = load_cache_records(cache_dir)
        cidx = CandidateIndex.load(candidate_path)
        # Activity ID set equality is a pre-condition for attaching candidate metadata. A
        # mismatch is an artifact integrity error, not something to silently repair.
        cache_ids = set(records)
        cand_ids = set(cidx.activity_ids)
        if cache_ids != cand_ids:
            missing = sorted(cache_ids - cand_ids)[:5]
            extra = sorted(cand_ids - cache_ids)[:5]
            raise FrozenEvidenceError(
                f"cache/candidate activity_id sets differ: missing={len(cache_ids - cand_ids)} "
                f"extra={len(cand_ids - cache_ids)} examples missing={missing} extra={extra}"
            )
        sorted_ids = sorted(cache_ids)
        ids_hash = hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest()
        return cls(
            cache_dir=cache_dir,
            candidate_path=candidate_path,
            snapshot_id=snapshot_id,
            cache_manifest_path=cache_manifest_path,
            candidate_manifest_path=candidate_manifest_path,
            cache_content_sha256=cache_content_sha256,
            cache_manifest_sha256=cache_manifest_sha256,
            candidate_sha256=candidate_sha256,
            candidate_manifest_sha256=candidate_manifest_sha256,
            cache_files=stats["files"],
            cache_activities=stats["activities"],
            cache_activity_ids_sha256=ids_hash,
            candidate_rows=cidx.rows,
            cache_records=records,
            file_map=file_map,
            candidate_index=cidx,
        )

    def _build_molecule_buckets(self) -> None:
        by_mol: dict[str, list[str]] = {}
        by_parent: dict[str, list[str]] = {}
        for aid, payload in self._cache_records.items():
            mid = payload.get("molecule_chembl_id")
            pm = payload.get("parent_molecule_chembl_id")
            if mid:
                by_mol.setdefault(str(mid), []).append(aid)
            if pm:
                by_parent.setdefault(str(pm), []).append(aid)
        for d in (by_mol, by_parent):
            for k in d:
                d[k].sort()
        self._molecule_to_activity_ids = by_mol
        self._parent_to_activity_ids = by_parent

    # --- provenance --------------------------------------------------------

    def provenance(self) -> dict[str, Any]:
        return {
            "layer_a_adapter_version": LAYER_A_ADAPTER_VERSION,
            "snapshot_id": self.snapshot_id,
            "cache": {
                "files": self.cache_files,
                "activities": self.cache_activities,
                "activity_ids_sha256": self.cache_activity_ids_sha256,
                "content_sha256": self.cache_content_sha256,
                "manifest_sha256": self.cache_manifest_sha256,
                "manifest_path": str(self.cache_manifest_path),
            },
            "candidate": {
                "rows": self.candidate_rows,
                "sha256": self.candidate_sha256,
                "manifest_sha256": self.candidate_manifest_sha256,
                "manifest_path": str(self.candidate_manifest_path),
            },
            "join_key": "activity_id",
            "raw_fields_from": "frozen_cache_payload (preserved verbatim)",
            "derived_fields_from": "candidate_artifact (separate candidate_metadata)",
            "population_statement": (
                "Scope: the frozen extraction population is 548,827 activity records drawn from the "
                "records declared by the ChEMBL API at the frozen extraction time for the 139 registry "
                "targets with resolvable ChEMBL target IDs and standard_type in {Ki, Kd, IC50, EC50}. "
                "Observed activity records cover 137 distinct target_chembl_id values; two resolved "
                "targets have zero activity rows in this extraction. This is not the complete ChEMBL "
                "database and not a known ChEMBL provider release."
            ),
        }

    # --- retrieval ---------------------------------------------------------

    def _require(self) -> tuple[dict[str, dict[str, Any]], CandidateIndex]:
        return self._cache_records, self._candidate_index

    def activity_ids_for_molecule_ids(self, molecule_ids: Iterable[str]) -> list[str]:
        """Return deterministic activity_id list for explicitly supplied molecule IDs.

        Only records whose ``molecule_chembl_id`` is one of the supplied IDs are returned.
        """
        ids: set[str] = set()
        for mid in molecule_ids:
            ids.update(self._molecule_to_activity_ids.get(str(mid), ()))
        return sorted(ids)

    def retrieve_raw_records(self, activity_ids: Iterable[str]) -> list[dict[str, Any]]:
        """Build Layer A records for explicit activity IDs.

        Each returned dict contains:

        * ``activity_id`` — join key;
        * ``raw_source_payload`` — complete original cache activity dict, preserved verbatim;
        * ``source_file`` — cache filename containing the record (traceability);
        * ``candidate_metadata`` — candidate-derived row values (or None if not present);
        * ``field_origin`` — declaration of which layer produced which part.
        """
        records, cidx = self._require()
        id_set = sorted({str(a) for a in activity_ids})
        missing = [a for a in id_set if a not in records]
        if missing:
            raise FrozenEvidenceError(f"activity_id(s) not present in frozen cache: {missing[:10]}")
        out: list[dict[str, Any]] = []
        for aid in id_set:
            out.append(
                {
                    "activity_id": aid,
                    "raw_source_payload": records[aid],
                    "source_file": self._file_map.get(aid),
                    "candidate_metadata": cidx.metadata_for(aid),
                    "field_origin": {
                        "raw_source_payload": "frozen_cache_json (verbatim)",
                        "candidate_metadata": "candidate_artifact (derived; separate)",
                        "activity_id": "join key; same value in both sources",
                    },
                }
            )
        return out

    def retrieve_for_molecule_ids(self, molecule_ids: Iterable[str]) -> dict[str, Any]:
        aids = self.activity_ids_for_molecule_ids(molecule_ids)
        records = self.retrieve_raw_records(aids)
        return {
            "requested_molecule_ids": sorted({str(m) for m in molecule_ids}),
            "activity_ids": aids,
            "activity_ids_sha256": hashlib.sha256("\n".join(aids).encode()).hexdigest(),
            "record_count": len(records),
            "records": records,
            "provenance": self.provenance(),
        }

    def record_count_for_molecule(self, molecule_id: str) -> int:
        return len(self.activity_ids_for_molecule_ids([molecule_id]))

    def known_molecule_ids(self) -> list[str]:
        return sorted(self._molecule_to_activity_ids)

    def molecule_source_variants(self, molecule_id: str) -> dict[str, Any]:
        """Return all observed raw structure/parent variants for one molecule ID (no selection).

        Used to cross-check that an ID exists in the raw evidence store independently of the
        derived identity index.
        """
        mid = str(molecule_id)
        smiles: set[Any] = set()
        parents: set[Any] = set()
        files: set[str] = set()
        aids = self._molecule_to_activity_ids.get(mid, [])
        for aid in aids:
            payload = self._cache_records[aid]
            smiles.add(payload.get("canonical_smiles"))
            parents.add(payload.get("parent_molecule_chembl_id"))
            if aid in self._file_map:
                files.add(self._file_map[aid])
        return {
            "molecule_id": mid,
            "activity_count": len(aids),
            "structure_variants": sorted(smiles, key=lambda v: "<null>" if v is None else str(v)),
            "parent_variants": sorted(parents, key=lambda v: "<null>" if v is None else str(v)),
            "source_files": sorted(files),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance(),
            "cache_records": len(self._cache_records),
            "candidate_rows": self._candidate_index.rows,
            "molecules_with_records": len(self._molecule_to_activity_ids),
            "activity_id_set_equal": set(self._cache_records) == set(self._candidate_index.activity_ids),
        }

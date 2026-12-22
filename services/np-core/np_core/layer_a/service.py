"""Isolated Layer A service/API boundary.

A separate FastAPI app is created so that the legacy SQLite/model-backed routes, schemas,
prediction policy and runtime are never imported here. This module has no dependency on
``np_core.api``, ``np_core.models``, ``np_core.evidence``, ``np_core.store``, ``np_core.db``,
``psycopg``, ``sqlite3``, ``requests`` or ``urllib``. A test asserts that.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from . import FROZEN_SOURCE_VERSION, IDENTITY_POLICY_VERSION
from .evidence import FrozenEvidenceError, RawEvidenceStore
from .frozen_source import verify_cache, verify_candidate
from .index import IdentityIndex, IndexValidationError
from .report import (
    REPORT_VERSION,
    build_evidence_report,
    build_id_evidence_report,
    build_mixed_evidence_report,
    report_markdown,
)
from .resolver import resolve_source_molecule_id, resolve_structure
from .source_audit import molecule_records_from_cache

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache" / "chembl_activities"
DEFAULT_CACHE_MANIFEST = REPO_ROOT / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
DEFAULT_CANDIDATE_DIR = REPO_ROOT / "data" / "candidates" / "cns_chembl_candidate_20261215"
DEFAULT_CANDIDATE = DEFAULT_CANDIDATE_DIR / "cns_chembl_candidate_20261215.activities.parquet"
DEFAULT_CANDIDATE_MANIFEST = DEFAULT_CANDIDATE_DIR / "cns_chembl_candidate_20261215.manifest.json"
DEFAULT_SNAPSHOT_ID = "chembl-snapshot-20261201T075425Z"

EXPECTED_CACHE_SHA256 = "2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762"
EXPECTED_CANDIDATE_SHA256 = "ec990d62415955b2a6a87de0ff220a4d71eefd03ddd72987d144c2ba359ef9b1"


@dataclass
class ServiceState:
    store: RawEvidenceStore
    index: IdentityIndex
    snapshot_id: str
    integrity: dict[str, Any] = field(default_factory=dict)


class LayerAService:
    """Holds an initialized offline store and identity index. No global mutable state."""

    def __init__(self, state: ServiceState) -> None:
        self.state = state

    @classmethod
    def open(
        cls,
        *,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        cache_manifest: Path = DEFAULT_CACHE_MANIFEST,
        candidate: Path = DEFAULT_CANDIDATE,
        candidate_manifest: Path = DEFAULT_CANDIDATE_MANIFEST,
        snapshot_id: str = DEFAULT_SNAPSHOT_ID,
        built_index_path: Path | None = None,
        built_index_manifest: Path | None = None,
        verify_artifacts: bool = True,
    ) -> "LayerAService":
        """Open the offline Layer A service from frozen files only.

        If ``built_index_path`` is supplied, the identity index is loaded from that parquet
        (plus its manifest) and its SHA256 is recorded in the integrity block. Otherwise the
        index is rebuilt deterministically from the frozen cache molecule records.
        """
        integrity: dict[str, Any] = {}
        cache_ver = verify_cache(cache_dir, cache_manifest, expected_snapshot_id=snapshot_id)
        cand_ver = verify_candidate(candidate, candidate_manifest)
        integrity["cache"] = cache_ver.to_dict()
        integrity["candidate"] = cand_ver.to_dict()
        if verify_artifacts and not cache_ver.ok:
            raise FrozenEvidenceError(f"frozen cache verification failed: {cache_ver.problems}")
        if verify_artifacts and not cand_ver.ok:
            raise FrozenEvidenceError("candidate artifact verification failed")
        if verify_artifacts and cache_ver.aggregate_sha256 != EXPECTED_CACHE_SHA256:
            raise FrozenEvidenceError("cache aggregate SHA256 differs from the expected frozen value")
        if verify_artifacts and not cache_ver.manifest_sha256:
            raise FrozenEvidenceError("cache manifest SHA256 could not be established")
        if not cand_ver.sha256:
            raise FrozenEvidenceError("candidate SHA256 could not be established")
        if verify_artifacts and cand_ver.sha256 != EXPECTED_CANDIDATE_SHA256:
            raise FrozenEvidenceError("candidate SHA256 differs from the expected frozen value")

        store = RawEvidenceStore.build(
            cache_dir=cache_dir,
            candidate_path=candidate,
            snapshot_id=snapshot_id,
            cache_manifest_path=cache_manifest,
            candidate_manifest_path=candidate_manifest,
            cache_content_sha256=cache_ver.aggregate_sha256,
            cache_manifest_sha256=cache_ver.manifest_sha256 or "UNKNOWN",
            candidate_sha256=cand_ver.sha256 or "UNKNOWN",
            candidate_manifest_sha256=__import__("hashlib").sha256(candidate_manifest.read_bytes()).hexdigest(),
        )

        candidate_manifest_sha = hashlib.sha256(Path(candidate_manifest).read_bytes()).hexdigest()
        expected_source = {
            "snapshot_id": snapshot_id,
            "cache_content_sha256": cache_ver.aggregate_sha256,
            "cache_manifest_sha256": cache_ver.manifest_sha256,
            "candidate_sha256": cand_ver.sha256,
            "candidate_manifest_sha256": candidate_manifest_sha,
        }
        if built_index_path is not None:
            # Fail closed: a supplied persisted index is validated before it is loaded. There is
            # no silent fallback to rebuilding when validation fails.
            if built_index_manifest is None:
                raise IndexValidationError(
                    "built_index_manifest is required when built_index_path is supplied"
                )
            index, validation = IdentityIndex.load_validated(
                built_index_path,
                built_index_manifest,
                expected_source=expected_source,
                expected_snapshot_id=snapshot_id,
            )
            integrity["identity_index"] = {
                "source": "validated_built_parquet",
                "path": str(built_index_path),
                "manifest_path": str(built_index_manifest),
                "validation": validation,
                "index_version": index.manifest.get("index_version"),
            }
        else:
            index = IdentityIndex.build_from_molecule_records(
                molecule_records_from_cache(cache_dir),
                source_provenance={
                    **expected_source,
                    "cache_files": cache_ver.files,
                    "cache_activities": cache_ver.activities,
                    "candidate_rows": cand_ver.rows,
                },
            )
            integrity["identity_index"] = {
                "source": "rebuilt_from_frozen_cache",
                "index_version": index.manifest.get("index_version"),
                "built_at_utc": index.manifest.get("built_at_utc"),
            }
        return cls(ServiceState(store=store, index=index, snapshot_id=snapshot_id, integrity=integrity))


# ---------------------------------------------------------------------------
# HTTP app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="np-core Layer A offline evidence API",
    version="0.1.0",
    description=(
        "Offline Layer A only: auditable structure standardization, conservative molecular identity "
        "resolution, and frozen raw experimental evidence retrieval. No model predictions, scores, "
        "mechanism inference, or database access."
    ),
)

_SERVICE: LayerAService | None = None


def init_app(service: LayerAService) -> None:
    """Attach a pre-built service (used by tests and offline runs)."""
    global _SERVICE
    _SERVICE = service


def get_service() -> LayerAService:
    if _SERVICE is None:
        raise HTTPException(status_code=503, detail="Layer A service is not initialized offline")
    return _SERVICE


class StandardizeRequest(BaseModel):
    structure: str = Field(min_length=1, max_length=20000)
    format: Literal["auto", "smiles", "inchi", "inchikey", "mol", "sdf", "mol2"] = "auto"


class ResolveRequest(BaseModel):
    structure: str = Field(min_length=1, max_length=20000)
    format: Literal["auto", "smiles", "inchi", "inchikey", "mol", "sdf", "mol2"] = "auto"
    include_related: bool = True


class MoleculeIdsRequest(BaseModel):
    molecule_ids: list[str] = Field(min_length=1, max_length=500)


class ReportRequest(BaseModel):
    structure: str | None = Field(default=None, max_length=20000)
    format: Literal["auto", "smiles", "inchi", "inchikey", "mol", "sdf", "mol2"] = "auto"
    molecule_ids: list[str] | None = Field(default=None, max_length=500)
    include_related: bool = True

    @field_validator("structure")
    @classmethod
    def _structure_not_blank(cls, value: str | None) -> str | None:
        # Empty/whitespace-only structure is a request-validation error, consistent with
        # StandardizeRequest/ResolveRequest. Validation uses a stripped copy only for the
        # emptiness check; the original user-provided value is preserved verbatim for provenance.
        if value is not None and value.strip() == "":
            raise ValueError("structure must be a non-empty, non-whitespace value when supplied")
        return value


@app.get("/layer-a/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "mode": "offline_layer_a",
        "snapshot_id": svc.state.snapshot_id,
        "layer_a_adapter_version": FROZEN_SOURCE_VERSION,
        "identity_policy_version": IDENTITY_POLICY_VERSION,
        "report_version": REPORT_VERSION,
    }


@app.get("/layer-a/provenance")
def provenance() -> dict[str, Any]:
    svc = get_service()
    return {"provenance": svc.state.store.provenance(), "integrity": svc.state.integrity}


@app.post("/layer-a/standardize")
def standardize_route(payload: StandardizeRequest) -> dict[str, Any]:
    """Structure standardization only (chem layer). No identity lookup, no evidence."""
    from ..chem.errors import ChemError
    from ..chem.standardize import standardize as chem_standardize

    try:
        full = chem_standardize(payload.structure, payload.format, keep_all_fragments=True, compute_tautomer=True)
    except ChemError as exc:
        return {"ok": False, "error": exc.to_dict()}
    parent = (
        chem_standardize(payload.structure, payload.format, keep_all_fragments=False, compute_tautomer=True)
        if len(full.fragments) > 1
        else None
    )
    from .identity import stereo_signature

    return {
        "ok": True,
        "input": {"raw": payload.structure, "declared_format": payload.format},
        "input_format": full.input_format,
        "full": {**full.to_dict()},
        "parent": parent.to_dict() if parent is not None else None,
        "full_stereo": stereo_signature(full.canonical_smiles),
        "parent_stereo": stereo_signature(parent.canonical_smiles) if parent else None,
        "derived_note": (
            "full structure retains all fragments; parent is a derived fragment-selected view. "
            "identity_key is an InChIKey when available, an index — not a complete identity oracle."
        ),
    }


@app.post("/layer-a/identity/resolve")
def resolve_route(payload: ResolveRequest) -> dict[str, Any]:
    svc = get_service()
    result = resolve_structure(
        payload.structure,
        svc.state.index,
        fmt=payload.format,
        include_related=payload.include_related,
    )
    return result.to_dict()


@app.post("/layer-a/evidence/raw")
def evidence_raw_route(payload: MoleculeIdsRequest) -> dict[str, Any]:
    svc = get_service()
    blocks = []
    for mid in sorted(set(payload.molecule_ids)):
        resolution = resolve_source_molecule_id(mid, svc.state.index)
        if resolution.get("state") == "NOT_FOUND":
            blocks.append(
                {
                    "molecule_id": mid,
                    "state": "NOT_FOUND",
                    "retrieval_blocked": True,
                    "reason": resolution.get("abstention_reason"),
                    "record_count": 0,
                    "records": [],
                }
            )
            continue
        result = svc.state.store.retrieve_for_molecule_ids([mid])
        blocks.append(
            {
                "molecule_id": mid,
                "retrieval_blocked": False,
                "state": resolution.get("state"),
                "activity_ids": result["activity_ids"],
                "activity_ids_sha256": result["activity_ids_sha256"],
                "record_count": result["record_count"],
                "records": result["records"],
            }
        )
    return {
        "requested_molecule_ids": sorted(set(payload.molecule_ids)),
        "blocks": blocks,
        "provenance": svc.state.store.provenance(),
    }


@app.post("/layer-a/report/json")
def report_json_route(payload: ReportRequest) -> dict[str, Any]:
    svc = get_service()
    if payload.molecule_ids and payload.structure is None:
        return build_id_evidence_report(
            store=svc.state.store,
            index=svc.state.index,
            molecule_ids=payload.molecule_ids,
        )
    if payload.structure is not None and payload.molecule_ids:
        return build_mixed_evidence_report(
            payload.structure,
            store=svc.state.store,
            index=svc.state.index,
            fmt=payload.format,
            include_related=payload.include_related,
            molecule_ids=payload.molecule_ids,
        )
    if payload.structure is None:
        raise HTTPException(status_code=422, detail="either structure or molecule_ids is required")
    return build_evidence_report(
        payload.structure,
        store=svc.state.store,
        index=svc.state.index,
        fmt=payload.format,
        include_related=payload.include_related,
    )


@app.post("/layer-a/report/markdown", response_class=PlainTextResponse)
def report_markdown_route(payload: ReportRequest) -> str:
    data = report_json_route(payload)
    return PlainTextResponse(report_markdown(data), media_type="text/markdown")

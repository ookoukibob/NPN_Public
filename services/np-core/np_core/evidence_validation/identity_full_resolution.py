"""Full-population identity resolution over the frozen Layer A index/resolver (read-only).

Runs the existing ``np_core.layer_a.resolver`` for every indexed molecule: ``resolve_structure``
using the molecule's own raw canonical SMILES for rows with status ``OK``, and
``resolve_source_molecule_id`` for unavailable/parse-failed rows. It does not change identity
policy, index, or resolver.

Every result preserves: molecule ID, raw structure and SHA256, resolver state, abstention,
exact candidate IDs, related candidates (state/reason), source status, resolver policy/index
versions and chemistry edge-case flags. Exact identity is only reported as
``EXACT_IDENTITY_ESTABLISHED`` when the resolver returned ``EXACT_IDENTITY``; a self-match is
recorded separately. Related/ambiguous outcomes are never promoted to exact.

The run is resumable: chunks are written to separate JSON files keyed by zero-padded chunk
index; an existing chunk file is skipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

from .models import (
    IDENTITY_RESOLUTION_V1_VERSION,
    IdentityFullResolutionManifest,
    IdentityResolutionRecord,
    ResolverOutcome,
)

#: Resolver state -> audit outcome. Exact/related/ambiguous/unavailable are distinct.
STATE_OUTCOME: dict[str, str] = {
    "EXACT_IDENTITY": ResolverOutcome.EXACT_IDENTITY_ESTABLISHED.value,
    "PARENT_OR_SALT_RELATION": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "PROTONATION_DIFFERENCE": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "TAUTOMER_DIFFERENCE": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "STEREOISOMER_DIFFERENCE": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "STEREO_UNSPECIFIED_MATCH": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "CONSTITUTION_ONLY_MATCH": ResolverOutcome.RELATED_IDENTITY_ESTABLISHED.value,
    "NO_MATCH": ResolverOutcome.NO_MATCH_WITHIN_POPULATION.value,
    "AMBIGUOUS_IDENTITY": ResolverOutcome.IDENTITY_AMBIGUOUS.value,
    "SOURCE_STRUCTURE_CONFLICT": ResolverOutcome.REQUIRES_HUMAN_REVIEW.value,
    "SOURCE_PARENT_CONFLICT": ResolverOutcome.REQUIRES_HUMAN_REVIEW.value,
    "SOURCE_STRUCTURE_UNAVAILABLE": ResolverOutcome.IDENTITY_UNAVAILABLE.value,
    "NOT_FOUND": ResolverOutcome.IDENTITY_UNAVAILABLE.value,
    "PARSE_FAILED": ResolverOutcome.PARSE_FAILED.value,
}

_ISOTOPE_RE = re.compile(r"\[\d+[A-Z][a-z]?")

_REVIEW_STATES = {
    "STEREO_UNSPECIFIED_MATCH",
    "CONSTITUTION_ONLY_MATCH",
    "TAUTOMER_DIFFERENCE",
    "AMBIGUOUS_IDENTITY",
    "SOURCE_STRUCTURE_CONFLICT",
    "SOURCE_PARENT_CONFLICT",
}


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _edge_flags(row: dict[str, Any]) -> tuple[bool, bool, bool]:
    smiles = row.get("raw_canonical_smiles")
    multi = isinstance(smiles, str) and "." in smiles
    isotope = isinstance(smiles, str) and _ISOTOPE_RE.search(smiles) is not None
    parent = row.get("parent_molecule_id")
    parent_differs = isinstance(parent, str) and parent != str(row.get("molecule_id"))
    return multi, isotope, parent_differs


def result_to_record(
    row: dict[str, Any], result: dict[str, Any]
) -> IdentityResolutionRecord:
    """Map one resolver result dict to the typed audit record."""
    molecule_id = str(row.get("molecule_id"))
    state = str(result.get("state") or "")
    outcome = STATE_OUTCOME.get(state, ResolverOutcome.REQUIRES_HUMAN_REVIEW.value)
    exact = result.get("exact_matches") or []
    exact_ids = sorted({str(v.get("candidate_id")) for v in exact if isinstance(v, dict) and v.get("candidate_id")})
    related = []
    for v in result.get("related_candidates") or []:
        if isinstance(v, dict):
            related.append({
                "candidate_id": str(v.get("candidate_id")),
                "state": str(v.get("resolution_state") or v.get("state") or ""),
                "reason": str(v.get("reason") or ""),
                "observations": [str(o) for o in (v.get("observations") or [])],
            })
    raw_smiles = row.get("raw_canonical_smiles") if isinstance(row.get("raw_canonical_smiles"), str) else None
    multi, isotope, parent_differs = _edge_flags(row)
    notes: list[str] = [str(n) for n in (result.get("notes") or [])]
    if state in _REVIEW_STATES or outcome == ResolverOutcome.REQUIRES_HUMAN_REVIEW.value:
        notes.append("resolver state requires human review; not promoted to exact")
    return IdentityResolutionRecord(
        molecule_id=molecule_id,
        resolution_version=IDENTITY_RESOLUTION_V1_VERSION,
        identity_policy_version="layer-a-identity-v3",
        identity_index_version="layer-a-identity-index-v3",
        source_status=str(row.get("status") or ""),
        query_source=(
            "raw_canonical_smiles structure query" if str(row.get("status") or "") == "OK"
            else "source_molecule_id resolution (structure unavailable or parse failed)"
        ),
        raw_structure_smiles=raw_smiles,
        raw_structure_sha256=_sha256_text(raw_smiles) if raw_smiles is not None else None,
        resolver_state=state,
        outcome=ResolverOutcome(outcome),
        abstained=bool(result.get("abstained")),
        abstention_reason=result.get("abstention_reason"),
        exact_candidate_ids=exact_ids,
        related_candidates=related,
        self_is_exact_candidate=(molecule_id in exact_ids) if exact_ids else None,
        multi_fragment=multi,
        isotope_flagged=isotope,
        parent_differs=parent_differs,
        notes=notes,
    )


def _load_index(index_path: str, manifest_path: str):
    from ..layer_a.index import IdentityIndex

    return IdentityIndex.load_parquet(Path(index_path), Path(manifest_path))


def _process_chunk_batch(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker: load the index once, then resolve several chunks sequentially."""
    from ..layer_a.resolver import resolve_source_molecule_id, resolve_structure

    index = _load_index(payload["index_path"], payload["manifest_path"])
    results: list[dict[str, Any]] = []
    for item in payload["items"]:
        chunk_index = int(item["chunk_index"])
        out_path = Path(item["output_dir"]) / f"chunk_{chunk_index:05d}.json"
        if out_path.exists():
            results.append({"chunk_index": chunk_index, "count": -1, "skipped": True})
            continue
        with Path(item["rows_path"]).open(encoding="utf-8") as fh:
            rows = json.load(fh)
        records: list[dict[str, Any]] = []
        t0 = time.time()
        for row in rows:
            mid = str(row.get("molecule_id"))
            status = str(row.get("status") or "")
            try:
                if status == "OK" and row.get("raw_canonical_smiles"):
                    res = resolve_structure(str(row["raw_canonical_smiles"]), index)
                    result = {
                        "state": res.state,
                        "abstained": res.abstained,
                        "abstention_reason": res.abstention_reason,
                        "exact_matches": [
                            {"candidate_id": v.candidate_id, "resolution_state": v.resolution_state.value,
                             "reason": v.reason}
                            for v in res.exact_matches
                        ],
                        "related_candidates": [
                            {"candidate_id": v.candidate_id, "resolution_state": v.resolution_state.value,
                             "reason": v.reason, "observations": [o.value for o in v.observations]}
                            for v in res.related_candidates
                        ],
                        "notes": list(res.notes),
                    }
                else:
                    result = resolve_source_molecule_id(mid, index)
                rec = result_to_record(row, result)
                records.append(rec.model_dump(mode="json"))
            except Exception as exc:  # noqa: BLE001 - record as explicit failure, never drop silently
                records.append({
                    "molecule_id": mid,
                    "resolution_version": IDENTITY_RESOLUTION_V1_VERSION,
                    "identity_policy_version": "layer-a-identity-v3",
                    "identity_index_version": "layer-a-identity-index-v3",
                    "source_status": status,
                    "query_source": "structure query" if status == "OK" else "source_molecule_id resolution",
                    "raw_structure_smiles": row.get("raw_canonical_smiles"),
                    "raw_structure_sha256": None,
                    "resolver_state": "EXECUTION_ERROR",
                    "outcome": ResolverOutcome.REQUIRES_HUMAN_REVIEW.value,
                    "abstained": True,
                    "abstention_reason": f"resolver execution error: {type(exc).__name__}: {exc}",
                    "exact_candidate_ids": [],
                    "related_candidates": [],
                    "self_is_exact_candidate": None,
                    "multi_fragment": False,
                    "isotope_flagged": False,
                    "parent_differs": False,
                    "notes": ["execution error recorded explicitly; molecule not dropped"],
                })
        text = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        out_path.write_text(text, encoding="utf-8")
        results.append({
            "chunk_index": chunk_index,
            "count": len(records),
            "skipped": False,
            "seconds": round(time.time() - t0, 2),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    return results


def _process_chunk(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: resolve all rows in one chunk and write a JSON chunk file."""
    from ..layer_a.resolver import resolve_source_molecule_id, resolve_structure

    index_path = payload["index_path"]
    manifest_path = payload["manifest_path"]
    rows_path = payload["rows_path"]
    chunk_index = int(payload["chunk_index"])
    output_dir = Path(payload["output_dir"])
    out_path = output_dir / f"chunk_{chunk_index:05d}.json"
    if out_path.exists():
        return {"chunk_index": chunk_index, "count": -1, "skipped": True}
    index = _load_index(index_path, manifest_path)
    with Path(rows_path).open(encoding="utf-8") as fh:
        rows = json.load(fh)
    records: list[dict[str, Any]] = []
    t0 = time.time()
    for row in rows:
        mid = str(row.get("molecule_id"))
        status = str(row.get("status") or "")
        try:
            if status == "OK" and row.get("raw_canonical_smiles"):
                res = resolve_structure(str(row["raw_canonical_smiles"]), index)
                result = {
                    "state": res.state,
                    "abstained": res.abstained,
                    "abstention_reason": res.abstention_reason,
                    "exact_matches": [
                        {"candidate_id": v.candidate_id, "resolution_state": v.resolution_state.value,
                         "reason": v.reason}
                        for v in res.exact_matches
                    ],
                    "related_candidates": [
                        {"candidate_id": v.candidate_id, "resolution_state": v.resolution_state.value,
                         "reason": v.reason, "observations": [o.value for o in v.observations]}
                        for v in res.related_candidates
                    ],
                    "notes": list(res.notes),
                }
            else:
                result = resolve_source_molecule_id(mid, index)
            rec = result_to_record(row, result)
            records.append(rec.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001 - record as explicit failure, never drop silently
            records.append({
                "molecule_id": mid,
                "resolution_version": IDENTITY_RESOLUTION_V1_VERSION,
                "identity_policy_version": "layer-a-identity-v3",
                "identity_index_version": "layer-a-identity-index-v3",
                "source_status": status,
                "query_source": "structure query" if status == "OK" else "source_molecule_id resolution",
                "raw_structure_smiles": row.get("raw_canonical_smiles"),
                "raw_structure_sha256": None,
                "resolver_state": "EXECUTION_ERROR",
                "outcome": ResolverOutcome.REQUIRES_HUMAN_REVIEW.value,
                "abstained": True,
                "abstention_reason": f"resolver execution error: {type(exc).__name__}: {exc}",
                "exact_candidate_ids": [],
                "related_candidates": [],
                "self_is_exact_candidate": None,
                "multi_fragment": False,
                "isotope_flagged": False,
                "parent_differs": False,
                "notes": ["execution error recorded explicitly; molecule not dropped"],
            })
    text = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    out_path.write_text(text, encoding="utf-8")
    return {
        "chunk_index": chunk_index,
        "count": len(records),
        "skipped": False,
        "seconds": round(time.time() - t0, 2),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def split_rows(rows: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    return [rows[i:i + chunk_size] for i in range(0, len(rows), chunk_size)]


def run_full_resolution(
    *,
    rows_path: str,
    index_path: str,
    manifest_path: str,
    output_dir: str,
    chunk_size: int = 500,
    workers: int = 1,
) -> dict[str, Any]:
    """Run/resume full-population resolution, returning aggregate chunk status."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunk_dir = out / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    with Path(rows_path).open(encoding="utf-8") as fh:
        rows = json.load(fh)
    chunks = split_rows(rows, chunk_size)
    tasks = []
    for idx, chunk in enumerate(chunks):
        chunk_rows_path = chunk_dir / f"rows_{idx:05d}.json"
        if not chunk_rows_path.exists():
            chunk_rows_path.write_text(
                json.dumps(chunk, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
        tasks.append({
            "index_path": index_path,
            "manifest_path": manifest_path,
            "rows_path": str(chunk_rows_path),
            "chunk_index": idx,
            "output_dir": str(chunk_dir),
        })
    started = time.time()
    results = []
    if workers <= 1:
        for task in tasks:
            results.extend(_process_chunk_batch({"index_path": index_path, "manifest_path": manifest_path, "items": [task]}))
    else:
        # Distribute whole chunks round-robin across a small number of worker processes so each
        # worker loads the index once; more workers would exceed the memory budget.
        worker_batches: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
        for i, task in enumerate(tasks):
            worker_batches[i % workers].append(task)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_process_chunk_batch, {
                    "index_path": index_path, "manifest_path": manifest_path, "items": batch,
                })
                for batch in worker_batches if batch
            ]
            for fut in as_completed(futures):
                results.extend(fut.result())
    results.sort(key=lambda r: r["chunk_index"])
    return {
        "chunks": len(tasks),
        "workers": workers,
        "seconds": round(time.time() - started, 2),
        "done": sum(1 for r in results if r.get("count", -1) >= 0),
        "skipped": sum(1 for r in results if r.get("skipped")),
        "counts": sum(max(r.get("count", 0), 0) for r in results),
    }


def aggregate_chunks(
    *,
    chunk_dir: str,
    total_molecules: int,
    input_index_sha256: str,
    out_records_path: str,
    out_manifest_path: str,
) -> dict[str, Any]:
    """Aggregate chunk files into a deterministic JSONL + manifest."""
    cd = Path(chunk_dir)
    from collections import Counter

    outcome_counts: Counter[str] = Counter()
    state_counts: Counter[str] = Counter()
    edge = Counter()
    exact_self = 0
    exact_multi = 0
    count = 0
    sha = hashlib.sha256()
    with Path(out_records_path).open("wb") as out_fh:
        for path in sorted(cd.glob("chunk_*.json")):
            records = json.loads(path.read_text(encoding="utf-8"))
            for rec in records:
                line = json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
                out_fh.write(line)
                sha.update(line)
                count += 1
                outcome_counts[str(rec.get("outcome"))] += 1
                state_counts[str(rec.get("resolver_state"))] += 1
                if rec.get("multi_fragment"):
                    edge["multi_fragment"] += 1
                if rec.get("isotope_flagged"):
                    edge["isotope_flagged"] += 1
                if rec.get("parent_differs"):
                    edge["parent_differs"] += 1
                if rec.get("resolver_state") == "EXACT_IDENTITY":
                    if rec.get("self_is_exact_candidate") is True:
                        exact_self += 1
                    if len(rec.get("exact_candidate_ids") or []) > 1:
                        exact_multi += 1
    manifest = IdentityFullResolutionManifest(
        identity_policy_version="layer-a-identity-v3",
        identity_index_version="layer-a-identity-index-v3",
        input_index_sha256=input_index_sha256,
        total_molecules=total_molecules,
        processed_molecules=count,
        outcome_counts=dict(sorted(outcome_counts.items())),
        resolver_state_counts=dict(sorted(state_counts.items())),
        edge_case_counts=dict(sorted(edge.items())),
        exact_self_matched_count=exact_self,
        exact_multi_candidate_count=exact_multi,
        notes=[
            "Every processed molecule is answered by the existing resolver; no policy change.",
            "Exact identity is reported only when the resolver returned EXACT_IDENTITY.",
            "Related/ambiguous/unavailable outcomes are never promoted to exact.",
            "A self-match confirms the molecule's own exact structure; when several exact "
            "candidates exist all IDs are preserved (multi-candidate exact).",
        ],
    )
    Path(out_records_path).with_suffix(".jsonl.sha256").write_text(
        sha.hexdigest() + "\n", encoding="utf-8"
    )
    text = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    Path(out_manifest_path).write_text(text, encoding="utf-8")
    return {
        "processed_molecules": count,
        "records_sha256": sha.hexdigest(),
        "manifest": manifest.model_dump(mode="json"),
    }


__all__ = [
    "STATE_OUTCOME",
    "result_to_record",
    "split_rows",
    "run_full_resolution",
    "aggregate_chunks",
]

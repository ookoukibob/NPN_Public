"""Deterministic Layer A evidence report.

The report contains source facts and explicitly separated derived fields. It deliberately has
no compound score, no prediction, no confidence rating and no biological interpretation.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from . import IDENTITY_POLICY_VERSION
from .evidence import RawEvidenceStore, FrozenEvidenceError
from .index import IdentityIndex
from .resolver import ResolutionResult, resolve_structure

REPORT_VERSION = "layer-a-report-v1"

#: A fixed list so the report text cannot drift with code changes unnoticed.
LIMITATIONS: tuple[str, ...] = (
    "This report covers only the frozen extraction population: 548,827 activity records drawn from "
    "the records declared by the ChEMBL API at the frozen extraction time for the 139 registry "
    "targets with resolvable ChEMBL target IDs and standard_type in {Ki, Kd, IC50, EC50}. Observed "
    "activity records cover 137 distinct target_chembl_id values; two resolved target IDs have "
    "zero activity rows in this extraction (CHEMBL2614, CHEMBL5034). It is not the complete ChEMBL "
    "database and not a known ChEMBL provider release.",
    "The 147-target CNS registry includes 8 targets with no resolvable ChEMBL target ID; those 8 "
    "registry entries are outside the 139-target extraction set, not activity-population members.",
    "The upstream ChEMBL release identifier is unknown (the fetch did not pin or record a release).",
    "243 source molecule IDs have no canonical SMILES in the frozen cache (3,220 activity records); "
    "they can be listed by source molecule ID but cannot participate in structure-based identity "
    "resolution.",
    "The identity index audits all 548,827 activity payloads per molecule_chembl_id: 208,112 "
    "molecule IDs, with zero canonical_smiles conflicts, zero parent_molecule_chembl_id conflicts, "
    "and zero structure-availability conflicts in the frozen cache. Each molecule ID has one "
    "consistent structure and parent value across its activity records. Conflict handling remains "
    "implemented and tested for future source variations.",
    "1,066 parent IDs are associated with multiple molecule IDs; parent-child relations are not "
    "exact molecular identity.",
    "The candidate artifact is a population/disposition index only. It does not contain canonical "
    "SMILES, InChIKey or an independent molecule/parent ID column; its compound_key is a ChEMBL "
    "molecule ID, not a standardized chemical identity key.",
    "Raw experimental fields are taken verbatim from the frozen cache payload. Candidate-derived "
    "fields (disposition, endpoint, qualifier, value, unit, mechanism, technique, transform_chain) "
    "are separate analytical metadata and are not source facts.",
    "Records marked inactive, quarantined, or otherwise excluded by a candidate disposition policy "
    "are preserved and returned; no record is dropped on the basis of an activity label.",
    "Layer A reports source-declared content only. It does not establish that a record has a "
    "particular biological meaning, that a compound is active or inactive, that an assay is "
    "comparable to another, or that a binding measurement implies CNS activity, therapeutic "
    "efficacy, or in-vivo pharmacology.",
    "Identity resolution is conservative and may abstain. Tautomer equivalence, unspecified "
    "stereochemistry promotion, and formal-charge neutralisation are not enabled as identity "
    "evidence.",
)


def _group_key_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Group records by RAW source fields only, preserving exact source casing/values."""
    return {
        "target_chembl_id": raw.get("target_chembl_id"),
        "standard_type": raw.get("standard_type"),
        "standard_relation": raw.get("standard_relation"),
        "assay_chembl_id": raw.get("assay_chembl_id"),
        "assay_type": raw.get("assay_type"),
    }


def group_records_by_raw_fields(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic grouping by raw source fields; counts records, aggregating no values."""
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rec in records:
        raw = rec["raw_source_payload"]
        key = _group_key_from_raw(raw)
        gk = (
            str(key["target_chembl_id"]),
            str(key["standard_type"]),
            str(key["standard_relation"]),
            str(key["assay_chembl_id"]),
            str(key["assay_type"]),
        )
        if gk not in groups:
            groups[gk] = {"group": key, "record_count": 0, "activity_ids": []}
        groups[gk]["record_count"] += 1
        groups[gk]["activity_ids"].append(rec["activity_id"])
    out = []
    for gk in sorted(groups):
        g = groups[gk]
        g["activity_ids"] = sorted(g["activity_ids"])
        out.append(g)
    return out


def _id_resolution_entry(mid: str, index: IdentityIndex) -> dict[str, Any]:
    """Explicit ID-mode resolution via the shared resolver; no exception swallowing.

    Any unexpected exception propagates to the caller (fail closed, no retrieval).
    """
    from .resolver import resolve_source_molecule_id

    res = resolve_source_molecule_id(mid, index)
    state = res.get("state")
    entry: dict[str, Any] = {
        "molecule_id": mid,
        "state": state,
        "abstained": bool(res.get("abstained")),
        "abstention_reason": res.get("abstention_reason"),
        "retrieval_blocked": state == "NOT_FOUND",
    }
    if state == "SOURCE_STRUCTURE_CONFLICT":
        entry["structure_variants"] = res.get("molecule", {}).get("structure_variants")
    if state == "SOURCE_PARENT_CONFLICT":
        entry["parent_variants"] = res.get("molecule", {}).get("parent_variants")
    if state == "SOURCE_STRUCTURE_UNAVAILABLE":
        entry["note"] = "explicit source-ID retrieval is allowed; structure-based identity matching is not available"
    if state == "PARSE_FAILED":
        entry["note"] = "explicit source-ID retrieval is allowed; structure-based identity matching is not available"
    if state == "NOT_FOUND":
        entry["retrieval_blocked"] = True
    return entry


def build_id_evidence_report(
    *,
    store: RawEvidenceStore,
    index: IdentityIndex,
    molecule_ids: Iterable[str],
    provenance_note: str | None = None,
) -> dict[str, Any]:
    """Explicit ChEMBL molecule-ID query mode.

    Structural resolution is NOT requested here; ``identity_resolution`` is the ID-based view.
    Unexpected identity-check failures propagate (fail closed) and never enable retrieval.
    """
    requested = sorted({str(m) for m in molecule_ids})
    evidence_blocks: list[dict[str, Any]] = []
    id_results: list[dict[str, Any]] = []
    for mid in requested:
        res = _id_resolution_entry(mid, index)  # may raise; caller must fail closed
        id_results.append(res)
        if res.get("retrieval_blocked"):
            evidence_blocks.append(
                {
                    "molecule_id": mid,
                    "state": res["state"],
                    "retrieval_blocked": True,
                    "reason": res["abstention_reason"],
                    "record_count": 0,
                    "raw_records": [],
                }
            )
            continue
        result = store.retrieve_for_molecule_ids([mid])
        evidence_blocks.append(
            {
                "molecule_id": mid,
                "state": res["state"],
                "retrieval_blocked": False,
                "activity_ids": result["activity_ids"],
                "activity_ids_sha256": result["activity_ids_sha256"],
                "record_count": result["record_count"],
                "raw_records": result["records"],
                "grouped_by_raw_fields": group_records_by_raw_fields(result["records"]),
            }
        )
    return {
        "report_version": REPORT_VERSION,
        "identity_policy_version": IDENTITY_POLICY_VERSION,
        "query_mode": "explicit_molecule_ids",
        "input": {
            "molecule_ids": requested,
            "structure_supplied": False,
            "note": "structure-based identity resolution was not requested in this query mode",
        },
        "structure_resolution_requested": False,
        "identity_resolution": {
            "mode": "explicit_molecule_ids",
            "structure_resolution_requested": False,
            "results": id_results,
        },
        "evidence_by_candidate": evidence_blocks,
        "evidence_retrieval_note": "Explicit source-ID retrieval; records are returned verbatim from the frozen cache.",
        "provenance": store.provenance(),
        "field_origin": {
            "input_and_standardization": "not applicable: no structure was supplied or standardized",
            "raw_source_payload": "frozen cache activity payload, preserved verbatim",
            "candidate_metadata": "candidate artifact derived row, separate from raw fields",
        },
        "limitations": list(LIMITATIONS),
    }


def build_mixed_evidence_report(
    structure: str,
    *,
    store: RawEvidenceStore,
    index: IdentityIndex,
    fmt: str = "auto",
    include_related: bool = True,
    molecule_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Mixed query: explicit IDs are reported separately from the structure query (no merge)."""
    structure_report = build_evidence_report(
        structure, store=store, index=index, fmt=fmt, include_related=include_related
    )
    structure_report["query_mode"] = "structure_and_explicit_molecule_ids"
    structure_report["input"]["molecule_ids"] = sorted({str(m) for m in (molecule_ids or [])})
    structure_report["structure_resolution_requested"] = True
    id_report = build_id_evidence_report(store=store, index=index, molecule_ids=molecule_ids or [])
    structure_report["explicit_id_resolution"] = id_report["identity_resolution"]
    structure_report["explicit_id_evidence"] = id_report["evidence_by_candidate"]
    return structure_report


def build_evidence_report(
    structure: str,
    *,
    store: RawEvidenceStore,
    index: IdentityIndex,
    fmt: str = "auto",
    include_related: bool = True,
    molecule_ids_override: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Structure-based report; exact-identity raw evidence only.

    If ``molecule_ids_override`` is passed this delegates to the explicit ID report; structure
    and ID modes are never mixed implicitly.
    """
    if molecule_ids_override is not None:
        return build_id_evidence_report(store=store, index=index, molecule_ids=molecule_ids_override)
    resolution = resolve_structure(structure, index, fmt=fmt, include_related=include_related)
    evidence_by_candidate: list[dict[str, Any]] = []
    exact_ids = [v.candidate_id for v in resolution.exact_matches]
    exact_ids = sorted(set(exact_ids))
    if resolution.abstained or resolution.state in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
        # Conservative: an abstained resolution does not assert raw evidence as the identity's
        # evidence set; related candidates (including any exact matches listed while a source
        # conflict is present) remain listed separately.
        exact_ids = []
    if exact_ids:
        result = store.retrieve_for_molecule_ids(exact_ids)
        by_mid: dict[str, list[dict[str, Any]]] = {mid: [] for mid in exact_ids}
        for rec in result["records"]:
            mid = str(rec["raw_source_payload"].get("molecule_chembl_id"))
            by_mid.setdefault(mid, []).append(rec)
        for mid in sorted(by_mid):
            recs = sorted(by_mid[mid], key=lambda r: r["activity_id"])
            aids = [r["activity_id"] for r in recs]
            import hashlib

            evidence_by_candidate.append(
                {
                    "molecule_id": mid,
                    "retrieval_blocked": False,
                    "activity_ids": aids,
                    "activity_ids_sha256": hashlib.sha256("\n".join(aids).encode()).hexdigest(),
                    "record_count": len(recs),
                    "raw_records": recs,
                    "grouped_by_raw_fields": group_records_by_raw_fields(recs),
                }
            )
    return {
        "report_version": REPORT_VERSION,
        "identity_policy_version": IDENTITY_POLICY_VERSION,
        "query_mode": "structure",
        "structure_resolution_requested": True,
        "input": {"raw": structure, "format": fmt},
        "standardization_history": resolution.query.get("standardization_history", []) if resolution.query else [],
        "standardization_history_parent": resolution.query.get("parent_standardization_history", []) if resolution.query else [],
        "identity_resolution": resolution.to_dict(),
        "evidence_by_candidate": evidence_by_candidate,
        "evidence_retrieval_note": (
            "Evidence is retrieved only for EXACT_IDENTITY candidates. Related or ambiguous "
            "candidates are not merged into the evidence set."
            if exact_ids
            else "No exact identity was confirmed; no raw evidence set is asserted. Related candidates are listed separately."
        ),
        "provenance": store.provenance(),
        "field_origin": {
            "input_and_standardization": "derived from the submitted structure and chem.standardize; transformations recorded",
            "raw_source_payload": "frozen cache activity payload, preserved verbatim",
            "candidate_metadata": "candidate artifact derived row, separate from raw fields",
        },
        "grouping_note": (
            "Grouping uses raw source fields (target_chembl_id, standard_type, standard_relation, "
            "assay_chembl_id, assay_type) with source casing preserved. Counts are record counts; "
            "no values are averaged, aggregated, classified or scored."
        ),
        "limitations": list(LIMITATIONS),
    }


def report_markdown(report: dict[str, Any]) -> str:
    """Render the report as deterministic Markdown. No score, prediction or interpretation."""
    lines: list[str] = []
    lines.append("# Layer A Evidence Report")
    lines.append("")
    lines.append(f"- Report version: `{report['report_version']}`")
    lines.append(f"- Identity policy version: `{report['identity_policy_version']}`")
    lines.append(f"- Query mode: `{report['query_mode']}`")
    lines.append("")
    lines.append("## Input")
    lines.append("")
    if report["query_mode"] == "explicit_molecule_ids":
        lines.append("Explicit ChEMBL molecule IDs (no structure supplied; structure-based identity resolution was not requested):")
        lines.append("")
        for mid in report["input"].get("molecule_ids", []):
            lines.append(f"- `{mid}`")
    else:
        lines.append("```")
        lines.append(str(report["input"].get("raw", "")).replace("\n", "\\n"))
        lines.append("```")
        lines.append(f"Declared format: `{report['input'].get('format')}`")
        if report["input"].get("molecule_ids"):
            lines.append(f"Explicit molecule IDs also supplied (reported separately): {', '.join(report['input']['molecule_ids'])}")
    lines.append("")
    res = report["identity_resolution"]
    lines.append("## Identity resolution")
    lines.append("")
    if report["query_mode"] == "explicit_molecule_ids":
        lines.append("- Mode: explicit ChEMBL molecule IDs; structure-based identity resolution was not requested.")
        lines.append("")
        for item in res.get("results", []):
            lines.append(
                f"- `{item['molecule_id']}` — state `{item['state']}` — abstained=`{item['abstained']}` — "
                f"retrieval_blocked=`{item['retrieval_blocked']}` — {item.get('abstention_reason') or 'source-ID retrieval'}"
            )
    else:
        lines.append(f"- State: `{res.get('state')}`")
        lines.append(f"- Abstained: `{res.get('abstained')}`")
        if res.get("abstention_reason"):
            lines.append(f"- Abstention reason: {res.get('abstention_reason')}")
        query = res.get("query") or {}
        if query:
            lines.append(f"- Input format detected: `{query.get('input_format')}`")
            lines.append(f"- Full standardized SMILES: `{query.get('full_smiles')}`")
            lines.append(f"- Full InChIKey: `{query.get('full_inchikey')}`")
            lines.append(f"- Parent SMILES (derived): `{query.get('parent_smiles')}`")
            lines.append(f"- Formal charge: `{query.get('full_formal_charge')}`; unspecified stereo elements: `{query.get('full_unspecified_stereo')}`")
        lines.append("")
        lines.append("### Exact matches")
        lines.append("")
        if res.get("exact_matches"):
            for v in res["exact_matches"]:
                lines.append(f"- `{v['candidate_id']}` — `{v['resolution_state']}` — observations: {', '.join(v['observations'])}")
        else:
            lines.append("None. No raw evidence set is asserted from an exact identity.")
        lines.append("")
        lines.append("### Related candidates (not merged)")
        lines.append("")
        if res.get("related_candidates"):
            for v in res["related_candidates"]:
                lines.append(f"- `{v['candidate_id']}` — `{v['resolution_state']}` — observations: {', '.join(v['observations'])} — {v.get('reason', '')}")
        else:
            lines.append("None.")
        if report.get("explicit_id_resolution"):
            lines.append("")
            lines.append("### Explicit molecule-ID resolution (separate from structure query)")
            lines.append("")
            for item in report["explicit_id_resolution"].get("results", []):
                lines.append(
                    f"- `{item['molecule_id']}` — state `{item['state']}` — abstained=`{item['abstained']}` — "
                    f"retrieval_blocked=`{item['retrieval_blocked']}` — {item.get('abstention_reason') or 'source-ID retrieval'}"
                )
    lines.append("")
    lines.append("## Standardization history")
    lines.append("")
    if report["query_mode"] == "explicit_molecule_ids":
        lines.append("Not applicable: no structure was supplied or standardized in this query mode.")
    else:
        hist = report.get("standardization_history") or []
        if not hist:
            lines.append("No transform events recorded.")
        for ev in hist:
            lines.append(
                f"- step=`{ev.get('step')}` rule=`{ev.get('rule')}` fired=`{ev.get('fired')}` "
                f"severity=`{ev.get('severity')}`: `{ev.get('before_smiles')}` -> `{ev.get('after_smiles')}`"
            )
    lines.append("")
    lines.append("## Raw experimental evidence (source facts)")
    lines.append("")
    lines.append("Raw source fields are shown verbatim from the frozen cache payload. Candidate-derived fields are separate metadata and are not source facts.")
    lines.append("")
    blocks = report.get("evidence_by_candidate") or []
    if not blocks:
        lines.append(report.get("evidence_retrieval_note", "No evidence retrieved."))
    for block in blocks:
        lines.append(f"### Source molecule `{block['molecule_id']}`")
        lines.append("")
        if block.get("retrieval_blocked"):
            lines.append(f"- Retrieval blocked: {block.get('reason')}")
            continue
        lines.append(f"- Record count: {block['record_count']}")
        lines.append(f"- Activity ID set SHA256: `{block['activity_ids_sha256']}`")
        groups = block.get("grouped_by_raw_fields") or []
        lines.append(f"- Raw-field groups: {len(groups)}")
        for g in groups:
            grp = g["group"]
            lines.append(
                f"  - target=`{grp['target_chembl_id']}` standard_type=`{grp['standard_type']}` "
                f"standard_relation=`{grp['standard_relation']}` assay=`{grp['assay_chembl_id']}` "
                f"assay_type=`{grp['assay_type']}` records={g['record_count']}"
            )
        lines.append("")
        lines.append("| activity_id | standard_type | standard_relation | standard_value | standard_units | activity_comment | assay_chembl_id |")
        lines.append("|---|---|---|---|---|---|---|")
        for rec in block["raw_records"]:
            raw = rec["raw_source_payload"]
            def cell(v: Any) -> str:
                return "null" if v is None else str(v).replace("|", "\\|").replace("\n", " ")
            lines.append(
                "| " + " | ".join(
                    cell(raw.get(k)) for k in (
                        "activity_id", "standard_type", "standard_relation", "standard_value",
                        "standard_units", "activity_comment", "assay_chembl_id",
                    )
                ) + " |"
            )
        lines.append("")
    if "explicit_id_evidence" in report:
        lines.append("## Explicit molecule-ID evidence")
        lines.append("")
        lines.append("Requested ChEMBL molecule IDs are retrieved explicitly by source ID; this is not a structure-based identity assertion and is kept separate from structure-derived evidence.")
        lines.append("")
        id_blocks = report.get("explicit_id_evidence") or []
        if not id_blocks:
            lines.append("No explicit molecule-ID evidence requested.")
        for block in id_blocks:
            lines.append(f"### Requested molecule ID `{block['molecule_id']}`")
            lines.append("")
            lines.append(f"- Resolution state: `{block.get('state')}`")
            lines.append(f"- Retrieval blocked: `{block.get('retrieval_blocked')}`")
            if block.get("retrieval_blocked"):
                if block.get("reason"):
                    lines.append(f"- Block reason: {block.get('reason')}")
                lines.append("- Record count: 0 (no records returned; retrieval blocked)")
                lines.append("- Activity ID set SHA256: not available (retrieval blocked)")
                lines.append("")
                continue
            lines.append(f"- Record count: {block['record_count']}")
            lines.append(f"- Activity ID set SHA256: `{block['activity_ids_sha256']}`")
            groups = block.get("grouped_by_raw_fields") or []
            lines.append(f"- Raw-field groups: {len(groups)}")
            for g in groups:
                grp = g["group"]
                lines.append(
                    f"  - target=`{grp['target_chembl_id']}` standard_type=`{grp['standard_type']}` "
                    f"standard_relation=`{grp['standard_relation']}` assay=`{grp['assay_chembl_id']}` "
                    f"assay_type=`{grp['assay_type']}` records={g['record_count']}"
                )
            lines.append("")
            lines.append("| activity_id | standard_type | standard_relation | standard_value | standard_units | activity_comment | assay_chembl_id |")
            lines.append("|---|---|---|---|---|---|---|")
            for rec in block["raw_records"]:
                raw = rec["raw_source_payload"]
                def cell(v: Any) -> str:
                    return "null" if v is None else str(v).replace("|", "\\|").replace("\n", " ")
                lines.append(
                    "| " + " | ".join(
                        cell(raw.get(k)) for k in (
                            "activity_id", "standard_type", "standard_relation", "standard_value",
                            "standard_units", "activity_comment", "assay_chembl_id",
                        )
                    ) + " |"
                )
            lines.append("")
        lines.append("Provenance for both evidence collections is recorded in the Provenance section below.")
        lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report["provenance"], indent=2, sort_keys=True, ensure_ascii=False))
    lines.append("```")
    lines.append("")
    lines.append("## Field origin")
    lines.append("")
    for k, v in sorted(report.get("field_origin", {}).items()):
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for item in report.get("limitations", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)

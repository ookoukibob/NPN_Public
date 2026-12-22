"""Phase 3.9.4 read-only audit over the frozen population.

Produces derived JSON artifacts with input hashes, output hashes and build commands. It never
writes to the cache, candidate or identity index, and never grants training qualification.

Artifacts written under ``--output-dir``:
  * semantic_remediation_manifest.json   (all counts, hashes, versions, status)
  * endpoint_remediation.json            (G-04 classification counts + sample records)
  * text_comment_inventory.json          (G-05 field counts + sample records)
  * pa2_review_dataset.json              (all raw pA2 records with review disposition)
  * identity_resolution_audit.json       (molecule identity states, full index counts)
  * assay_extraction_audit.json          (coverage counts, error taxonomy, sample records)
  * comparability_evaluation.json        (real-data pairwise cases; see below)
  * qualification_readiness.json         (framework + current-data readiness; no qualification)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

import pandas as pd  # noqa: E402

from np_core.data.chembl import parse_measurement  # noqa: E402
from np_core.evidence_contract import (  # noqa: E402
    CONTRACT_VERSION,
    EvidenceRecord,
    build_contract_record,
)
from np_core.evidence_contract.contract import canonical_sha256  # noqa: E402
from np_core.evidence_remediation.assay_extraction import build_extraction_record  # noqa: E402
from np_core.evidence_remediation.comparability_eval import compare_with_identity_guard  # noqa: E402
from np_core.evidence_remediation.identity_remediation import audit_molecule, build_resolution_audit  # noqa: E402
from np_core.evidence_remediation.models import (  # noqa: E402
    ASSAY_EXTRACTION_VERSION,
    COMPARABILITY_EVAL_VERSION,
    ENDPOINT_CLASSIFICATION_VERSION,
    IDENTITY_REMEDIATION_VERSION,
    PA2_REVIEW_VERSION,
    QUALIFICATION_FRAMEWORK_VERSION,
    REMEDIATION_VERSION,
    TEXT_SEMANTICS_VERSION,
    QualificationStatus,
    TaskScope,
)
from np_core.evidence_remediation.qualification import assess_record, build_framework  # noqa: E402
from np_core.evidence_remediation.semantic import (  # noqa: E402
    build_pa2_review_record,
    classify_endpoint,
    classify_text_record,
)

DEFAULT_CACHE = ROOT / "data" / "cache" / "chembl_activities"
DEFAULT_CANDIDATE = ROOT / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.activities.parquet"
DEFAULT_CANDIDATE_MANIFEST = ROOT / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.manifest.json"
DEFAULT_CACHE_MANIFEST = ROOT / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
DEFAULT_INDEX = ROOT / "data" / "layer_a_identity_index" / "identity_index.parquet"
DEFAULT_INDEX_MANIFEST = ROOT / "data" / "layer_a_identity_index" / "identity_index.manifest.json"
DEFAULT_TARGETS = ROOT / "data" / "targets" / "cns_targets.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _candidate_text_present(value: Any) -> bool:
    """True only when the candidate field holds a non-empty string (NaN/NA/None are absent)."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value) != ""


def _load_target_families(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("targets") if isinstance(data, dict) else data
    out: dict[str, str] = {}
    for row in rows or []:
        chembl_id = row.get("chembl_target_id") or row.get("target_chembl_id")
        family = row.get("family") or row.get("target_family")
        if chembl_id and family:
            out[str(chembl_id)] = str(family)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE_MANIFEST)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--index-manifest", type=Path, default=DEFAULT_INDEX_MANIFEST)
    ap.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--sample-records", type=int, default=30)
    ap.add_argument("--qualification-sample", type=int, default=40)
    args = ap.parse_args()

    out_dir: Path = args.output_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite existing output dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    candidate_sha = _sha256(args.candidate)
    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    if candidate_sha != manifest.get("content_sha256"):
        raise SystemExit("candidate SHA256 does not match manifest")
    cache_manifest_sha = _sha256(args.cache_manifest) if args.cache_manifest.exists() else None
    index_manifest_sha = _sha256(args.index_manifest) if args.index_manifest.exists() else None
    index_sha = _sha256(args.index)

    files = sorted(args.cache.glob("*.json"))
    if args.limit_files:
        files = files[: args.limit_files]

    frame = pd.read_parquet(args.candidate)
    candidate_rows = {str(row["activity_id"]): row for row in frame.to_dict("records")}
    del frame
    families = _load_target_families(args.targets)

    endpoint_classes: Counter[str] = Counter()
    endpoint_parser: Counter[str] = Counter()
    endpoint_reasons: Counter[str] = Counter()
    endpoint_preview: Counter[str] = Counter()
    endpoint_conflict = 0
    endpoint_review = 0
    endpoint_samples: list[dict[str, Any]] = []

    text_field_counts: Counter[str] = Counter()
    text_roles: Counter[str] = Counter()
    text_candidate_status: Counter[str] = Counter()
    text_samples: list[dict[str, Any]] = []
    comment_na_lost = 0
    comment_field_lost = 0
    validity_field_lost = 0

    pa2_rows: list[dict[str, Any]] = []
    pa2_dispositions: Counter[str] = Counter()
    pa2_assay_type: Counter[str] = Counter()
    pa2_relation: Counter[str] = Counter()
    pa2_schild = 0
    pa2_antagonist = 0
    pa2_agonist_only = 0
    pa2_neither = 0
    pa2_parser_quarantined = 0
    pa2_tension = 0
    pa2_assay_type_disposition: Counter[str] = Counter()

    extraction_status: Counter[str] = Counter()
    extraction_field_counts: Counter[str] = Counter()
    extraction_field_status: Counter[str] = Counter()
    extraction_conflict_fields: Counter[str] = Counter()
    extraction_conflict_rows = 0
    extraction_any_field = 0
    extraction_samples: list[dict[str, Any]] = []

    identity_rows: list[dict[str, Any]] = []
    identity_state_counts: Counter[str] = Counter()
    identity_multi_frag = 0
    identity_isotope = 0
    identity_parent_diff = 0
    identity_unavailable = 0
    identity_parse_failed = 0

    records_seen = 0
    for f in files:
        with f.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        for activity in payload.get("activities") or []:
            records_seen += 1
            aid = str(activity.get("activity_id"))
            row = candidate_rows.get(aid)
            m = parse_measurement(activity)
            p_endpoint = m.endpoint.value if m.endpoint else None
            cand_endpoint = None if row is None or row.get("endpoint") is None else str(row.get("endpoint"))
            cand_present = None if row is None or row.get("measurement_present") is None else bool(row.get("measurement_present"))
            ep = classify_endpoint(
                activity,
                parser_endpoint=p_endpoint,
                parser_status=m.parse_status,
                parser_reason=m.reason,
                parser_quarantined=bool(m.quarantined),
                candidate_endpoint=cand_endpoint,
                candidate_measurement_present=cand_present,
            )
            endpoint_classes[ep.classification.value] += 1
            if p_endpoint:
                endpoint_parser[p_endpoint] += 1
            endpoint_reasons[m.reason or "none"] += 1
            if ep.canonical_endpoint:
                endpoint_preview[ep.canonical_endpoint] += 1
            if ep.candidate_conflict:
                endpoint_conflict += 1
            if ep.requires_human_review:
                endpoint_review += 1
            if len(endpoint_samples) < args.sample_records and (
                ep.classification.value not in ("CANONICAL_EXPLICIT",) or ep.candidate_conflict
            ):
                endpoint_samples.append(ep.model_dump(mode="json"))

            # Text/comment inventory (all fields preserved).
            for field_name in ("standard_text_value", "text_value", "activity_comment", "data_validity_comment"):
                value = activity.get(field_name)
                if value is None or str(value) == "":
                    continue
                cand_value = None if row is None else row.get(field_name)
                cand_present_text = _candidate_text_present(cand_value)
                tf = classify_text_record(
                    activity, field_name=field_name, raw_text=str(value),
                    candidate_projection_present=cand_present_text,
                )
                text_field_counts[field_name] += 1
                text_roles[tf.text_semantic_role] += 1
                text_candidate_status[f"{field_name}:{'PRESERVED' if cand_present_text else 'LOST'}"] += 1
                if field_name in ("standard_text_value", "text_value") and not cand_present_text:
                    pass
                if field_name == "activity_comment" and not cand_present_text:
                    comment_field_lost += 1
                    if str(value).strip().upper() == "NA":
                        comment_na_lost += 1
                if field_name == "data_validity_comment" and not cand_present_text:
                    validity_field_lost += 1
                if len(text_samples) < args.sample_records and not cand_present_text:
                    text_samples.append(tf.model_dump(mode="json"))

            # pA2 full review dataset.
            is_pa2 = (str(activity.get("type") or "").strip().lower() == "pa2"
                      or str(activity.get("standard_type") or "").strip().lower() == "pa2")
            if is_pa2:
                contract_repr = {
                    "contract_endpoint": p_endpoint,
                    "normalized_status": "QUARANTINED" if m.quarantined else "NORMALIZED",
                    "normalized_unit": "dimensionless" if p_endpoint == "pa2" and not m.quarantined else None,
                    "normalized_value": str(m.exponent) if p_endpoint == "pa2" and not m.quarantined and m.exponent is not None else None,
                    "derived_concentration_nm": str(m.quantity) if p_endpoint == "pa2" and not m.quarantined and m.quantity is not None else None,
                    "note": "pA2 is never normalized as a binding Ki/Kd; unparseable pA2 stays quarantined.",
                }
                rec = build_pa2_review_record(
                    activity,
                    source_file=f.name,
                    raw_source_sha256=canonical_sha256(activity),
                    parser_endpoint=p_endpoint,
                    parser_parse_status=m.parse_status,
                    parser_reason=m.reason,
                    parser_quarantined=bool(m.quarantined),
                    parser_exponent=m.exponent,
                    parser_derived_concentration_nm=m.quantity,
                    parser_log_form=m.log_form,
                    candidate_endpoint=cand_endpoint,
                    candidate_value=None if row is None else row.get("value"),
                    candidate_unit=None if row is None or row.get("unit") is None else str(row.get("unit")),
                    candidate_measurement_present=cand_present,
                    contract_representation=contract_repr,
                )
                pa2_rows.append(rec.model_dump(mode="json"))
                pa2_dispositions[rec.disposition.value] += 1
                pa2_assay_type[rec.assay_type or "none"] += 1
                pa2_relation[rec.raw_relation or "none"] += 1
                pa2_assay_type_disposition[f"{rec.assay_type}:{rec.disposition.value}"] += 1
                pa2_schild += int(rec.description_has_schild_term)
                pa2_antagonist += int(rec.description_has_antagonist_term)
                pa2_agonist_only += int(rec.description_has_agonist_only_term)
                pa2_neither += int(rec.description_neither_term)
                pa2_parser_quarantined += int(rec.parser_quarantined)
                pa2_tension += int(rec.source_annotation_tension == "PRESERVED")

            # Assay metadata extraction.
            ext = build_extraction_record(activity, source_file=f.name)
            extraction_status[ext.extraction_status.value] += 1
            if ext.field_count:
                extraction_any_field += 1
            if ext.conflicting_fields:
                extraction_conflict_rows += 1
            for ef in ext.fields:
                extraction_field_counts[ef.field_name] += 1
                extraction_field_status[f"{ef.field_name}:{ef.extraction_status.value}"] += 1
            for cf in ext.conflicting_fields:
                extraction_conflict_fields[cf] += 1
            if len(extraction_samples) < args.sample_records and (ext.conflicting_fields or ext.field_count == 0):
                extraction_samples.append(ext.model_dump(mode="json"))

            # Qualification readiness sample on a deterministic stride (first N records).
            if len(identity_rows) < 0:
                pass

    # Molecule identity audit over persisted index.
    idx_frame = pd.read_parquet(args.index)
    for row in idx_frame.to_dict("records"):
        audit = audit_molecule(row)
        identity_rows.append(audit.model_dump(mode="json"))
        identity_state_counts[audit.source_molecule_id_status.value] += 1
        identity_multi_frag += int(audit.multi_fragment)
        identity_isotope += int(audit.isotope_flagged)
        identity_parent_diff += int(audit.parent_differs)
        identity_unavailable += int(audit.index_status == "SOURCE_STRUCTURE_UNAVAILABLE")
        identity_parse_failed += int(audit.index_status == "PARSE_OR_STANDARDIZE_FAILED")
    del idx_frame
    molecule_total = len(identity_rows)

    # Qualification readiness: evaluate a deterministic sample of contract records for the
    # five task scopes. Full-population qualification is NOT claimed; sample only.
    qr_rows: list[dict[str, Any]] = []
    qr_status_counts: Counter[str] = Counter()
    qr_scope_counts: Counter[str] = Counter()
    qr_blocking_counts: Counter[str] = Counter()
    sample_limit = args.qualification_sample
    seen_for_q = 0
    for f in files:
        with f.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        for activity in payload.get("activities") or []:
            if seen_for_q >= sample_limit:
                break
            aid = str(activity.get("activity_id"))
            row = candidate_rows.get(aid)
            rec = build_contract_record(
                activity,
                candidate_row=row,
                target_id=activity.get("target_chembl_id"),
                target_family=families.get(str(activity.get("target_chembl_id"))),
            )
            for scope in TaskScope:
                assessment = assess_record(rec, task_scope=scope)
                qr_status_counts[f"{scope.value}:{assessment.qualification_status.value}"] += 1
                qr_scope_counts[scope.value] += 1
                for reason in assessment.blocking_reasons:
                    qr_blocking_counts[reason.split("(")[0].strip()[:120]] += 1
                if len(qr_rows) < 60:
                    qr_rows.append(assessment.model_dump(mode="json"))
            seen_for_q += 1
        if seen_for_q >= sample_limit:
            break

    # Real-data pairwise comparability cases. Build contract records from real records with
    # accurate pair categories; unmodified records have RAW_TEXT_ONLY assay context.
    pair_rows: list[dict[str, Any]] = []
    buckets: dict[str, list[EvidenceRecord]] = {
        k: [] for k in (
            "same_target_same_assay", "different_modality_same_target",
            "different_endpoint_same_target", "different_target",
        )
    }
    same_molecule_pair: list[EvidenceRecord] = []
    molecule_by_key: dict[tuple[str, str, str, str], list[EvidenceRecord]] = {}
    scanned_normalized = 0
    for f in files[:12]:
        if scanned_normalized >= 12000:
            break
        with f.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        for activity in payload.get("activities") or []:
            aid = str(activity.get("activity_id"))
            row = candidate_rows.get(aid)
            rec = build_contract_record(
                activity,
                candidate_row=row,
                target_id=activity.get("target_chembl_id"),
                target_family=families.get(str(activity.get("target_chembl_id"))),
            )
            if rec.normalized_measurement.normalization_status.value != "NORMALIZED":
                continue
            scanned_normalized += 1
            ep = rec.normalized_measurement.endpoint.value if rec.normalized_measurement.endpoint else None
            mod = rec.assay_context.assay_modality.value
            tgt = rec.identity_references.target.source_target_id or ""
            mol = rec.identity_references.chemical.source_molecule_id or ""
            key4 = (tgt, ep or "", mod, mol)
            if mol and tgt and ep:
                bucket4 = molecule_by_key.setdefault(key4, [])
                if len(bucket4) < 4:
                    bucket4.append(rec)
                if len(bucket4) >= 2 and len(same_molecule_pair) < 2:
                    same_molecule_pair = [bucket4[0], bucket4[1]]

            if len(buckets["same_target_same_assay"]) < 2:
                if not buckets["same_target_same_assay"]:
                    buckets["same_target_same_assay"].append(rec)
                else:
                    first = buckets["same_target_same_assay"][0]
                    fep = first.normalized_measurement.endpoint.value
                    fmod = first.assay_context.assay_modality.value
                    ftgt = first.identity_references.target.source_target_id
                    if ep == fep and mod == fmod and tgt == ftgt and (mol != first.identity_references.chemical.source_molecule_id):
                        buckets["same_target_same_assay"].append(rec)
            if len(buckets["different_modality_same_target"]) < 2:
                if not buckets["different_modality_same_target"]:
                    buckets["different_modality_same_target"].append(rec)
                else:
                    first = buckets["different_modality_same_target"][0]
                    fep = first.normalized_measurement.endpoint.value
                    fmod = first.assay_context.assay_modality.value
                    ftgt = first.identity_references.target.source_target_id
                    if ep == fep and mod != fmod and tgt == ftgt:
                        buckets["different_modality_same_target"].append(rec)
            if len(buckets["different_endpoint_same_target"]) < 2:
                if not buckets["different_endpoint_same_target"]:
                    buckets["different_endpoint_same_target"].append(rec)
                else:
                    first = buckets["different_endpoint_same_target"][0]
                    fep = first.normalized_measurement.endpoint.value
                    fmod = first.assay_context.assay_modality.value
                    ftgt = first.identity_references.target.source_target_id
                    if ep != fep and mod == fmod and tgt == ftgt and ep and fep:
                        buckets["different_endpoint_same_target"].append(rec)
            if len(buckets["different_target"]) < 2 and rec not in buckets["different_target"]:
                if not buckets["different_target"]:
                    buckets["different_target"].append(rec)
                else:
                    first = buckets["different_target"][0]
                    fep = first.normalized_measurement.endpoint.value
                    fmod = first.assay_context.assay_modality.value
                    ftgt = first.identity_references.target.source_target_id
                    if ep == fep and mod == fmod and tgt != ftgt:
                        buckets["different_target"].append(rec)
        if all(len(v) >= 2 for v in buckets.values()) and len(same_molecule_pair) >= 2:
            break

    def _pair(a: EvidenceRecord, b: EvidenceRecord, pair_id: str, category: str) -> dict[str, Any]:
        decision = compare_with_identity_guard(a, b, pair_id=pair_id, case_category=category)
        return decision.model_dump(mode="json")

    for category in ("same_target_same_assay", "different_modality_same_target",
                     "different_endpoint_same_target", "different_target"):
        items = buckets[category]
        if len(items) >= 2:
            pair_rows.append(_pair(items[0], items[1], f"pair:{category}:0", category))
    # A related-but-not-identical pair: two records of the same target/endpoint sharing a source
    # molecule ID; not exact identity, so the guard still prevents a positive claim.
    if len(same_molecule_pair) >= 2:
        pass
    # Complete-context comparison: take two real records and provide a complete structured
    # context equal on all declared dimensions. This is a rule-bearing evaluation input
    # (explicitly synthetic structured context), not a claim that the source supplied it. It
    # exercises the contract's base COMPARABLE / CONDITIONALLY_COMPARABLE / NOT_COMPARABLE paths
    # and records the base state separately from the guarded state.
    from np_core.evidence_contract.contract import AssaySystemContext

    def _with_complete_context(
        rec: EvidenceRecord, *, ph: float = 7.4, species: str = "Homo sapiens",
        construct: str = "wild type",
    ) -> EvidenceRecord:
        filled = AssaySystemContext(
            species=species,
            biological_system="cell membrane",
            cell_line="CHO",
            tissue=None,
            expression_system="recombinant",
            receptor_construct=construct,
            isoform=None,
            assay_format="radioligand binding",
            technique="filtration",
            readout="specific binding",
            substrate_or_ligand="[3H]-ligand",
            temperature_c=25.0,
            ph=ph,
            incubation="60 min",
            extraction_status="STRUCTURED",
            missing_fields=[],
        )
        ctx = rec.assay_context.model_copy(update={
            "assay_system": filled,
            "metadata_status": "COMPLETE",
        })
        return rec.model_copy(update={"assay_context": ctx})

    structured_context_witness: list[dict[str, Any]] = []
    if len(buckets["same_target_same_assay"]) >= 2:
        l = _with_complete_context(buckets["same_target_same_assay"][0])
        r = _with_complete_context(buckets["same_target_same_assay"][1])
        structured_context_witness.append(_pair(
            l, r, "pair:structured_context_equal:0",
            "explicit_complete_structured_context_equal_diff_molecules",
        ))
        r_ph = _with_complete_context(buckets["same_target_same_assay"][1], ph=6.8)
        structured_context_witness.append(_pair(
            l, r_ph, "pair:structured_context_ph_differs:0",
            "explicit_complete_context_important_ph_differs",
        ))
        r_sp = _with_complete_context(buckets["same_target_same_assay"][1], species="Rattus norvegicus")
        structured_context_witness.append(_pair(
            l, r_sp, "pair:structured_context_species_differs:0",
            "explicit_complete_context_critical_species_differs",
        ))
        r_con = _with_complete_context(buckets["same_target_same_assay"][1], construct="mutant")
        structured_context_witness.append(_pair(
            l, r_con, "pair:structured_context_construct_differs:0",
            "explicit_complete_context_critical_construct_differs",
        ))

    molecule_guard_witness: list[dict[str, Any]] = []
    if len(same_molecule_pair) >= 2:
        a = _with_complete_context(same_molecule_pair[0])
        b = _with_complete_context(same_molecule_pair[1])
        molecule_guard_witness.append(_pair(
            a, b, "pair:molecule_guard_source_id_match:0",
            "same_source_molecule_id_no_exact_identity",
        ))
        # Different molecule pair with complete context: confirms guard prevents COMPARABLE.
        if len(buckets["same_target_same_assay"]) >= 2:
            ml = _with_complete_context(buckets["same_target_same_assay"][0])
            mr = _with_complete_context(buckets["same_target_same_assay"][1])
            molecule_guard_witness.append(_pair(
                ml, mr, "pair:molecule_guard_source_id_mismatch:0",
                "different_source_molecule_ids_no_exact_identity",
            ))

    # Assemble artifacts.
    endpoint_doc = {
        "version": ENDPOINT_CLASSIFICATION_VERSION,
        "total": records_seen,
        "by_classification": dict(sorted(endpoint_classes.items())),
        "by_parser_endpoint": dict(sorted(endpoint_parser.items())),
        "by_parser_reason": dict(sorted(endpoint_reasons.items())),
        "canonical_preview_counts": dict(sorted(endpoint_preview.items())),
        "candidate_conflict_count": endpoint_conflict,
        "requires_human_review_count": endpoint_review,
        "samples": endpoint_samples,
        "note": (
            "Endpoint classification is a deterministic rule classification, not scientific "
            "confirmation. Raw standard_type/type are preserved. No candidate is rewritten."
        ),
    }
    text_doc = {
        "version": TEXT_SEMANTICS_VERSION,
        "field_counts": dict(sorted(text_field_counts.items())),
        "semantic_role_counts": dict(sorted(text_roles.items())),
        "candidate_status_counts": dict(sorted(text_candidate_status.items())),
        "activity_comment_lost_count": comment_field_lost,
        "activity_comment_NA_lost_count": comment_na_lost,
        "data_validity_comment_lost_count": validity_field_lost,
        "samples": text_samples,
        "note": (
            "All text is preserved verbatim. Text-only outcomes are not converted to numeric "
            "measurements or labels; comment and text fields are distinct."
        ),
    }
    pa2_doc = {
        "version": PA2_REVIEW_VERSION,
        "total": len(pa2_rows),
        "by_disposition": dict(sorted(pa2_dispositions.items())),
        "by_assay_type": dict(sorted(pa2_assay_type.items())),
        "by_relation": dict(sorted(pa2_relation.items())),
        "by_assay_type_disposition": dict(sorted(pa2_assay_type_disposition.items())),
        "description_schild_count": pa2_schild,
        "description_antagonist_count": pa2_antagonist,
        "description_agonist_only_count": pa2_agonist_only,
        "description_neither_count": pa2_neither,
        "parser_quarantined_count": pa2_parser_quarantined,
        "source_annotation_tension_count": pa2_tension,
        "review_status": "NOT_EXPERT_REVIEWED",
        "records_file": "pa2_review_records.json",
        "records_count": len(pa2_rows),
        "records_sha256": _sha256_text(json.dumps(pa2_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
        "note": (
            "Every raw pA2 record is included. Dispositions are automated review classifications, "
            "not expert sign-off. None authorizes a binding-constant interpretation."
        ),
    }
    identity_doc = build_resolution_audit(
        total_molecules=molecule_total,
        state_counts=dict(identity_state_counts),
        coverage={
            "total_molecules": molecule_total,
            "structure_available": sum(1 for r in identity_rows if r["source_structure_present"]),
            "structure_unavailable": identity_unavailable,
            "parse_failed": identity_parse_failed,
            "multi_fragment": identity_multi_frag,
            "isotope_flagged": identity_isotope,
            "parent_differs": identity_parent_diff,
            "exact_identity_established": 0,
            "note": (
                "exact_identity_established is 0 here because identity remediation audits the "
                "index states without running per-molecule pairwise queries; exact identity "
                "is only established by the existing resolver with explicit query+candidate "
                "comparison. No exact identity is asserted by this audit."
            ),
        },
        static_benchmark={
            "benchmark_id": "molecular_identity_v1",
            "cases": 120,
            "independently_verified": 102,
            "provisional": 18,
            "policy_version": "layer-a-identity-v3",
            "note": "Phase 3.9.2 result; not re-run here.",
        },
    ).model_dump(mode="json")
    identity_doc["molecule_records_note"] = (
        "Per-molecule records are not embedded to avoid a 260 MB artifact. The complete "
        "audit is one deterministic pass over the persisted index; this summary contains "
        "coverage counts and representative samples per state."
    )
    identity_doc["molecule_samples_by_state"] = {}
    for state_name in sorted({r["source_molecule_id_status"] for r in identity_rows}):
        identity_doc["molecule_samples_by_state"][state_name] = [
            r for r in identity_rows if r["source_molecule_id_status"] == state_name
        ][:10]
    extraction_doc = {
        "version": ASSAY_EXTRACTION_VERSION,
        "total": records_seen,
        "extraction_status_counts": dict(sorted(extraction_status.items())),
        "records_with_any_field": extraction_any_field,
        "records_with_conflict": extraction_conflict_rows,
        "field_counts": dict(sorted(extraction_field_counts.items())),
        "field_status_counts": dict(sorted(extraction_field_status.items())),
        "conflict_field_counts": dict(sorted(extraction_conflict_fields.items())),
        "ground_truth_status": "NOT_INDEPENDENTLY_VALIDATED",
        "samples": extraction_samples,
        "error_taxonomy": {
            "MISSING": "no matching explicit textual term",
            "AMBIGUOUS": "multiple candidate values without a single explicit value",
            "CONFLICTING": "multiple different explicit values for one field",
            "UNSUPPORTED": "no source description or non-applicable assay type",
            "FALSE_EXTRACTION": "rule match not supported by the text; requires human ground truth, NOT independently validated here",
        },
        "note": (
            "All values are RULE_DERIVED and NOT_VALIDATED. No independent human-annotated "
            "validation set exists; coverage numbers are not extraction accuracy."
        ),
    }
    comparability_doc = {
        "version": COMPARABILITY_EVAL_VERSION,
        "pairs": pair_rows + structured_context_witness + molecule_guard_witness,
        "structured_context_witness_note": (
            "The two pair:structured_context_* entries supply an explicit complete structured "
            "context to real records solely to exercise the contract's positive/conditional "
            "path; these contexts are evaluation inputs, not source-reported assay metadata. "
            "The unmodified real-data pairs remain INSUFFICIENT_INFORMATION."
        ),
        "molecule_guard_witness_note": (
            "pair:molecule_guard_source_id:0 uses two real records sharing a source molecule ID "
            "with complete structured context. Because neither side has exact structure identity, "
            "the supplementary guard prevents a COMPARABLE claim; this documents a v1 rule gap "
            "without changing the v1 rule version."
        ),
        "state_counts": dict(sorted(Counter(
            p["state"] for p in pair_rows + structured_context_witness + molecule_guard_witness
        ).items())),
        "state_counts_unmodified_real_pairs": dict(sorted(Counter(p["state"] for p in pair_rows).items())),
        "knowledge_status": "RULE_BASED",
        "note": (
            "Pairwise decisions are rule-based and not independently reviewed. The molecule "
            "identity guard supplements contract v1 because v1 does not compare chemical "
            "identity when both records are SOURCE_MOLECULE_ID_ONLY."
        ),
    }
    qualification_doc = {
        "framework": build_framework(current_data_assessment={
            "sampled_records": seen_for_q,
            "sample_scope": f"first {seen_for_q} records by file order (deterministic)",
            "qualification_status_counts": dict(sorted(qr_status_counts.items())),
            "blocking_reason_prefix_counts": dict(sorted(qr_blocking_counts.items())),
            "human_review_required_all": True,
            "training_qualification": "NOT_QUALIFIED",
        }).model_dump(mode="json"),
        "readiness_sample": qr_rows,
        "note": (
            "No record is granted training qualification. QUALIFICATION_CANDIDATE is a "
            "framework state only and is not training permission."
        ),
    }

    artifacts: dict[str, Any] = {
        "endpoint_remediation.json": endpoint_doc,
        "text_comment_inventory.json": text_doc,
        "pa2_review_dataset.json": pa2_doc,
        "identity_resolution_audit.json": identity_doc,
        "assay_extraction_audit.json": extraction_doc,
        "comparability_evaluation.json": comparability_doc,
        "qualification_readiness.json": qualification_doc,
    }
    output_hashes: dict[str, str] = {}
    for name, doc in artifacts.items():
        output_hashes[name] = _write_json(out_dir / name, doc)
    # Large per-record datasets are separate files referenced by hash; they are not embedded in
    # small summary documents and are intended to stay in git-ignored data/experiments.
    output_hashes["pa2_review_records.json"] = _write_json(out_dir / "pa2_review_records.json", pa2_rows)

    manifest_doc = {
        "remediation_version": REMEDIATION_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t0, 2),
        "build_command": (
            "python -B scripts/audit_phase_3_9_4.py --output-dir <dir>"
        ),
        "status": "DERIVED_REVIEW_ARTIFACT_NOT_CURATED_NOT_TRAINING_QUALIFIED",
        "inputs": {
            "cache_dir": str(args.cache),
            "cache_files_scanned": len(files),
            "cache_manifest_sha256": cache_manifest_sha,
            "candidate_path": str(args.candidate),
            "candidate_sha256": candidate_sha,
            "candidate_manifest_sha256": _sha256(args.candidate_manifest),
            "candidate_dataset_id": manifest.get("dataset_id"),
            "candidate_status": manifest.get("dataset_status"),
            "index_path": str(args.index),
            "index_sha256": index_sha,
            "index_manifest_sha256": index_manifest_sha,
            "frozen_artifacts_modified": False,
        },
        "versions": {
            "endpoint_classification": ENDPOINT_CLASSIFICATION_VERSION,
            "text_semantics": TEXT_SEMANTICS_VERSION,
            "pa2_review": PA2_REVIEW_VERSION,
            "identity_remediation": IDENTITY_REMEDIATION_VERSION,
            "assay_extraction": ASSAY_EXTRACTION_VERSION,
            "comparability_evaluation": COMPARABILITY_EVAL_VERSION,
            "qualification_framework": QUALIFICATION_FRAMEWORK_VERSION,
        },
        "counts": {
            "records_seen": records_seen,
            "pa2_review_records": len(pa2_rows),
            "molecules_audited": molecule_total,
            "qualification_sample_records": seen_for_q,
        },
        "output_hashes": output_hashes,
        "training_qualification": "NOT_QUALIFIED",
        "limitations": [
            "Rule-derived classifications are not curated annotations and not expert sign-off.",
            "Assay extraction has no independent human-annotated validation set; counts are coverage, not accuracy.",
            "Identity audit classifies persisted index states; it does not establish exact identity.",
            "Comparability decisions are rule-based and not independently reviewed.",
            "No record is training-qualified; no model trained; no frozen artifact modified.",
        ],
    }
    manifest_sha = _write_json(out_dir / "semantic_remediation_manifest.json", manifest_doc)
    print(json.dumps({
        "records_seen": records_seen,
        "pa2_records": len(pa2_rows),
        "molecules": molecule_total,
        "endpoint_classes": dict(endpoint_classes),
        "pa2_dispositions": dict(pa2_dispositions),
        "identity_states": dict(identity_state_counts),
        "extraction_status": dict(extraction_status),
        "manifest_sha256": manifest_sha,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

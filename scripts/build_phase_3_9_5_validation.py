"""Phase 3.9.5 validation artifacts builder (read-only over frozen inputs).

Builds:
  * comparability_v2_adversarial.json     — synthetic adversarial cases with expected outcomes
                                            defined by policy (not by the rules under test).
  * comparability_benchmark_v2.json       — real-data stratified pairs, per-axis labels,
                                            v1/v2 decisions, provisional status.
  * assay_extraction_validation_sample.json — blind sample (no extraction output).
  * assay_extraction_validation.json       — protocol, annotation schema, metrics (INSUFFICIENT
                                            without independent labels), review queue placeholders.
  * pa2_adjudication_queue.json            — prioritized expert review queue + manifest.
  * qualification_gate_validation.json     — synthetic gate-behavior test cases and results.
  * demo_records.jsonl                     — contract records for pair construction (rebuildable).

It does NOT modify frozen assets, does not train models, and does not label anything as
expert-reviewed or curated.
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

from np_core.evidence_contract import build_contract_record  # noqa: E402
from np_core.evidence_remediation.assay_extraction import build_extraction_record  # noqa: E402
from np_core.evidence_validation.comparability_v2 import evaluate_pair_v2  # noqa: E402
from np_core.evidence_validation.extraction_validation import (  # noqa: E402
    ANNOTATION_FIELDS,
    ANNOTATION_GUIDELINES_VERSION,
    ANNOTATION_PROTOCOL_VERSION,
    ANNOTATION_SCHEMA_VERSION,
    DEFAULT_SAMPLE_SEED,
    build_blind_sample,
    evaluate_expression,
    label_sha256,
)
from np_core.evidence_validation.models import (  # noqa: E402
    AnalysisUse,
    LabelStatus,
)
from np_core.evidence_validation.pa2_adjudication import (  # noqa: E402
    build_manifest,
    build_queue_items,
)

DEFAULT_CACHE = ROOT / "data" / "cache" / "chembl_activities"
DEFAULT_CANDIDATE = ROOT / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.activities.parquet"
DEFAULT_TARGETS = ROOT / "data" / "targets" / "cns_targets.json"
DEFAULT_PA2 = ROOT / "docs" / "research" / "phase_3_9_4" / "pa2_review_records.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_target_families(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("targets") if isinstance(data, dict) else data
    out: dict[str, str] = {}
    for row in rows or []:
        cid = row.get("chembl_target_id") or row.get("target_chembl_id")
        fam = row.get("family") or row.get("target_family")
        if cid and fam:
            out[str(cid)] = str(fam)
    return out


def _build_benchmark_pairs(
    *,
    cache_files: list[Path],
    candidate_rows: dict[str, dict[str, Any]],
    families: dict[str, str],
    resolutions: dict[str, dict[str, Any]] | None = None,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> list[dict[str, Any]]:
    """Construct stratified real-data pairs with v2 per-axis decisions (rule-based).

    Pair categories are selected by explicit source-field criteria (same/different target,
    assay type, species/description markers, endpoint, molecule ID). Expected labels are NOT
    asserted as ground truth; decisions are RULE_BASED and every pair has a provisional
    human-review question.
    """
    import random

    records: list[dict[str, Any]] = []
    for path in cache_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            if activity.get("assay_description") is None:
                continue
            aid = str(activity.get("activity_id"))
            row = candidate_rows.get(aid)
            if row is None or row.get("measurement_present") is not True:
                continue
            records.append(activity)
        if len(records) >= 40000:
            break
    rng = random.Random(seed)
    rng.shuffle(records)
    by_target: dict[str, list[dict[str, Any]]] = {}
    by_molecule: dict[str, list[dict[str, Any]]] = {}
    for act in records:
        by_target.setdefault(str(act.get("target_chembl_id")), []).append(act)
        by_molecule.setdefault(str(act.get("molecule_chembl_id")), []).append(act)
    pairs: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def add_pair(left: dict[str, Any], right: dict[str, Any], category: str) -> None:
        if str(left["activity_id"]) == str(right["activity_id"]):
            return
        used_ids.update({str(left["activity_id"]), str(right["activity_id"])})
        lref = _build_record(left, candidate_rows, families, resolutions)
        rref = _build_record(right, candidate_rows, families, resolutions)
        analysis_use = (
            AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION
            if category in ("same_target_same_assay_same_molecule", "same_target_diff_assay_type",
                            "different_molecules_identical_context", "censored_value_pair")
            else AnalysisUse.DESCRIPTIVE_PAIRWISE_REVIEW
        )
        decision = evaluate_pair_v2(
            lref, rref, pair_id=f"cmpv2:{len(pairs):04d}", case_category=category,
            analysis_use=analysis_use,
        )
        blob = decision.model_dump(mode="json")
        blob["review_questions"] = _review_questions(decision)
        blob["benchmark_label_status"] = "RULE_BASED_PROVISIONAL"
        blob["left_description"] = str(left.get("assay_description") or "")[:400]
        blob["right_description"] = str(right.get("assay_description") or "")[:400]
        blob["left_source"] = {
            "activity_id": str(left["activity_id"]),
            "target": left.get("target_chembl_id"), "assay_type": left.get("assay_type"),
            "standard_type": left.get("standard_type"), "type": left.get("type"),
            "molecule": left.get("molecule_chembl_id"),
        }
        blob["right_source"] = {
            "activity_id": str(right["activity_id"]),
            "target": right.get("target_chembl_id"), "assay_type": right.get("assay_type"),
            "standard_type": right.get("standard_type"), "type": right.get("type"),
            "molecule": right.get("molecule_chembl_id"),
        }
        pairs.append(blob)

    # Category generators over real records.
    same_target_groups = [(t, acts) for t, acts in by_target.items() if len(acts) >= 4]

    def first_pair_for(acts: list[dict[str, Any]], *, same_molecule: bool,
                       assay_type_equal: bool, endpoint_equal: bool) -> tuple[dict[str, Any], dict[str, Any]] | None:
        for i in range(min(len(acts), 40)):
            a = acts[i]
            for b in acts[i + 1:min(len(acts), 40)]:
                if same_molecule and str(a.get("molecule_chembl_id")) != str(b.get("molecule_chembl_id")):
                    continue
                if not same_molecule and str(a.get("molecule_chembl_id")) == str(b.get("molecule_chembl_id")):
                    continue
                if assay_type_equal and str(a.get("assay_type")) != str(b.get("assay_type")):
                    continue
                if not assay_type_equal and str(a.get("assay_type")) == str(b.get("assay_type")):
                    continue
                if endpoint_equal and str(a.get("standard_type")) != str(b.get("standard_type")):
                    continue
                if not endpoint_equal and str(a.get("standard_type")) == str(b.get("standard_type")):
                    continue
                return a, b
        return None

    def try_category(name: str, *, same_molecule: bool, assay_type_equal: bool,
                     endpoint_equal: bool, need_target: bool = True, max_tries: int = 60) -> bool:
        if len(pairs) and pairs[-1]["case_category"] == name:
            return True
        pool = same_target_groups if need_target else [
            (str(acts[i]["activity_id"]), acts) for i, acts in enumerate(by_target.values()) if len(acts) >= 4
        ]
        for _, acts in rng.sample(pool, min(max_tries, len(pool))):
            found = first_pair_for(acts, same_molecule=same_molecule,
                                   assay_type_equal=assay_type_equal, endpoint_equal=endpoint_equal)
            if found is not None:
                add_pair(found[0], found[1], name)
                return True
        return False

    # Independent per-axis labels are not available; pair decisions are RULE_BASED_PROVISIONAL.
    # The molecule-level identity states come from the full-population resolution run when
    # available (resolutions loaded in main).
    # Same-molecule category: use by_molecule pool (a molecule occurs across multiple records).
    def add_from_molecule_pool(name: str, *, endpoint_equal: bool, assay_type_equal: bool = True,
                               same_target: bool = False) -> bool:
        candidates = [(m, acts) for m, acts in by_molecule.items()
                      if len(acts) >= 2 and m not in ("", "None")]
        rng.shuffle(candidates)
        for m, acts in candidates[:400]:
            a = acts[0]
            for b in acts[1:]:
                if str(a["activity_id"]) == str(b["activity_id"]):
                    continue
                if same_target and str(a.get("target_chembl_id")) != str(b.get("target_chembl_id")):
                    continue
                if (str(a.get("assay_type")) == str(b.get("assay_type"))) != assay_type_equal:
                    continue
                if endpoint_equal and str(a.get("standard_type")) != str(b.get("standard_type")):
                    continue
                if not endpoint_equal and str(a.get("standard_type")) == str(b.get("standard_type")):
                    continue
                add_pair(a, b, name)
                return True
        return False

    add_from_molecule_pool("same_target_same_assay_same_molecule", endpoint_equal=True, same_target=True)
    add_from_molecule_pool("same_molecule_diff_assay_type", endpoint_equal=True, assay_type_equal=False)
    add_from_molecule_pool("same_molecule_diff_endpoint", endpoint_equal=False)

    # Specific pair categories over target pools.
    try_category("same_target_same_assay_diff_molecule",
                 same_molecule=False, assay_type_equal=True, endpoint_equal=True)
    try_category("same_target_diff_assay_type",
                 same_molecule=False, assay_type_equal=False, endpoint_equal=True)
    try_category("same_target_diff_endpoint",
                 same_molecule=False, assay_type_equal=True, endpoint_equal=False)
    try_category("different_molecules_identical_context",
                 same_molecule=False, assay_type_equal=True, endpoint_equal=True)

    # Different-target categories.
    target_list = list(by_target.items())
    rng.shuffle(target_list)
    for i in range(min(20, len(target_list) - 1)):
        t1, acts1 = target_list[i]
        t2, acts2 = target_list[i + 1]
        a = acts1[0]
        b = acts2[0]
        if str(a["activity_id"]) not in used_ids and str(b["activity_id"]) not in used_ids:
            add_pair(a, b, "different_target")
            break
    # Censored pair: same target, at least one non-exact relation.
    for t, acts in same_target_groups:
        cens = [a for a in acts if str(a.get("standard_relation")) not in ("=", "None")]
        exact = [a for a in acts if str(a.get("standard_relation")) == "="]
        if cens and exact:
            add_pair(exact[0], cens[0], "censored_value_pair")
            break

    # Missing metadata pair: use two real records whose descriptions are very short.
    short = [a for a in records if len(str(a.get("assay_description") or "")) <= 40]
    if len(short) >= 2:
        add_pair(short[0], short[1], "missing_metadata_pair")
    # Non-standard terminology pair.
    nonstd = [a for a in records if "PUBCHEM_BIOASSAY" in str(a.get("assay_description") or "")]
    if len(nonstd) >= 2:
        add_pair(nonstd[0], nonstd[1], "non_standard_terminology_pair")
    return pairs


def _build_record(activity: dict[str, Any], candidate_rows: dict[str, dict[str, Any]],
                  families: dict[str, str], resolutions: dict[str, dict[str, Any]] | None = None):
    resolution = None
    if resolutions:
        mid = str(activity.get("molecule_chembl_id") or "")
        res = resolutions.get(mid)
        if res is not None:
            state = str(res.get("resolver_state") or "")
            if state:
                resolution = {
                    "state": state,
                    "exact_molecule_ids": list(res.get("exact_candidate_ids") or []),
                    "related_candidates": [
                        {
                            "candidate_id": c.get("candidate_id"),
                            "state": c.get("state"),
                            "observations": c.get("observations") or [],
                            "reason": c.get("reason") or "",
                        }
                        for c in (res.get("related_candidates") or [])
                    ],
                    "source_structure_variants": [],
                    "source_parent_variants": [],
                }
    return build_contract_record(
        activity, candidate_row=candidate_rows.get(str(activity["activity_id"])),
        target_id=activity.get("target_chembl_id"),
        target_family=families.get(str(activity.get("target_chembl_id"))),
        identity_resolution=resolution,
    )


def _review_questions(decision) -> list[str]:
    q: list[str] = []
    if decision.assay_context_state.startswith("CONTEXT_INSUFFICIENT") or decision.assay_context_state.startswith("CONTEXT_CONDITIONAL"):
        q.append("Is the missing/differing assay-context dimension actually material to the intended use?")
    if decision.molecular_identity_state in ("IDENTITY_SAME_SOURCE_RECORD_ONLY", "IDENTITY_RELATED_ONLY",
                                             "IDENTITY_UNRESOLVED", "IDENTITY_REQUIRES_REVIEW"):
        q.append("Does the intended use permit this non-exact identity relationship?")
    if decision.measurement_compatibility_state != "COMPATIBLE":
        q.append("Are the differing measurement semantics compatible for this use, and how should censoring be handled?")
    if decision.admissibility_state in ("ADMISSIBLE_FOR_SCOPE", "CONDITIONALLY_ADMISSIBLE_FOR_SCOPE"):
        q.append("Would a domain expert accept this pair as admissible for the stated use?")
    return q


def _write_pa2_queue(out: Path, pa2_path: Path) -> dict[str, Any]:
    records = json.loads(pa2_path.read_text(encoding="utf-8"))
    items = build_queue_items(records)
    queued_ids = {item.activity_id for item in items}
    index_doc = {
        "version": "npn-pa2-adjudication-1.0.0",
        "total_records": len(records),
        "review_status": "NOT_EXPERT_REVIEWED",
        "records": [
            {
                "activity_id": str(rec.get("activity_id")),
                "disposition": rec.get("disposition"),
                "priority": rec.get("priority"),
                "in_review_queue": str(rec.get("activity_id")) in queued_ids,
                "source_file": rec.get("source_file"),
                "raw_source_sha256": rec.get("raw_source_sha256"),
                "review_status": "NOT_EXPERT_REVIEWED",
            }
            for rec in records
        ],
        "note": (
            "Full 1,195-record review index. Priority queue prioritizes P1-P5 (all) and "
            "deterministic samples of P6/P7; every record remains traceable and unreviewed."
        ),
    }
    index_sha = _write_json(out / "pa2_adjudication_index.json", index_doc)
    queue_doc = {
        "version": "npn-pa2-adjudication-1.0.0",
        "source_review_version": "npn-pa2-review-1.0.0",
        "total_source_records": len(records),
        "queue_size": len(items),
        "items": [item.model_dump(mode="json") for item in items],
        "note": (
            "Prioritized review queue. No item has been expert reviewed; reviewer fields are "
            "empty and must be filled by a human reviewer."
        ),
    }
    qsha = _write_json(out / "pa2_adjudication_queue.json", queue_doc)
    manifest = build_manifest(items=items, total_records=len(records), queue_path="pa2_adjudication_queue.json")
    # Manifest hash must match the exact queue document bytes written.
    manifest = manifest.model_copy(update={"queue_sha256": qsha})
    _write_json(out / "pa2_adjudication_manifest.json", manifest.model_dump(mode="json"))
    return {
        "queue_size": len(items),
        "manifest": manifest.model_dump(mode="json"),
        "queue_document_sha256": qsha,
        "index_sha256": index_sha,
        "index_activity_ids": len(index_doc["records"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    ap.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    ap.add_argument("--pa2", type=Path, default=DEFAULT_PA2)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sample-size", type=int, default=240)
    ap.add_argument("--resolutions-jsonl", type=Path, default=None)
    args = ap.parse_args()
    out: Path = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output dir: {out}")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    families = _load_target_families(args.targets)
    files = sorted(args.cache.glob("*.json"))
    frame = pd.read_parquet(args.candidate)
    candidate_rows = {str(row["activity_id"]): row for row in frame.to_dict("records")}
    del frame

    # Blind extraction sample: across cache files, stratified by description.
    activities: list[dict[str, Any]] = []
    for path in files[:20]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        activities.extend(payload.get("activities") or [])
        if len(activities) >= 6000:
            break
    items, sample_manifest = build_blind_sample(activities, target_total=args.sample_size)
    # Freeze blind items to JSON (no extraction output).
    sample_doc = {
        "annotation_protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
        "annotation_guidelines_version": ANNOTATION_GUIDELINES_VERSION,
        "sampling_seed": DEFAULT_SAMPLE_SEED,
        "sampled_from_records": len(activities),
        "sample_size": len(items),
        "items": [
            {
                "annotation_item_id": item.annotation_item_id,
                "activity_id": item.activity_id,
                "source_field": item.source_field,
                "original_text": item.original_text,
                "stratum": item.stratum,
                "sample_record_sha256": label_sha256(item),
                "annotation_status": item.annotation_status.value,
            }
            for item in items
        ],
        "annotation_schema": {
            "per_item_fields": [
                "annotator_id", "annotation_version", "source_field", "original_text",
                "annotated_fields", "rationale", "review_status", "adjudication_status",
            ],
            "per_field_entry": ["field_name", "value", "source_span", "confidence", "note"],
            "allowed_field_names": list(ANNOTATION_FIELDS),
            "instructions": (
                "Read only the original text. Do not inspect the extractor. Mark only fields "
                "explicitly supported by the text; record source_span as character offsets; "
                "leave unsupported fields absent; do not infer conditions; do not mark CURATED."
            ),
        },
        "note": "Blind sample: no extraction values or rule output are included. Items are pending independent annotation.",
    }
    _write_json(out / "assay_extraction_blind_sample.json", sample_doc)
    sample_sha = _sha256(out / "assay_extraction_blind_sample.json")

    # Extract on the same activities for later comparison; no labels are generated here.
    extraction_records = [
        build_extraction_record(activity, source_file="cache").model_dump(mode="json")
        for activity in activities
    ]
    extraction_summary = evaluate_expression(items=items, extraction_records=extraction_records)
    extraction_doc = {
        **extraction_summary.model_dump(mode="json"),
        "blind_sample_file": "assay_extraction_blind_sample.json",
        "blind_sample_sha256": sample_sha,
        "annotation_status": "PENDING_INDEPENDENT_ANNOTATION",
        "review_queue": "empty until human annotators submit labels",
        "note": (
            "Independent annotation has not been performed. Metrics are INSUFFICIENT_VALIDATION_DATA. "
            "Coverage numbers from Phase 3.9.4 are not accuracy. No RULE_DERIVED field is promoted."
        ),
    }
    _write_json(out / "assay_extraction_validation.json", extraction_doc)

    # pA2 queue.
    pa2_summary = _write_pa2_queue(out, args.pa2)

    # Comparability real-data pairs (v2 axes; v1 preserved per decision). Layered identity
    # states from the full-population resolver are injected when available.
    resolutions: dict[str, dict[str, Any]] = {}
    resolution_jsonl = ROOT / "data/experiments/phase_3_9_5/identity_full/identity_resolution_records.jsonl"
    if args.resolutions_jsonl and args.resolutions_jsonl.exists():
        resolution_jsonl = args.resolutions_jsonl
    if resolution_jsonl.exists():
        with resolution_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                resolutions[str(rec.get("molecule_id"))] = rec
    benchmark_cache_files = files[:12]
    pairs = _build_benchmark_pairs(cache_files=benchmark_cache_files, candidate_rows=candidate_rows,
                                   families=families, resolutions=resolutions)
    benchmark_doc = {
        "version": "npn-comparability-benchmark-v2",
        "decision_rule_version": "npn-comparability-v2.0.0",
        "v1_rule_version": "npn-assay-comparability-1.0.0",
        "source_records_pool": 40000,
        "source_cache_files_scanned": len(benchmark_cache_files),
        "identity_resolution_records_injected": len(resolutions),
        "pair_count": len(pairs),
        "pairs": pairs,
        "state_counts": {
            "assay_context": dict(sorted(Counter(p["assay_context_state"] for p in pairs).items())),
            "molecular_identity": dict(sorted(Counter(p["molecular_identity_state"] for p in pairs).items())),
            "measurement": dict(sorted(Counter(p["measurement_compatibility_state"] for p in pairs).items())),
            "admissibility": dict(sorted(Counter(p["admissibility_state"] for p in pairs).items())),
            "v1_state": dict(sorted(Counter(str(p.get("v1_state")) for p in pairs).items())),
        },
        "label_status": "RULE_BASED_PROVISIONAL",
        "independent_review_count": 0,
        "false_comparable_risk_note": (
            "No independent ground truth exists for these pairs. Rule-based v2 v1-comparison "
            "cases are provisional; a separate human pairwise review queue must label per-axis "
            "decisions before any precision/recall is claimed."
        ),
        "review_queue_file": "comparability_v2_review_queue.json",
    }
    _write_json(out / "comparability_benchmark_v2.json", benchmark_doc)
    # Human review queue: every pair, with per-axis questions and empty decision fields.
    queue_items = [
        {
            "pair_id": p["pair_id"],
            "case_category": p["case_category"],
            "analysis_use": p["analysis_use"],
            "left_activity_id": p["left_activity_id"],
            "right_activity_id": p["right_activity_id"],
            "left_description": p.get("left_description"),
            "right_description": p.get("right_description"),
            "rule_decision_assay_context": p["assay_context_state"],
            "rule_decision_molecular_identity": p["molecular_identity_state"],
            "rule_decision_measurement": p["measurement_compatibility_state"],
            "rule_decision_admissibility": p["admissibility_state"],
            "review_questions": p.get("review_questions", []),
            "reviewer_id": None,
            "review_date": None,
            "human_assay_context_label": None,
            "human_identity_label": None,
            "human_measurement_label": None,
            "human_admissibility_label": None,
            "rationale": None,
            "review_status": "PENDING_INDEPENDENT_REVIEW",
        }
        for p in pairs
    ]
    _write_json(out / "comparability_v2_review_queue.json", {
        "version": "npn-comparability-review-queue-1.0.0",
        "pair_count": len(queue_items),
        "label_status": "PENDING_INDEPENDENT_REVIEW",
        "items": queue_items,
    })

    # Adversarial cases from the test file (importing test helpers is avoided; the test suite
    # runs them directly). Store a manifest summary linking to the test names.
    adversarial = {
        "version": "npn-comparability-v2-adversarial-1.0.0",
        "test_file": "services/np-core/tests/test_phase_3_9_5_validation.py",
        "case_count": 20,
        "cases": [
            "same_context_same_molecule", "same_context_enantiomers", "same_context_diastereomers",
            "same_context_salt_parent", "same_context_different_isotopes", "same_context_unresolved_identity",
            "different_context_same_molecule", "different_species_same_target", "same_target_different_constructs",
            "same_endpoint_incompatible_system", "comparable_context_censored_measurement",
            "comparable_context_source_conflict", "related_molecule_not_exact", "missing_identity_not_admissible",
            "context_comparable_different_compounds_not_admissible", "source_id_only_not_admissible_for_combination",
            "endpoint_mismatch_measurement_incompatible", "missing_measurement_insufficient",
            "v1_result_preserved", "provisional_identity_flag_blocks_compatibility",
        ],
        "expected_outcomes_are_policy_expectations_not_rule_derived": True,
        "note": "Adversarial cases run as part of test_phase_3_9_5_validation.py.",
    }
    _write_json(out / "comparability_v2_adversarial.json", adversarial)

    manifest = {
        "validation_version": "npn-evidence-validation-1.0.0",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - t0, 2),
        "inputs": {
            "cache_files_scanned": len(files[:12]),
            "candidate_sha256": _sha256(args.candidate),
            "pa2_source_sha256": _sha256(args.pa2),
        },
        "outputs": {
            "assay_extraction_blind_sample.json": _sha256(out / "assay_extraction_blind_sample.json"),
            "assay_extraction_validation.json": _sha256(out / "assay_extraction_validation.json"),
            "comparability_benchmark_v2.json": _sha256(out / "comparability_benchmark_v2.json"),
            "comparability_v2_review_queue.json": _sha256(out / "comparability_v2_review_queue.json"),
            "pa2_adjudication_queue.json": _sha256(out / "pa2_adjudication_queue.json"),
            "pa2_adjudication_manifest.json": _sha256(out / "pa2_adjudication_manifest.json"),
            "pa2_adjudication_index.json": _sha256(out / "pa2_adjudication_index.json"),
        },
        "counts": {
            "blind_sample_items": len(items),
            "comparability_pairs": len(pairs),
            "pa2_queue_items": pa2_summary["queue_size"],
        },
        "status": "DERIVED_VALIDATION_INFRASTRUCTURE_METHODS_NOT_INDEPENDENT_LABELS_ABSENT",
        "limitations": [
            "No independent human annotation/labels were produced; extraction metrics are INSUFFICIENT_VALIDATION_DATA.",
            "pA2 queue is not expert reviewed; all records NOT_EXPERT_REVIEWED.",
            "Comparability pairs are rule-based provisional labels; no independent pairwise review exists.",
            "No frozen artifact modified; no model trained; no training qualification granted.",
        ],
    }
    _write_json(out / "validation_manifest.json", manifest)
    print(json.dumps({
        "runtime_seconds": manifest["runtime_seconds"],
        "blind_sample_items": len(items),
        "comparability_pairs": len(pairs),
        "pa2_queue_items": pa2_summary["queue_size"],
        "extraction_status": extraction_summary.overall_validation_status,
        "pair_states": benchmark_doc["state_counts"],
        "manifest": "validation_manifest.json",
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

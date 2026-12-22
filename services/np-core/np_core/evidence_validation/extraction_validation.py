"""Independent assay-extraction validation infrastructure.

This module creates a *blind* annotation sample from the frozen source cache and evaluates a
rule extractor only against labels supplied independently by a human annotator. It never
generates labels from the extraction rules, never labels any item automatically, and never
reports accuracy when independent labels are absent (status ``INSUFFICIENT_VALIDATION_DATA``).

Annotation protocol (v1.0.0):
1. Sampling: deterministic seed; strata by description characteristics (explicit,
   multi-attribute, ambiguous, conflicting, missing, non-standard, species/construct, binding,
   functional, enzyme, transporter, cell-based, adversarial).
2. Freeze the sample list before annotation; annotators see ONLY activity ID, source field and
   the original raw description -- never the rule extraction output.
3. Independent annotation with per-field original span and rationale.
4. Disagreement -> adjudication queue; only adjudicated labels count as AGREE/ADJUDICATED.
5. Compare labels with extractor only after labels are frozen.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Any

from .models import (
    BlindAnnotationItem,
    EXTRACTION_VALIDATION_VERSION,
    ExtractionValidationSummary,
    FieldMetric,
    LabelStatus,
)

ANNOTATION_PROTOCOL_VERSION: str = "npn-assay-annotation-protocol-1.0.0"
ANNOTATION_SCHEMA_VERSION: str = "npn-assay-annotation-schema-1.0.0"
ANNOTATION_GUIDELINES_VERSION: str = "npn-assay-annotation-guidelines-1.0.0"
DEFAULT_SAMPLE_SEED: int = 20261222

#: Fields the annotation asks about. Values are free text; spans optional when the field is
#: conceptually present without a single phrase (e.g. assay_type from the explicit source field).
ANNOTATION_FIELDS: tuple[str, ...] = (
    "assay_type",
    "species",
    "cell_line",
    "biological_system",
    "expression_system",
    "receptor_construct",
    "assay_format",
    "readout",
    "substrate_or_ligand",
    "temperature_c",
    "ph",
    "incubation",
)

_STRATA_PATTERNS: tuple[tuple[str, str], ...] = (
    ("explicit_unambiguous", r"\b(?:human|rat)\b.*\b(?:recombinant|transfected)\b.*\b(?:radioligand|binding|inhibition|agonist|antagonist)\b"),
    ("multi_attribute", r"\b(?:expressed|transfected|recombinant)\b.*\b(?:assessed|measured)\b.*\b(?:after|incubated)\b"),
    ("ambiguous_vocabulary", r"\b(?:unknown|putative|presumed|or\s+\w+)\b"),
    ("missing_metadata", r"^[\w\s\-]{0,40}$"),
    ("non_standard_terminology", r"\b(?:acea|aquare|screen|probe|assay\s+set|class\s+of\s+assay)\b"),
    ("species_variation", r"\b(?:guinea[\s-]?pig|bovine|porcine|rabbit|monkey|mouse|rat)\b"),
    ("construct_or_isoform", r"\b(?:isoform|mutant|wild[\s-]?type|chimeric|truncated|tagged|splice)\b"),
    ("binding", r"\b(?:radioligand|displacement|filter\s+binding|binding\s+affinity|spa)\b"),
    ("functional", r"\b(?:agonist|antagonist|camp|calcium|arrestin|gtp|contraction|electrophys)\b"),
    ("enzyme", r"\b(?:enzyme|kinase|phosphatase|protease|transferase|inhibitor)\b"),
    ("transporter", r"\b(?:transporter|uptake|reuptake|solute\s+carrier)\b"),
    ("cell_based", r"\b(?:cells?|cell\s+line|cho|hek|hela|cos)\b"),
    ("adversarial_descriptive", r"\b(?:no\s+effect|not\s+determined|contaminated|mixture|unclear)\b"),
)
_MISSING_RE = re.compile(r"^[\w\s\-]{0,40}$", re.IGNORECASE)
_COMPILED = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in _STRATA_PATTERNS if name != "missing_metadata"]
_FALLBACK_STRATUM = "other"


def stratum_for(description: str | None) -> str:
    """Deterministic stratum for one description; the first matching rule wins."""
    text = (description or "").strip()
    if not text:
        return "missing_metadata"
    for name, pattern in _COMPILED:
        if pattern.search(text):
            return name
    if len(text) <= 40 and not re.search(r"[.;]", text):
        # A very short fragment with no recognized attribute marker.
        return "missing_metadata"
    return _FALLBACK_STRATUM


def build_blind_sample(
    activities: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SAMPLE_SEED,
    target_total: int = 240,
) -> tuple[list[BlindAnnotationItem], list[dict[str, Any]]]:
    """Deterministic stratified sample; returns blind items plus the frozen sampling manifest.

    The sampling is a pure function of the activity list, seed and the declared strata. Items
    carry only source-visible fields (no extraction values, no rule output).
    """
    import random

    buckets: dict[str, list[dict[str, Any]]] = {}
    for activity in activities:
        desc = activity.get("assay_description")
        stratum = stratum_for(desc if isinstance(desc, str) else None)
        buckets.setdefault(stratum, []).append(activity)
    strata = sorted(buckets)
    rng = random.Random(seed)
    per_stratum = max(1, target_total // max(1, len(strata)))
    selected: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[str] = set()
    for stratum in strata:
        pool = sorted(buckets[stratum], key=lambda a: str(a.get("activity_id")))
        take = min(per_stratum, len(pool))
        picks = rng.sample(pool, take) if take < len(pool) else list(pool)
        for activity in sorted(picks, key=lambda a: str(a.get("activity_id"))):
            selected.append((stratum, activity))
            used_ids.add(str(activity.get("activity_id")))
    # Fill up to the target total deterministically from remaining records (small samples).
    if len(selected) < min(target_total, len(activities)):
        remainder = [
            (stratum_for(a.get("assay_description") if isinstance(a.get("assay_description"), str) else None), a)
            for a in activities
            if str(a.get("activity_id")) not in used_ids
        ]
        remainder.sort(key=lambda pair: str(pair[1].get("activity_id")))
        for pair in remainder:
            if len(selected) >= min(target_total, len(activities)):
                break
            selected.append(pair)
    selected.sort(key=lambda pair: str(pair[1].get("activity_id")))
    items: list[BlindAnnotationItem] = []
    manifest: list[dict[str, Any]] = []
    for idx, (stratum, activity) in enumerate(selected, start=1):
        aid = str(activity.get("activity_id"))
        desc = activity.get("assay_description")
        text = desc if isinstance(desc, str) else ""
        item = BlindAnnotationItem(
            annotation_item_id=f"ae:{seed}:{idx:04d}",
            activity_id=aid,
            source_field="assay_description",
            original_text=text,
            stratum=stratum,
        )
        items.append(item)
        manifest.append({
            "annotation_item_id": item.annotation_item_id,
            "activity_id": aid,
            "stratum": stratum,
            "source_field": "assay_description",
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    return items, manifest


def label_sha256(item: BlindAnnotationItem) -> str:
    payload = {
        "annotation_item_id": item.annotation_item_id,
        "activity_id": item.activity_id,
        "stratum": item.stratum,
        "source_field": item.source_field,
        "original_text": item.original_text,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _span_matches(extracted_span: dict[str, int] | None, annotated_text: str | None) -> bool:
    if not annotated_text or extracted_span is None:
        return False
    return bool(annotated_text.strip())


def _extraction_index(records: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Index extractor output by activity_id -> field -> list of extracted fields."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in records:
        aid = str(rec.get("activity_id"))
        by_field: dict[str, list[dict[str, Any]]] = {}
        for field in rec.get("fields") or []:
            if isinstance(field, dict):
                by_field.setdefault(str(field.get("field_name")), []).append(field)
        out[aid] = by_field
    return out


def evaluate_expression(
    *,
    items: list[BlindAnnotationItem],
    extraction_records: list[dict[str, Any]],
) -> ExtractionValidationSummary:
    """Field-level evaluation. Computes metrics ONLY where independent annotations exist.

    If no item has gone beyond ``PENDING_INDEPENDENT_ANNOTATION``, all fields are reported as
    ``INSUFFICIENT_VALIDATION_DATA`` and no accuracy number is fabricated. An item counts as
    independently annotated only with status ``INDEPENDENTLY_ANNOTATED`` or ``ADJUDICATED``.
    """
    statuses = Counter(item.annotation_status.value for item in items)
    annotated = [
        item for item in items
        if item.annotation_status in (LabelStatus.INDEPENDENTLY_ANNOTATED, LabelStatus.ADJUDICATED)
    ]
    extract_index = _extraction_index(extraction_records)
    metrics: list[FieldMetric] = []
    if not annotated:
        for field in ANNOTATION_FIELDS:
            metrics.append(FieldMetric(
                field=field, true_positive=0, false_positive=0, false_negative=0,
                exact_span_correct=0, exact_span_total=0,
                validation_status="INSUFFICIENT_VALIDATION_DATA", n_records=0,
            ))
        return ExtractionValidationSummary(
            annotation_protocol_version=ANNOTATION_PROTOCOL_VERSION,
            extraction_rule_version="npn-assay-extraction-1.0.0",
            sample_size=len(items),
            sample_seed=DEFAULT_SAMPLE_SEED,
            label_status_counts=dict(sorted(statuses.items())),
            metrics=metrics,
            overall_validation_status="PENDING_INDEPENDENT_ANNOTATION",
            note=(
                "No independent human annotations exist yet. No accuracy, precision, recall, "
                "false-extraction or abstention metric is computed from rule output itself."
            ),
        )
    # Independent labels exist: compare per field. Each annotated field entry must have
    # field_name and value (and optional source_span). Extraction presence is field-based.
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    span_ok: Counter[str] = Counter()
    span_total: Counter[str] = Counter()
    for item in annotated:
        ext = extract_index.get(item.activity_id, {})
        annotated_by_field: dict[str, list[dict[str, Any]]] = {}
        for entry in item.annotated_fields:
            annotated_by_field.setdefault(str(entry.get("field_name")), []).append(entry)
        for field in ANNOTATION_FIELDS:
            truth_values = {
                str(entry.get("value")).strip().casefold()
                for entry in annotated_by_field.get(field, [])
                if entry.get("value") is not None
            }
            pred_values = {
                str(f.get("value")).strip().casefold()
                for f in ext.get(field, [])
                if f.get("value") is not None
            }
            matched = truth_values & pred_values
            tp[field] += len(matched)
            fp[field] += len(pred_values - truth_values)
            fn[field] += len(truth_values - pred_values)
            if truth_values:
                for entry in annotated_by_field.get(field, []):
                    span = entry.get("source_span")
                    if isinstance(span, dict):
                        span_total[field] += 1
                        ek = [f for f in ext.get(field, []) if f.get("value") is not None]
                        if any(f.get("source_span") == span for f in ek):
                            span_ok[field] += 1
    for field in ANNOTATION_FIELDS:
        p = tp[field] / (tp[field] + fp[field]) if (tp[field] + fp[field]) else None
        r = tp[field] / (tp[field] + fn[field]) if (tp[field] + fn[field]) else None
        f1 = (2 * p * r / (p + r)) if (p and r) else (0.0 if p is not None or r is not None else None)
        has_data = (tp[field] + fp[field] + fn[field]) > 0
        metrics.append(FieldMetric(
            field=field, true_positive=tp[field], false_positive=fp[field], false_negative=fn[field],
            precision=p, recall=r, f1=f1,
            exact_span_correct=span_ok[field], exact_span_total=span_total[field],
            exact_span_accuracy=(span_ok[field] / span_total[field]) if span_total[field] else None,
            validation_status=(
                "COMPUTED_FROM_INDEPENDENT_LABELS" if has_data else "INSUFFICIENT_VALIDATION_DATA"
            ),
            n_records=len({item.activity_id for item in annotated}),
        ))
    total_fp = sum(fp.values())
    total_pred = sum(tp.values()) + total_fp
    return ExtractionValidationSummary(
        annotation_protocol_version=ANNOTATION_PROTOCOL_VERSION,
        extraction_rule_version="npn-assay-extraction-1.0.0",
        sample_size=len(items),
        sample_seed=DEFAULT_SAMPLE_SEED,
        label_status_counts=dict(sorted(statuses.items())),
        metrics=metrics,
        overall_validation_status="COMPUTED_FROM_INDEPENDENT_LABELS",
        false_extraction_rate=(total_fp / total_pred) if total_pred else None,
        note=(
            "Metrics computed only from independently annotated items; sampled stratum weights "
            "are not population proportions. No records are promoted to CURATED."
        ),
    )


__all__ = [
    "ANNOTATION_PROTOCOL_VERSION",
    "ANNOTATION_SCHEMA_VERSION",
    "ANNOTATION_GUIDELINES_VERSION",
    "ANNOTATION_FIELDS",
    "DEFAULT_SAMPLE_SEED",
    "stratum_for",
    "build_blind_sample",
    "label_sha256",
    "evaluate_expression",
]

"""pA2 expert adjudication queue preparation (Phase 3.9.5, Workstream D).

Reads the frozen Phase 3.9.4 pA2 review dataset (1,195 records) and builds a prioritized
expert-review queue with specific adjudication questions, a recommended response schema and
scientific reference keys. It never marks any record expert-reviewed and never converts pA2 to
a concentration or pKi/pIC50.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .models import (
    PA2_ADJUDICATION_VERSION,
    PA2AdjudicationManifest,
    PA2ReviewQueueItem,
)

#: Priority groups (1 = highest). Each disposition maps to a priority.
PRIORITY_BY_DISPOSITION: dict[str, int] = {
    "PARSER_QUARANTINED_REQUIRES_REVIEW": 1,
    "CONTEXT_DESCRIPTION_CONFLICT": 2,
    "SOURCE_VALIDITY_FLAGGED": 3,
    "REQUIRES_HUMAN_REVIEW": 4,
    "NON_EXACT_RELATION_REQUIRES_REVIEW": 5,
    "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED": 6,
    "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED": 7,
}

#: Question per priority group. Human reviewers answer; the system never auto-answers.
QUESTION_BY_DISPOSITION: dict[str, str] = {
    "PARSER_QUARANTINED_REQUIRES_REVIEW": (
        "The source relation is non-exact and the exponent/standard_value failed consistency "
        "checks. Is the reported pA2 semantically usable, and if so with which relation "
        "direction and bound on the pA2 (not a concentration)? Does the record belong in "
        "quarantine or in a reviewed subset?"
    ),
    "CONTEXT_DESCRIPTION_CONFLICT": (
        "The description reports agonist activity while the record type is pA2 (Schild "
        "antagonist potency). Is this a pA2 measurement in an antagonist context, a different "
        "operational potency descriptor, or a source annotation error?"
    ),
    "SOURCE_VALIDITY_FLAGGED": (
        "The source flags this value as outside a typical range (or has a validity comment). "
        "Is the pA2 value valid, an outlier to exclude, or a mislabeled measurement?"
    ),
    "REQUIRES_HUMAN_REVIEW": (
        "The description mentions pA2 but does not establish a Schild antagonist context "
        "(e.g. agonist-dose doubling or unspecified method). What is the measurement's "
        "scientific meaning and is a Schild-derived interpretation supported?"
    ),
    "NON_EXACT_RELATION_REQUIRES_REVIEW": (
        "The raw relation is '>' or '<'. On the negative-log pA2 scale, what is the correct "
        "interpretation of the bound direction, and is the record usable as censored pA2 "
        "without converting it to a concentration bound?"
    ),
    "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED": (
        "The record type is pA2 but the description has no Schild/Gaddum/antagonist wording. "
        "Is the source-reported pA2 supported by other source fields, or does it need to "
        "remain context-unconfirmed?"
    ),
    "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED": (
        "Context is consistent with a Schild antagonist pA2. Confirm whether the source "
        "measurement should be treated as pA2 and whether the description supports Schild "
        "assumptions (competitive antagonism, slope near unity, equilibrium)."
    ),
}

#: Scientific references keyed by question aspect. Keys are stable identifiers; full citations
#: are in the review package document.
REFERENCE_KEYS_BY_DISPOSITION: dict[str, list[str]] = {
    "PARSER_QUARANTINED_REQUIRES_REVIEW": [
        "SCHILD_1959_ARUNLAKSHANA", "PA2_DEFINITION_NEGLOG", "RELATION_BOUND_SEMANTICS"],
    "CONTEXT_DESCRIPTION_CONFLICT": [
        "SCHILD_1959_ARUNLAKSHANA", "AGONIST_OPERATIONAL_MODEL", "SOURCE_ANNOTATION_AUDIT"],
    "SOURCE_VALIDITY_FLAGGED": [
        "PA2_DEFINITION_NEGLOG", "PA2_TYPICAL_RANGE_REVIEW", "SOURCE_VALIDITY_COMMENT_POLICY"],
    "REQUIRES_HUMAN_REVIEW": [
        "SCHILD_1959_ARUNLAKSHANA", "PA2_DEFINITION_NEGLOG", "NON_SCHILD_PA2_LABELS"],
    "NON_EXACT_RELATION_REQUIRES_REVIEW": [
        "PA2_DEFINITION_NEGLOG", "RELATION_BOUND_SEMANTICS"],
    "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED": [
        "SCHILD_1959_ARUNLAKSHANA", "PA2_DEFINITION_NEGLOG"],
    "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED": [
        "SCHILD_1959_ARUNLAKSHANA", "PA2_DEFINITION_NEGLOG"],
}

RECOMMENDED_RESPONSE_SCHEMA: list[str] = [
    "reviewer_id",
    "review_date",
    "decision",
    "confidence",
    "rationale",
    "evidence_reviewed",
    "requires_source_correction",
    "outstanding_disagreement",
]

_PRIORITY_GROUP_BY_RANK = {
    1: "P1_parser_quarantined",
    2: "P2_description_conflict",
    3: "P3_source_validity_flagged",
    4: "P4_unspecified_context",
    5: "P5_non_exact_relation",
    6: "P6_context_not_supported",
    7: "P7_context_supported_verification_sample",
}


def select_review_queue(
    review_records: list[dict[str, Any]],
    *,
    supported_sample_size: int = 40,
    not_supported_sample_size: int = 40,
    non_exact_sample_size: int = 35,
    seed: int = 20261222,
) -> list[dict[str, Any]]:
    """Return prioritized queue items from the frozen review records.

    All P1-P5 records are included (high-risk population). For P6/P7 the review queue includes a
    deterministic representative sample (all non-exact included separately) so the expert can
    calibrate the automated disposition without reviewing everyone first.
    Representative sampling is deterministic by activity ID + seed; the original dataset still
    covers all 1,195 records in ``pa2_review_index.json``.
    """
    import random

    rng = random.Random(seed)
    included: list[tuple[int, int, dict[str, Any]]] = []
    p6: list[dict[str, Any]] = []
    p7: list[dict[str, Any]] = []
    for rec in review_records:
        disposition = str(rec.get("disposition"))
        priority = PRIORITY_BY_DISPOSITION.get(disposition)
        if priority is None:
            continue
        if disposition == "SOURCE_EXPLICIT_PA2_CONTEXT_NOT_SUPPORTED":
            p6.append(rec)
            continue
        if disposition == "SOURCE_EXPLICIT_PA2_CONTEXT_SUPPORTED":
            p7.append(rec)
            continue
        included.append((priority, int(rec.get("priority", 0)) if rec.get("priority") is not None else 0, rec))
    p6_sorted = sorted(p6, key=lambda r: str(r.get("activity_id")))
    p7_sorted = sorted(p7, key=lambda r: str(r.get("activity_id")))
    if supported_sample_size and p7_sorted:
        picks = rng.sample(p7_sorted, min(supported_sample_size, len(p7_sorted)))
        for rec in picks:
            included.append((7, 0, rec))
    if not_supported_sample_size and p6_sorted:
        picks = rng.sample(p6_sorted, min(not_supported_sample_size, len(p6_sorted)))
        for rec in picks:
            included.append((6, 0, rec))
    # Deterministic ordering: priority then activity_id.
    included.sort(key=lambda x: (x[0], str(x[2].get("activity_id"))))
    return [rec for _, _, rec in included]


def build_queue_items(review_records: list[dict[str, Any]]) -> list[PA2ReviewQueueItem]:
    queue = select_review_queue(review_records)
    items: list[PA2ReviewQueueItem] = []
    for rank, rec in enumerate(queue, start=1):
        disposition = str(rec.get("disposition"))
        priority = PRIORITY_BY_DISPOSITION.get(disposition, 4)
        items.append(PA2ReviewQueueItem(
            activity_id=str(rec.get("activity_id")),
            priority=priority,
            priority_group=_PRIORITY_GROUP_BY_RANK.get(priority, f"P{priority}"),
            current_disposition=disposition,
            source_file=str(rec.get("source_file") or ""),
            source_payload_sha256=str(rec.get("raw_source_sha256") or ""),
            raw_type=rec.get("raw_type"),
            raw_standard_type=rec.get("raw_standard_type"),
            raw_relation=rec.get("raw_relation"),
            raw_exponent_value=rec.get("raw_exponent_value"),
            raw_standard_value=rec.get("raw_standard_value"),
            raw_standard_units=rec.get("raw_standard_units"),
            assay_type=rec.get("assay_type"),
            assay_description=rec.get("assay_description"),
            data_validity_comment=rec.get("data_validity_comment"),
            activity_comment=rec.get("activity_comment"),
            adjudication_question=QUESTION_BY_DISPOSITION.get(disposition, "Review pA2 semantic meaning."),
            recommended_response_schema=list(RECOMMENDED_RESPONSE_SCHEMA),
            scientific_reference_keys=REFERENCE_KEYS_BY_DISPOSITION.get(disposition, []),
            review_status="NOT_EXPERT_REVIEWED",
        ))
    return items


def build_manifest(
    *,
    items: list[PA2ReviewQueueItem],
    total_records: int,
    queue_path: str,
) -> PA2AdjudicationManifest:
    queue_bytes = items and json.dumps(
        [item.model_dump(mode="json") for item in items],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    sha = hashlib.sha256(queue_bytes).hexdigest() if queue_bytes else hashlib.sha256(b"").hexdigest()
    counts: dict[str, int] = {}
    for item in items:
        counts[item.priority_group] = counts.get(item.priority_group, 0) + 1
    return PA2AdjudicationManifest(
        source_review_version="npn-pa2-review-1.0.0",
        total_records=total_records,
        priority_counts=dict(sorted(counts.items())),
        queue_file=queue_path,
        queue_sha256=sha,
        expert_reviewed_count=0,
        note=(
            "Queue is a review aid. All records remain NOT_EXPERT_REVIEWED; no expert sign-off "
            "was fabricated. P1-P5 records are all included; P6/P7 are deterministic samples."
        ),
    )


__all__ = [
    "PA2_ADJUDICATION_VERSION",
    "PRIORITY_BY_DISPOSITION",
    "QUESTION_BY_DISPOSITION",
    "REFERENCE_KEYS_BY_DISPOSITION",
    "select_review_queue",
    "build_queue_items",
    "build_manifest",
]

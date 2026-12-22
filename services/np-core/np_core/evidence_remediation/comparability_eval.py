"""Workstream D — real-data pairwise comparability evaluation (read-only).

Uses the Phase 3.9.3 contract's ``compare_records`` where records are complete, and provides a
supplementary molecule-identity guard because the v1 comparability rule does not distinguish
two different molecules when both records are ``SOURCE_MOLECULE_ID_ONLY``. It never changes the
contract rule version; the guard is a separate validation layer that flags the gap.
"""
from __future__ import annotations

from typing import Any

from ..evidence_contract import EvidenceRecord, compare_records
from ..evidence_contract.contract import ComparabilityState
from .models import ComparabilityDecision, COMPARABILITY_EVAL_VERSION


def molecule_identity_relation(left: EvidenceRecord, right: EvidenceRecord) -> tuple[str, str]:
    """Return (relation, reason) for the chemical identity dimension between two records.

    * EXACT_MATCH: both have exact identity and exact IDs equal.
    * EXACT_MISMATCH: both have exact identity and exact IDs differ -> NOT_COMPARABLE.
    * SOURCE_ID_MATCH: neither has exact identity, both have the same source molecule ID.
      This is *not* exact identity; the pair is RELATION_UNVERIFIED.
    * SOURCE_ID_MISMATCH: neither has exact identity, source molecule IDs differ. v1 cannot
      compare exact chemical identity here -> REQUIRES_REVIEW (not COMPARABLE).
    * UNKNOWN: at least one side lacks source molecule ID and exact identity.
    """
    lc = left.identity_references.chemical
    rc = right.identity_references.chemical
    left_exact = lc.status.value == "EXACT_STRUCTURE_IDENTITY"
    right_exact = rc.status.value == "EXACT_STRUCTURE_IDENTITY"
    if left_exact and right_exact:
        if sorted(lc.exact_molecule_ids) == sorted(rc.exact_molecule_ids) and lc.exact_molecule_ids:
            return "EXACT_MATCH", "both sides have exact structure identity with the same exact IDs"
        return "EXACT_MISMATCH", "both sides have exact identity but different exact molecule IDs"
    lm, rm = lc.source_molecule_id, rc.source_molecule_id
    if lm is None or rm is None:
        return "UNKNOWN", "source molecule ID is missing on at least one side"
    if lm == rm:
        return "SOURCE_ID_MATCH", (
            "same source molecule ID but neither side has an exact structure identity; "
            "identity is not exact"
        )
    return "SOURCE_ID_MISMATCH", (
        "different source molecule IDs and neither side has an exact structure identity; "
        "v1 comparability cannot verify chemical identity"
    )


def compare_with_identity_guard(
    left: EvidenceRecord,
    right: EvidenceRecord,
    *,
    pair_id: str,
    case_category: str,
) -> ComparabilityDecision:
    """Evaluate the v1 contract rule and apply the molecule-identity guard.

    The v1 rule result is preserved in the reasons; the final state is downgraded to
    NOT_COMPARABLE when exact identities differ. When chemical identity cannot be verified
    (source-ID-only records), the pair cannot be COMPARABLE and is downgraded to
    REQUIRES_REVIEW (rule gap) unless it was already NOT_COMPARABLE.
    """
    base = compare_records(left, right)
    relation, reason = molecule_identity_relation(left, right)
    state = base.state
    base_reasons = list(base.reasons)
    reasons = list(base.reasons)
    dimensions = [d.model_dump(mode="json") for d in base.dimensions]
    if relation == "EXACT_MISMATCH":
        if state != ComparabilityState.NOT_COMPARABLE:
            state = ComparabilityState.NOT_COMPARABLE
        reasons = [f"molecule_identity: {reason}"] + reasons
    elif relation != "EXACT_MATCH" and state == ComparabilityState.COMPARABLE:
        # v1 does not have a molecule-identity dimension; a source ID match is not exact identity.
        state = ComparabilityState.REQUIRES_REVIEW
        reasons = [f"molecule_identity_guard: {reason}"] + reasons
    elif relation in ("SOURCE_ID_MISMATCH", "UNKNOWN") and state == ComparabilityState.CONDITIONALLY_COMPARABLE:
        state = ComparabilityState.REQUIRES_REVIEW
        reasons = [f"molecule_identity_guard: {reason}"] + reasons
    else:
        # Even when another dimension already forces INSUFFICIENT_INFORMATION or
        # NOT_COMPARABLE, keep the chemical-identity limitation in the rationale: source-ID-only
        # chemical identity cannot be verified as exact. Do not change the derived state here.
        reasons.append(f"molecule_identity_guard: {reason}")
    dimensions.append({
        "dimension": "molecule_identity_guard",
        "left_value": left.identity_references.chemical.source_molecule_id,
        "right_value": right.identity_references.chemical.source_molecule_id,
        "relation": "UNKNOWN" if relation == "UNKNOWN" else ("MATCH" if relation in ("EXACT_MATCH", "SOURCE_ID_MATCH") else "MISMATCH"),
        "criticality": "CRITICAL",
        "effect": "NONE" if relation == "EXACT_MATCH" else ("NOT_COMPARABLE" if relation == "EXACT_MISMATCH" else "REVIEW"),
        "reason": reason,
    })
    return ComparabilityDecision(
        pair_id=pair_id,
        left_activity_id=left.parsed_observation.activity_id,
        right_activity_id=right.parsed_observation.activity_id,
        case_category=case_category,
        state=state.value,
        rule_version=base.rule_version,
        reasons=reasons,
        base_contract_state=base.state.value,
        base_contract_reasons=base_reasons,
        dimensions=dimensions,
        knowledge_status="RULE_BASED",
    )


__all__ = [
    "COMPARABILITY_EVAL_VERSION",
    "molecule_identity_relation",
    "compare_with_identity_guard",
]

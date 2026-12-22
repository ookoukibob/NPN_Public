"""Comparability v2 — three independent axes plus use-scoped admissibility.

This module does not change Evidence Contract v1 comparability (rule version
``npn-assay-comparability-1.0.0``). It reads two v1 ``EvidenceRecord`` objects and computes:

1. **Assay context comparability** — target, assay modality, system/construct and conditions;
   no chemical-identity claim.
2. **Molecular identity compatibility** — exact/same-source-record/related/unresolved/mismatch
   using the existing resolver state and exact IDs; related is never exact.
3. **Measurement compatibility** — endpoint/class/unit/scale/qualifier compatibility.
4. **Provenance compatibility** — unresolved conflicts and review flags.
5. **Evidence pair admissibility** — use-scoped conclusion combining the above. It never grants
   training eligibility and never replaces the assay comparability judgment.

Rule version: ``npn-comparability-v2.0.0``. Historical v1 result is preserved in the decision
under ``v1_state`` / ``v1_reasons``.
"""
from __future__ import annotations

from typing import Any

from ..evidence_contract import EvidenceRecord, compare_records
from ..evidence_contract.contract import (
    ComparabilityState,
    MeasurementEndpoint,
    NormalizationStatus,
    QualifierValue,
)
from .models import (
    AnalysisUse,
    AxisAssessment,
    AxisDimension,
    ComparabilityV2Decision,
    COMPARABILITY_V2_RULE_VERSION,
    ContextComparabilityState,
    IdentityCompatibilityState,
    PairAdmissibilityState,
)

_CONTEXT_DIMENSIONS: tuple[tuple[str, bool], ...] = (
    ("species", True),
    ("biological_system", True),
    ("receptor_construct", True),
    ("assay_format", False),
    ("technique", False),
    ("readout", False),
    ("substrate_or_ligand", False),
    ("temperature_c", False),
    ("ph", False),
    ("incubation", False),
)

_REVIEW_IDENTITY_FLAGS = (
    "B13_TAUTOMER_POLICY_PROVISIONAL",
    "B14_ISOTOPE_POLICY_PROVISIONAL",
    "B18_MIXTURE_POLICY_G08_PROVISIONAL",
)

_RELATED_RESOLUTION_STATES = {
    "PARENT_OR_SALT_RELATION",
    "PROTONATION_DIFFERENCE",
    "TAUTOMER_DIFFERENCE",
    "STEREOISOMER_DIFFERENCE",
    "STEREO_UNSPECIFIED_MATCH",
    "CONSTITUTION_ONLY_MATCH",
}


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text.casefold() if text else None
    return value


def _dim(
    name: str, left: Any, right: Any, *, critical: bool
) -> AxisDimension:
    a, b = _norm(left), _norm(right)
    if a is None or b is None:
        side = "both sides" if a is None and b is None else ("left side" if a is None else "right side")
        return AxisDimension(
            dimension=name, left_value=left, right_value=right, relation="UNKNOWN",
            critical=critical, effect="INSUFFICIENT",
            reason=f"required dimension is unknown on the {side}",
        )
    if a == b:
        return AxisDimension(
            dimension=name, left_value=left, right_value=right, relation="MATCH",
            critical=critical, effect="NONE",
            reason="values match after case/whitespace normalisation",
        )
    effect = "INCOMPATIBLE" if critical else "CONDITIONAL"
    return AxisDimension(
        dimension=name, left_value=left, right_value=right, relation="MISMATCH",
        critical=critical, effect=effect,
        reason=f"values differ ({left!r} vs {right!r})",
    )


def _combine(
    dims: list[AxisDimension],
    *,
    rule_version: str,
    review_reasons: list[str] | None = None,
    missing: list[str] | None = None,
) -> AxisAssessment:
    effects = {d.effect for d in dims}
    reasons = [f"{d.dimension}: {d.reason}" for d in dims if d.effect != "NONE"]
    missing_info = [d.dimension for d in dims if d.effect == "INSUFFICIENT"]
    if missing:
        missing_info.extend(missing)
    review = review_reasons or []
    if "INCOMPATIBLE" in effects:
        state = "INCOMPATIBLE"
    elif review or "REVIEW" in effects:
        state = "REQUIRES_REVIEW"
    elif "INSUFFICIENT" in effects:
        state = "INSUFFICIENT_INFORMATION"
    elif "CONDITIONAL" in effects:
        state = "CONDITIONALLY_COMPATIBLE"
    else:
        state = "COMPATIBLE"
    return AxisAssessment(
        state=state,
        rule_version=rule_version,
        dimensions=dims,
        reasons=[*review, *reasons],
        missing_information=sorted(set(missing_info)),
    )


# ---------------------------------------------------------------------------
# Axis 1 — assay context comparability
# ---------------------------------------------------------------------------


def assess_assay_context(left: EvidenceRecord, right: EvidenceRecord) -> AxisAssessment:
    """Assay-context comparability only. Never uses chemical identity or exact molecule IDs."""
    dims: list[AxisDimension] = []
    lt, rt = left.identity_references.target, right.identity_references.target
    left_target = lt.target_id_internal or lt.source_target_id
    right_target = rt.target_id_internal or rt.source_target_id
    dims.append(_dim("target_identity", left_target, right_target, critical=True))
    dims.append(_dim(
        "assay_modality",
        left.assay_context.assay_modality.value,
        right.assay_context.assay_modality.value,
        critical=True,
    ))
    ls, rs = left.assay_context.assay_system, right.assay_context.assay_system
    for name, critical in _CONTEXT_DIMENSIONS:
        dims.append(_dim(name, getattr(ls, name), getattr(rs, name), critical=critical))
    assessment = _combine(dims, rule_version=COMPARABILITY_V2_RULE_VERSION)
    state_map = {
        "COMPATIBLE": ContextComparabilityState.CONTEXT_COMPARABLE.value,
        "CONDITIONALLY_COMPATIBLE": ContextComparabilityState.CONTEXT_CONDITIONALLY_COMPARABLE.value,
        "INCOMPATIBLE": ContextComparabilityState.CONTEXT_INCOMPATIBLE.value,
        "INSUFFICIENT_INFORMATION": ContextComparabilityState.CONTEXT_INSUFFICIENT_INFORMATION.value,
        "REQUIRES_REVIEW": ContextComparabilityState.CONTEXT_REQUIRES_REVIEW.value,
    }
    return assessment.model_copy(update={"state": state_map[assessment.state]})


# ---------------------------------------------------------------------------
# Axis 2 — molecular identity compatibility
# ---------------------------------------------------------------------------


def _resolver_state(record: EvidenceRecord) -> str | None:
    chem = record.identity_references.chemical
    if chem.resolution_state:
        return chem.resolution_state
    if chem.status.value == "EXACT_STRUCTURE_IDENTITY":
        return "EXACT_IDENTITY"
    return None


def assess_molecular_identity(
    left: EvidenceRecord,
    right: EvidenceRecord,
    *,
    allow_related_for_scope: bool = False,
) -> AxisAssessment:
    """Identity compatibility between two records using existing resolver states.

    ``EXACT_IDENTITY`` requires both sides exact and identical exact molecule ID sets. A shared
    source molecule ID is *not* exact. Related/ambiguous/conflict states are surfaced, never
    silently promoted. ``allow_related_for_scope`` is an explicit policy opt-in for a use that
    accepts a stated related relationship; it is never inferred.
    """
    lc = left.identity_references.chemical
    rc = right.identity_references.chemical
    dims: list[AxisDimension] = []
    flags: list[str] = sorted(
        set(lc.provisional_policy_flags) | set(rc.provisional_policy_flags)
    )
    review_flags = [f for f in flags if f in _REVIEW_IDENTITY_FLAGS]
    missing: list[str] = []
    reasons: list[str] = []

    l_exact = lc.status.value == "EXACT_STRUCTURE_IDENTITY"
    r_exact = rc.status.value == "EXACT_STRUCTURE_IDENTITY"
    l_ids = tuple(sorted(lc.exact_molecule_ids))
    r_ids = tuple(sorted(rc.exact_molecule_ids))
    if l_exact and r_exact:
        if l_ids and r_ids and l_ids == r_ids:
            state = IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value
            reasons.append(f"both sides exact identity with identical IDs {list(l_ids)}")
        else:
            state = IdentityCompatibilityState.IDENTITY_MISMATCH.value
            reasons.append(f"both sides exact identity but different exact IDs ({list(l_ids)} vs {list(r_ids)})")
        dims.append(AxisDimension(
            dimension="exact_molecule_identity",
            left_value=list(l_ids), right_value=list(r_ids),
            relation="MATCH" if state == IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value else "MISMATCH",
            critical=True, effect="NONE" if state == IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value else "INCOMPATIBLE",
            reason=reasons[-1],
        ))
    elif l_exact != r_exact:
        state = IdentityCompatibilityState.IDENTITY_UNRESOLVED.value
        missing.append("exact_identity_status")
        reasons.append("only one side has exact structure identity; the other side is not exact")
        dims.append(AxisDimension(
            dimension="exact_molecule_identity", left_value=l_ids or None, right_value=r_ids or None,
            relation="UNKNOWN", critical=True, effect="INSUFFICIENT",
            reason=reasons[-1],
        ))
    else:
        l_state, r_state = _resolver_state(left), _resolver_state(right)
        l_mid, r_mid = lc.source_molecule_id, rc.source_molecule_id
        if l_mid is None or r_mid is None:
            state = IdentityCompatibilityState.IDENTITY_UNRESOLVED.value
            missing.append("source_molecule_id")
            reasons.append("source molecule ID is missing on at least one side")
            dims.append(AxisDimension(
                dimension="source_molecule_identity", left_value=l_mid, right_value=r_mid,
                relation="UNKNOWN", critical=True, effect="INSUFFICIENT",
                reason=reasons[-1],
            ))
        elif l_state == "SOURCE_MOLECULE_RECORD" and r_state == "SOURCE_MOLECULE_RECORD":
            if l_mid == r_mid:
                state = IdentityCompatibilityState.IDENTITY_SAME_SOURCE_RECORD_ONLY.value
                reasons.append("same source molecule ID but neither side has exact structure identity")
                dims.append(AxisDimension(
                    dimension="source_molecule_identity", left_value=l_mid, right_value=r_mid,
                    relation="MATCH", critical=True, effect="REVIEW",
                    reason=reasons[-1],
                ))
            else:
                state = IdentityCompatibilityState.IDENTITY_UNRESOLVED.value
                reasons.append("different source molecule IDs and neither side has exact identity")
                dims.append(AxisDimension(
                    dimension="source_molecule_identity", left_value=l_mid, right_value=r_mid,
                    relation="MISMATCH", critical=True, effect="REVIEW",
                    reason=reasons[-1],
                ))
        else:
            l_related = l_state in _RELATED_RESOLUTION_STATES or l_state == "SOURCE_STRUCTURE_UNAVAILABLE"
            r_related = r_state in _RELATED_RESOLUTION_STATES or r_state == "SOURCE_STRUCTURE_UNAVAILABLE"
            l_bad = l_state in ("AMBIGUOUS_IDENTITY", "SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT")
            r_bad = r_state in ("AMBIGUOUS_IDENTITY", "SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT")
            l_unavail = l_state in ("PARSE_FAILED", "NOT_FOUND", "NO_MATCH", None)
            r_unavail = r_state in ("PARSE_FAILED", "NOT_FOUND", "NO_MATCH", None)
            if l_bad or r_bad:
                state = IdentityCompatibilityState.IDENTITY_REQUIRES_REVIEW.value
                reasons.append(
                    f"ambiguous/conflict identity state present (left={l_state!r}, right={r_state!r}); "
                    "human review required"
                )
                dims.append(AxisDimension(
                    dimension="resolver_identity_state", left_value=l_state, right_value=r_state,
                    relation="UNKNOWN", critical=True, effect="REVIEW", reason=reasons[-1],
                ))
            elif l_unavail or r_unavail:
                state = IdentityCompatibilityState.IDENTITY_UNRESOLVED.value
                missing.append("resolvable_identity")
                reasons.append(
                    f"identity unavailable/unresolved (left={l_state!r}, right={r_state!r})"
                )
                dims.append(AxisDimension(
                    dimension="resolver_identity_state", left_value=l_state, right_value=r_state,
                    relation="UNKNOWN", critical=True, effect="INSUFFICIENT", reason=reasons[-1],
                ))
            elif l_related or r_related:
                if allow_related_for_scope:
                    state = IdentityCompatibilityState.IDENTITY_COMPATIBLE_FOR_SCOPE.value
                    reasons.append(
                        f"related identity states (left={l_state!r}, right={r_state!r}) explicitly "
                        "accepted for this scope by policy"
                    )
                    dims.append(AxisDimension(
                        dimension="resolver_identity_state", left_value=l_state, right_value=r_state,
                        relation="MATCH", critical=True, effect="CONDITIONAL", reason=reasons[-1],
                    ))
                else:
                    state = IdentityCompatibilityState.IDENTITY_RELATED_ONLY.value
                    reasons.append(
                        f"related identity (left={l_state!r}, right={r_state!r}); not exact and "
                        "not accepted for this scope"
                    )
                    dims.append(AxisDimension(
                        dimension="resolver_identity_state", left_value=l_state, right_value=r_state,
                        relation="UNKNOWN", critical=True, effect="REVIEW", reason=reasons[-1],
                    ))
            else:
                state = IdentityCompatibilityState.IDENTITY_UNRESOLVED.value
                reasons.append(
                    f"identity states not comparable automatically (left={l_state!r}, right={r_state!r})"
                )
                missing.append("identity_relation")
                dims.append(AxisDimension(
                    dimension="resolver_identity_state", left_value=l_state, right_value=r_state,
                    relation="UNKNOWN", critical=True, effect="INSUFFICIENT", reason=reasons[-1],
                ))
    if review_flags:
        for flag in review_flags:
            dims.append(AxisDimension(
                dimension="provisional_identity_policy", left_value=flag, right_value=flag,
                relation="UNKNOWN", critical=False, effect="REVIEW",
                reason=f"provisional identity policy flag {flag} present; requires human review",
            ))
        if state in (
            IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value,
            IdentityCompatibilityState.IDENTITY_SAME_SOURCE_RECORD_ONLY.value,
        ):
            # A provisional chemistry flag blocks an automatic compatibility conclusion.
            state = IdentityCompatibilityState.IDENTITY_REQUIRES_REVIEW.value
    assessment = _combine(
        dims, rule_version=COMPARABILITY_V2_RULE_VERSION, missing=missing, review_reasons=reasons
    )
    return assessment.model_copy(update={"state": state, "reasons": reasons + [
        f"{d.dimension}: {d.reason}" for d in dims if d.effect in ("INCOMPATIBLE", "REVIEW", "INSUFFICIENT") and d.dimension != "provisional_identity_policy"
    ]})


# ---------------------------------------------------------------------------
# Axis 3 — measurement compatibility
# ---------------------------------------------------------------------------


def assess_measurement(left: EvidenceRecord, right: EvidenceRecord) -> AxisAssessment:
    lm, rm = left.normalized_measurement, right.normalized_measurement
    dims: list[AxisDimension] = []
    l_endpoint = lm.endpoint.value if lm.endpoint else None
    r_endpoint = rm.endpoint.value if rm.endpoint else None
    l_class = lm.semantic_class.value if lm.semantic_class else None
    r_class = rm.semantic_class.value if rm.semantic_class else None
    dims.append(_dim("measurement_endpoint", l_endpoint, r_endpoint, critical=True))
    dims.append(_dim("measurement_semantic_class", l_class, r_class, critical=True))
    if (
        lm.normalization_status == NormalizationStatus.NORMALIZED
        and rm.normalization_status == NormalizationStatus.NORMALIZED
    ):
        dims.append(_dim("normalized_unit", lm.normalized_unit, rm.normalized_unit, critical=True))
        dims.append(_dim("normalized_scale", lm.scale.value if lm.scale else None,
                         rm.scale.value if rm.scale else None, critical=False))
        dims.append(_dim("qualifier", lm.qualifier.value if lm.qualifier else None,
                         rm.qualifier.value if rm.qualifier else None, critical=False))
    else:
        dims.append(AxisDimension(
            dimension="normalization_status",
            left_value=lm.normalization_status.value, right_value=rm.normalization_status.value,
            relation="UNKNOWN", critical=True, effect="INSUFFICIENT",
            reason="at least one measurement is not normalized; measurement is unavailable for combination",
        ))
    review: list[str] = []
    for side, rec in (("left", left), ("right", right)):
        nm = rec.normalized_measurement
        if nm.endpoint == MeasurementEndpoint.PA2 and nm.qualifier != QualifierValue.EXACT:
            review.append(
                f"{side} pA2 has non-exact relation ({nm.qualifier.value}); relation direction unresolved"
            )
        if nm.endpoint == MeasurementEndpoint.PA2:
            review.append(
                f"{side} pA2 is a dimensionless Schild potency, not a generic concentration label"
            )
    return _combine(dims, rule_version=COMPARABILITY_V2_RULE_VERSION, review_reasons=review)


# ---------------------------------------------------------------------------
# Axis 4 — provenance compatibility
# ---------------------------------------------------------------------------


def assess_provenance(left: EvidenceRecord, right: EvidenceRecord) -> AxisAssessment:
    dims: list[AxisDimension] = []
    for side, rec in (("left", left), ("right", right)):
        if rec.conflicts:
            dims.append(AxisDimension(
                dimension=f"{side}_unresolved_conflicts",
                left_value=len(rec.conflicts) if side == "left" else None,
                right_value=len(rec.conflicts) if side == "right" else None,
                relation="UNKNOWN", critical=False, effect="REVIEW",
                reason=f"{side} record has {len(rec.conflicts)} unresolved preserved conflict(s)",
            ))
        if rec.raw_observation.payload_sha256 != rec.source_provenance.raw_payload_sha256:
            dims.append(AxisDimension(
                dimension=f"{side}_payload_hash",
                left_value=rec.raw_observation.payload_sha256 if side == "left" else None,
                right_value=rec.raw_observation.payload_sha256 if side == "right" else None,
                relation="UNKNOWN", critical=True, effect="INCOMPATIBLE",
                reason=f"{side} raw payload hash does not match source provenance",
            ))
    return _combine(dims, rule_version=COMPARABILITY_V2_RULE_VERSION)


# ---------------------------------------------------------------------------
# Admissibility — use-scoped combination
# ---------------------------------------------------------------------------


def _axis_state(axis: AxisAssessment) -> str:
    return axis.state


def assess_admissibility(
    *,
    analysis_use: AnalysisUse,
    assay_context: AxisAssessment,
    molecular_identity: AxisAssessment,
    measurement: AxisAssessment,
    provenance: AxisAssessment,
) -> AxisAssessment:
    reasons: list[str] = []
    missing: list[str] = []
    dims: list[AxisDimension] = []

    def add(name: str, state: str, *, critical: bool, effect: str, reason: str) -> None:
        dims.append(AxisDimension(
            dimension=name, left_value=state, right_value=state,
            relation="UNKNOWN" if effect in ("INSUFFICIENT", "REVIEW") else ("MATCH" if effect == "NONE" else "MISMATCH"),
            critical=critical, effect=effect, reason=reason,
        ))

    # Context is always a requirement; identity/measurement are use-scoped.
    if assay_context.state == ContextComparabilityState.CONTEXT_INCOMPATIBLE.value:
        add("assay_context", assay_context.state, critical=True, effect="INCOMPATIBLE",
            reason="assay context is incompatible")
    elif assay_context.state == ContextComparabilityState.CONTEXT_REQUIRES_REVIEW.value:
        add("assay_context", assay_context.state, critical=True, effect="REVIEW",
            reason="assay context requires review")
    elif assay_context.state == ContextComparabilityState.CONTEXT_INSUFFICIENT_INFORMATION.value:
        add("assay_context", assay_context.state, critical=True, effect="INSUFFICIENT",
            reason="assay context is insufficient for comparability")
    elif assay_context.state == ContextComparabilityState.CONTEXT_CONDITIONALLY_COMPARABLE.value:
        add("assay_context", assay_context.state, critical=False, effect="CONDITIONAL",
            reason="assay context is conditionally comparable (important dimension differs)")

    # Measurement compatibility is required for any pair-level use.
    if measurement.state == "INCOMPATIBLE":
        add("measurement", measurement.state, critical=True, effect="INCOMPATIBLE",
            reason="measurement types/units incompatible")
    elif measurement.state == "REQUIRES_REVIEW":
        add("measurement", measurement.state, critical=True, effect="REVIEW",
            reason="measurement requires review (e.g. pA2 semantics/relation)")
    elif measurement.state == "INSUFFICIENT_INFORMATION":
        add("measurement", measurement.state, critical=True, effect="INSUFFICIENT",
            reason="measurement is unavailable or not normalized")
    elif measurement.state == "CONDITIONALLY_COMPATIBLE":
        add("measurement", measurement.state, critical=False, effect="CONDITIONAL",
            reason="measurement is conditionally compatible (qualifier/scale differs)")

    requires_exact_identity = analysis_use in {
        AnalysisUse.TARGET_AFFINITY_LABEL_COMBINATION,
        AnalysisUse.FUNCTIONAL_LABEL_COMBINATION,
        AnalysisUse.CROSS_ASSAY_POOLING,
        AnalysisUse.MECHANISTIC_EVIDENCE_SYNTHESIS,
    }
    if requires_exact_identity:
        if molecular_identity.state == IdentityCompatibilityState.IDENTITY_MISMATCH.value:
            add("molecular_identity", molecular_identity.state, critical=True, effect="INCOMPATIBLE",
                reason="chemical identity mismatch; pair cannot be combined for this use")
        elif molecular_identity.state in (
            IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value,
            IdentityCompatibilityState.IDENTITY_COMPATIBLE_FOR_SCOPE.value,
        ):
            add("molecular_identity", molecular_identity.state, critical=True, effect="NONE",
                reason="identity exact match or explicitly compatible for scope")
            if molecular_identity.state == IdentityCompatibilityState.IDENTITY_COMPATIBLE_FOR_SCOPE.value:
                dims[-1] = dims[-1].model_copy(update={"effect": "CONDITIONAL"})
                reasons.append("identity compatible for scope by explicit policy, not exact")
        elif molecular_identity.state in (
            IdentityCompatibilityState.IDENTITY_SAME_SOURCE_RECORD_ONLY.value,
        ):
            add("molecular_identity", molecular_identity.state, critical=True, effect="REVIEW",
                reason="same source molecule ID only; not exact identity, cannot combine labels without review")
        elif molecular_identity.state == IdentityCompatibilityState.IDENTITY_RELATED_ONLY.value:
            add("molecular_identity", molecular_identity.state, critical=True, effect="REVIEW",
                reason="related but non-exact identity; not admissible without explicit scientific policy")
        elif molecular_identity.state == IdentityCompatibilityState.IDENTITY_REQUIRES_REVIEW.value:
            add("molecular_identity", molecular_identity.state, critical=True, effect="REVIEW",
                reason="molecular identity requires human review")
        else:
            add("molecular_identity", molecular_identity.state, critical=True, effect="INSUFFICIENT",
                reason="molecular identity is unresolved/unknown")
    else:
        # Descriptive use can report pairs without exact identity, but still cannot claim
        # context comparability when context is incompatible.
        if molecular_identity.state == IdentityCompatibilityState.IDENTITY_MISMATCH.value:
            add("molecular_identity", molecular_identity.state, critical=False, effect="CONDITIONAL",
                reason="identity mismatch reported (descriptive use only; not a same-molecule claim)")
        elif molecular_identity.state not in (
            IdentityCompatibilityState.IDENTITY_EXACT_MATCH.value,
        ):
            add("molecular_identity", molecular_identity.state, critical=False, effect="REVIEW",
                reason="identity is not exact; descriptive use only, no combination claim")

    if provenance.state == "INCOMPATIBLE":
        add("provenance", provenance.state, critical=True, effect="INCOMPATIBLE",
            reason="provenance hash mismatch")
    elif provenance.state == "REQUIRES_REVIEW":
        add("provenance", provenance.state, critical=False, effect="REVIEW",
            reason="unresolved preserved conflicts present")
    elif provenance.state == "INSUFFICIENT_INFORMATION":
        add("provenance", provenance.state, critical=False, effect="INSUFFICIENT",
            reason="provenance information insufficient")

    for axis in (assay_context, molecular_identity, measurement, provenance):
        missing.extend(axis.missing_information)

    effects = {d.effect for d in dims}
    if "INCOMPATIBLE" in effects:
        state = PairAdmissibilityState.INADMISSIBLE.value
    elif "REVIEW" in effects:
        state = PairAdmissibilityState.REQUIRES_REVIEW.value
    elif "INSUFFICIENT" in effects:
        state = PairAdmissibilityState.INSUFFICIENT_INFORMATION.value
    elif "CONDITIONAL" in effects:
        state = PairAdmissibilityState.CONDITIONALLY_ADMISSIBLE_FOR_SCOPE.value
    else:
        state = PairAdmissibilityState.ADMISSIBLE_FOR_SCOPE.value
    return AxisAssessment(
        state=state,
        rule_version=COMPARABILITY_V2_RULE_VERSION,
        dimensions=dims,
        reasons=reasons + [f"{d.dimension}: {d.reason}" for d in dims if d.effect != "NONE"],
        missing_information=sorted(set(missing)),
    )


def evaluate_pair_v2(
    left: EvidenceRecord,
    right: EvidenceRecord,
    *,
    pair_id: str,
    case_category: str,
    analysis_use: AnalysisUse = AnalysisUse.DESCRIPTIVE_PAIRWISE_REVIEW,
    allow_related_for_scope: bool = False,
) -> ComparabilityV2Decision:
    """Compute all three axes and use-scoped admissibility; preserve v1 state for comparison."""
    if left.record_id == right.record_id:
        raise ValueError("comparability requires two distinct evidence records")
    context = assess_assay_context(left, right)
    identity = assess_molecular_identity(left, right, allow_related_for_scope=allow_related_for_scope)
    measurement = assess_measurement(left, right)
    provenance = assess_provenance(left, right)
    admissibility = assess_admissibility(
        analysis_use=analysis_use,
        assay_context=context,
        molecular_identity=identity,
        measurement=measurement,
        provenance=provenance,
    )
    v1 = compare_records(left, right)
    return ComparabilityV2Decision(
        pair_id=pair_id,
        left_activity_id=left.parsed_observation.activity_id,
        right_activity_id=right.parsed_observation.activity_id,
        case_category=case_category,
        analysis_use=analysis_use,
        assay_context=context,
        molecular_identity=identity,
        measurement=measurement,
        provenance=provenance,
        admissibility=admissibility,
        assay_context_state=context.state,
        molecular_identity_state=identity.state,
        measurement_compatibility_state=measurement.state,
        provenance_state=provenance.state,
        admissibility_state=admissibility.state,
        reasons=admissibility.reasons,
        missing_information=admissibility.missing_information,
        knowledge_status="RULE_BASED",
        v1_state=v1.state.value,
        v1_reasons=list(v1.reasons),
    )


__all__ = [
    "COMPARABILITY_V2_RULE_VERSION",
    "assess_assay_context",
    "assess_molecular_identity",
    "assess_measurement",
    "assess_provenance",
    "assess_admissibility",
    "evaluate_pair_v2",
]

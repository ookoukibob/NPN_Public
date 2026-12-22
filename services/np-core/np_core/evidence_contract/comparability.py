"""Pairwise assay comparability rules for Evidence Contract v1.

Comparability is a property of a *pair* of evidence records, never a single record and never a
numeric score. A single record defaults to ``INSUFFICIENT_INFORMATION`` with reason
``NO_COMPARATOR_PROVIDED``. Pairwise evaluation emits explicit dimension comparisons, a rule
version and reasons; the state is derived from those dimensions by a fixed precedence:

    NOT_COMPARABLE > REQUIRES_REVIEW > INSUFFICIENT_INFORMATION
    > CONDITIONALLY_COMPARABLE > COMPARABLE

Critical dimensions (endpoint semantic class, target/construct, assay modality, species,
biological system) are required for any comparability claim. Missing critical information yields
``INSUFFICIENT_INFORMATION``. A critical mismatch yields ``NOT_COMPARABLE``. A non-critical
mismatch yields ``CONDITIONALLY_COMPARABLE`` with the mismatch stated. A provisional or
unadjudicated policy condition yields ``REQUIRES_REVIEW`` rather than a hidden assumption.

The rules are deliberately conservative and do not adjudicate unresolved science: pA2
relations, tautomer/isotope/mixture identity policies and free-text-only context are surfaced,
not decided.
"""
from __future__ import annotations

from typing import Any

from .contract import (
    AssayModality,
    ComparabilityAssessment,
    ComparabilityDimension,
    ComparabilityState,
    COMPARABILITY_RULE_VERSION,
    EvidenceRecord,
    MeasurementEndpoint,
    QualifierValue,
)

#: Dimension specification: name -> criticality. Order is deterministic and used in output.
DIMENSION_SPECS: tuple[tuple[str, str], ...] = (
    ("measurement_endpoint", "CRITICAL"),
    ("measurement_semantic_class", "CRITICAL"),
    ("target_identity", "CRITICAL"),
    ("assay_modality", "CRITICAL"),
    ("species", "CRITICAL"),
    ("biological_system", "CRITICAL"),
    ("receptor_construct", "CRITICAL"),
    ("assay_format", "IMPORTANT"),
    ("technique", "IMPORTANT"),
    ("readout", "IMPORTANT"),
    ("substrate_or_ligand", "IMPORTANT"),
    ("temperature_c", "IMPORTANT"),
    ("ph", "IMPORTANT"),
    ("incubation", "IMPORTANT"),
)

_CRITICAL_UNKNOWN_EFFECT = "INSUFFICIENT"
_IMPORTANT_UNKNOWN_EFFECT = "INSUFFICIENT"


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text.casefold() if text else None
    return value


def _pair(
    left: Any, right: Any, *, criticality: str, effect_match: str = "NONE"
) -> tuple[str, str, str]:
    """Return (relation, effect, reason) for one dimension."""
    a, b = _norm(left), _norm(right)
    if a is None or b is None:
        effect = _CRITICAL_UNKNOWN_EFFECT if criticality == "CRITICAL" else _IMPORTANT_UNKNOWN_EFFECT
        side = "both sides" if a is None and b is None else ("left side" if a is None else "right side")
        return "UNKNOWN", effect, f"required dimension is unknown on the {side}"
    if a == b:
        return "MATCH", effect_match, "values match after case/whitespace normalisation"
    effect = "NOT_COMPARABLE" if criticality == "CRITICAL" else "CONDITIONAL"
    return "MISMATCH", effect, f"values differ ({left!r} vs {right!r})"


def _dim(
    dimension: str,
    left_value: Any,
    right_value: Any,
    relation: str,
    criticality: str,
    effect: str,
    reason: str,
) -> ComparabilityDimension:
    return ComparabilityDimension(
        dimension=dimension,
        left_value=left_value,
        right_value=right_value,
        relation=relation,  # type: ignore[arg-type]
        criticality=criticality,  # type: ignore[arg-type]
        effect=effect,  # type: ignore[arg-type]
        reason=reason,
    )


def _critical_identity(left: EvidenceRecord, right: EvidenceRecord) -> tuple[str, str, str]:
    """Target identity comparison using only explicit identity fields, never names alone."""
    lc = left.identity_references.chemical
    rc = right.identity_references.chemical
    lt = left.identity_references.target
    rt = right.identity_references.target
    left_exact = tuple(sorted(lc.exact_molecule_ids))
    right_exact = tuple(sorted(rc.exact_molecule_ids))
    # Compare target first; a molecule exact-ID mismatch is a chemical identity mismatch.
    target_values = (lt.target_id_internal or lt.source_target_id, rt.target_id_internal or rt.source_target_id)
    if target_values[0] is None or target_values[1] is None:
        return "UNKNOWN", "INSUFFICIENT", "target identity is unknown on at least one side"
    if _norm(target_values[0]) != _norm(target_values[1]):
        return "MISMATCH", "NOT_COMPARABLE", f"target identity differs ({target_values[0]!r} vs {target_values[1]!r})"
    # Exact molecule IDs only when both sides have an exact identity status.
    if lc.status.value == "EXACT_STRUCTURE_IDENTITY" and rc.status.value == "EXACT_STRUCTURE_IDENTITY":
        if left_exact and right_exact and left_exact != right_exact:
            return "MISMATCH", "NOT_COMPARABLE", "exact molecule identity differs between records"
    return "MATCH", "NONE", "target identity matches"


def compare_records(left: EvidenceRecord, right: EvidenceRecord) -> ComparabilityAssessment:
    """Compare two evidence records across explicit assay/measurement dimensions."""
    if left.record_id == right.record_id:
        raise ValueError("comparability requires two distinct evidence records")

    dims: list[ComparabilityDimension] = []

    # Measurement endpoint and semantic class.
    l_norm, r_norm = left.normalized_measurement, right.normalized_measurement
    for name, lval, rval in (
        ("measurement_endpoint", l_norm.endpoint.value if l_norm.endpoint else None,
         r_norm.endpoint.value if r_norm.endpoint else None),
        ("measurement_semantic_class", l_norm.semantic_class.value if l_norm.semantic_class else None,
         r_norm.semantic_class.value if r_norm.semantic_class else None),
    ):
        rel, eff, reason = _pair(lval, rval, criticality="CRITICAL")
        dims.append(_dim(name, lval, rval, rel, "CRITICAL", eff, reason))

    # Target identity (explicit, not name-only).
    rel, eff, reason = _critical_identity(left, right)
    dims.append(_dim("target_identity", left.identity_references.target.source_target_id,
                     right.identity_references.target.source_target_id, rel, "CRITICAL", eff, reason))

    # Assay modality.
    lmod = left.assay_context.assay_modality.value
    rmod = right.assay_context.assay_modality.value
    rel, eff, reason = _pair(lmod, rmod, criticality="CRITICAL")
    dims.append(_dim("assay_modality", lmod, rmod, rel, "CRITICAL", eff, reason))

    # Biological context.
    ls, rs = left.assay_context.assay_system, right.assay_context.assay_system
    for name, lval, rval in (
        ("species", ls.species, rs.species),
        ("biological_system", ls.biological_system, rs.biological_system),
        ("receptor_construct", ls.receptor_construct, rs.receptor_construct),
        ("assay_format", ls.assay_format, rs.assay_format),
        ("technique", ls.technique, rs.technique),
        ("readout", ls.readout, rs.readout),
        ("substrate_or_ligand", ls.substrate_or_ligand, rs.substrate_or_ligand),
        ("temperature_c", ls.temperature_c, rs.temperature_c),
        ("ph", ls.ph, rs.ph),
        ("incubation", ls.incubation, rs.incubation),
    ):
        criticality = dict(DIMENSION_SPECS)[name]
        rel, eff, reason = _pair(lval, rval, criticality=criticality)
        dims.append(_dim(name, lval, rval, rel, criticality, eff, reason))

    # Rule-based review conditions that cannot be decided by field equality. Each becomes an
    # explicit dimension so the state remains derived from dimensions, not asserted independently.
    review_reasons: list[str] = []
    for side, rec in (("left", left), ("right", right)):
        norm = rec.normalized_measurement
        if norm.endpoint == MeasurementEndpoint.PA2 and norm.qualifier != QualifierValue.EXACT:
            review_reasons.append(
                f"{side} pA2 has a non-exact relation ({norm.qualifier.value}); relation direction "
                "on the negative-log scale is unresolved in v1"
            )
        for flag in rec.review_flags:
            if flag in (
                "B13_TAUTOMER_POLICY_PROVISIONAL",
                "B14_ISOTOPE_POLICY_PROVISIONAL",
                "B18_MIXTURE_POLICY_G08_PROVISIONAL",
                "PA2_RELATION_DIRECTION_REVIEW",
            ):
                review_reasons.append(f"{side} carries unresolved policy flag {flag}")
    if review_reasons:
        dims.append(
            _dim(
                "policy_review",
                None,
                None,
                "UNKNOWN",
                "IMPORTANT",
                "REVIEW",
                "; ".join(review_reasons),
            )
        )

    # Derive state from effects, with explicit review override after NOT_COMPARABLE.
    effects = {d.effect for d in dims}
    reasons: list[str] = []
    if "NOT_COMPARABLE" in effects:
        state = ComparabilityState.NOT_COMPARABLE
        reasons = [f"{d.dimension}: {d.reason}" for d in dims if d.effect == "NOT_COMPARABLE"]
    elif "REVIEW" in effects:
        state = ComparabilityState.REQUIRES_REVIEW
        reasons = [f"{d.dimension}: {d.reason}" for d in dims if d.effect == "REVIEW"]
    elif "INSUFFICIENT" in effects:
        state = ComparabilityState.INSUFFICIENT_INFORMATION
        reasons = [f"{d.dimension}: {d.reason}" for d in dims if d.effect == "INSUFFICIENT"]
    elif "CONDITIONAL" in effects:
        state = ComparabilityState.CONDITIONALLY_COMPARABLE
        reasons = [f"{d.dimension}: {d.reason}" for d in dims if d.effect == "CONDITIONAL"]
    else:
        state = ComparabilityState.COMPARABLE
        reasons = ["all declared critical and important dimensions match"]
    return ComparabilityAssessment(
        state=state,
        rule_version=COMPARABILITY_RULE_VERSION,
        reasons=reasons,
        dimensions=dims,
    )


def default_comparability() -> ComparabilityAssessment:
    """Single-record default: no comparator was provided, so no comparability is claimed."""
    return ComparabilityAssessment(
        state=ComparabilityState.INSUFFICIENT_INFORMATION,
        rule_version=COMPARABILITY_RULE_VERSION,
        reasons=["NO_COMPARATOR_PROVIDED: a single record has no intrinsic comparability state"],
        dimensions=[],
    )


__all__ = ["compare_records", "default_comparability", "DIMENSION_SPECS"]

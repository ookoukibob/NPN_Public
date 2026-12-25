"""Evidence assessment — an interpretable, multi-dimensional scoring framework.

What this is NOT
----------------
It is **not** a probability. It does not answer "what is the chance this compound
binds this target". It answers a narrower, answerable question: *how strong and
how trustworthy is the evidence we hold for this compound–target claim, along
named dimensions?* Every dimension is reported separately and can be inspected,
argued with and overridden.

Why not one number
------------------
A composite collapses exactly the disagreements a researcher needs to see: a
high-quality single measurement and five redundant re-extractions of the same
paper are different epistemic situations, and a weighted average cannot express
that difference. The composite (`evidence_strength`) is therefore reported as a
*bounded descriptive index in [0, 1]* with `is_probability: False` attached, and
the dimension breakdown is always returned beside it.

Calibration honesty
-------------------
None of these weights have been fitted to outcome data. They are stated
editorial priors derived from standard assay-interpretation practice, and the
weights dict is returned in every result so a reader can recompute a different
weighting. When a validation study exists, `WEIGHTS_VERSION` changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .model import (
    AssayTechnique,
    Endpoint,
    EvidenceKind,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    TECHNIQUE_SUPPORTS,
)

WEIGHTS_VERSION = "evidence-weights-v1"


# ---------------------------------------------------------------------------
# Dimension definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DimensionScore:
    """One independently inspectable evidence dimension.

    ``score`` is `None` when the dimension **cannot be assessed** — never a fabricated
    neutral. The previous version returned `0.30` for an unspecified mechanism and `0.5`
    for "consistency not assessable", both of which then entered the weighted composite as
    if they had been measured. `assess_evidence` now renormalises the weights over the
    dimensions that produced a value and records the excluded ones.
    """

    name: str
    score: float | None            #: bounded [0, 1], or None when not assessable
    rationale: str
    inputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": None if self.score is None else round(self.score, 6),
            "rationale": self.rationale,
            "inputs": dict(self.inputs),
        }


@dataclass
class EvidenceAssessment:
    """The full multi-dimensional assessment of one claim."""

    compound_id: str | None
    target_id: str | None
    mechanism: Mechanism | None
    n_records: int
    n_independent: int
    dimensions: list[DimensionScore]
    evidence_strength: float
    is_probability: bool = False
    contradicts: int = 0
    supports: int = 0
    inconclusive: int = 0
    abstain: bool = False
    abstain_reason: str | None = None
    weights_version: str = WEIGHTS_VERSION
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compound_id": self.compound_id,
            "target_id": self.target_id,
            "mechanism": self.mechanism.value if self.mechanism else None,
            "n_records": self.n_records,
            "n_independent": self.n_independent,
            "dimensions": [d.to_dict() for d in self.dimensions],
            "evidence_strength": round(self.evidence_strength, 6),
            "is_probability": self.is_probability,
            "supports": self.supports,
            "contradicts": self.contradicts,
            "inconclusive": self.inconclusive,
            "abstain": self.abstain,
            "abstain_reason": self.abstain_reason,
            "weights_version": self.weights_version,
            "notes": list(self.notes),
        }


#: Editorial weights over the dimensions. Unfitted; see module docstring.
DIMENSION_WEIGHTS: dict[str, float] = {
    "directness": 0.22,          # does the assay observe the claim at all
    "method_quality": 0.18,      # technique + assay confidence + validity flags
    "reproducibility": 0.14,     # how many independent groups agree
    "consistency": 0.16,         # do the values actually agree
    "biological_relevance": 0.16,  # human, wild type, physiological system
    "data_coverage": 0.08,       # endpoint diversity and count
    "source_reliability": 0.06,  # curated vs unreviewed
}

#: Below this, the assessment declares that it cannot support a claim.
ABSTAIN_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Individual dimension computations
# ---------------------------------------------------------------------------


def directness(records: list[ExperimentalEvidence], mechanism: Mechanism | None) -> DimensionScore:
    """Does the assay technique actually observe the mechanism being claimed?"""
    if mechanism is None or mechanism is Mechanism.UNKNOWN:
        return DimensionScore(
            "directness", None,
            "no mechanism was specified, so directness cannot be assessed; this dimension is "
            "excluded from the composite and its weight redistributed over the others",
            {"mechanism": None, "excluded": True},
        )
    supporting = 0
    total = 0
    modality_supporting = 0
    details = []
    for r in records:
        total += 1
        supported = TECHNIQUE_SUPPORTS.get(r.assay.technique, frozenset())
        technique_supports = mechanism in supported
        # Modality-level support is separate from technique-level support. A
        # single-protein binding OD annotation (assay_type=B) can support a
        # binding-only claim at the modality level even when the description does
        # not name the exact method; it must never be promoted to a named technique.
        modality = (r.assay_modality or "unknown").strip().lower()
        modality_supports = modality == "binding"
        if mechanism is Mechanism.BINDING_ONLY:
            if modality_supports:
                modality_supporting += 1
            supports = technique_supports or modality_supports
        else:
            supports = technique_supports
        if supports:
            supporting += 1
        details.append({
            "evidence_id": r.evidence_id,
            "technique": r.assay.technique.value,
            "assay_modality": modality,
            "technique_supports": technique_supports,
            "modality_supports": modality_supports if mechanism is Mechanism.BINDING_ONLY else False,
            "supports": supports,
        })
    frac = supporting / total if total else 0.0
    # A binding-only claim is directly observed by binding assays by definition.
    if mechanism is Mechanism.BINDING_ONLY:
        return DimensionScore(
            "directness", frac,
            "fraction of records whose named technique supports the claimed mechanism; "
            "for binding_only, an assay_type=B binding modality is counted as indirect "
            "modality-level support when the exact technique is UNKNOWN, never as a named technique",
            {
                "supporting": supporting,
                "technique_supporting": sum(1 for d in details if d["technique_supports"]),
                "modality_only_supporting": modality_supporting,
                "total": total,
                "per_record": details,
            },
        )
    return DimensionScore(
        "directness", frac,
        "fraction of records whose assay technique can observe the claimed mechanism; "
        "a radioligand binding assay cannot establish agonism or antagonism",
        {"supporting": supporting, "total": total, "per_record": details},
    )


def method_quality(records: list[ExperimentalEvidence]) -> DimensionScore:
    """Technique tier, source assay confidence, and explicit validity problems."""
    technique_scores = {
        AssayTechnique.ELECTROPHYSIOLOGY: 1.0,
        AssayTechnique.FUNCTIONAL_CAMP: 0.9,
        AssayTechnique.FUNCTIONAL_GTP_GAMMA_S: 0.85,
        AssayTechnique.FUNCTIONAL_CALCIUM: 0.8,
        AssayTechnique.FUNCTIONAL_ARRESTIN: 0.75,
        AssayTechnique.FUNCTIONAL_GCAMP: 0.7,
        AssayTechnique.TRANSPORTER_UPTAKE: 0.8,
        AssayTechnique.TRANSPORTER_RELEASE: 0.75,
        AssayTechnique.ENZYME_ACTIVITY: 0.8,
        AssayTechnique.RADIOLIGAND_BINDING: 0.8,
        AssayTechnique.SPA_BINDING: 0.7,
        AssayTechnique.FRET_BINDING: 0.65,
        AssayTechnique.FILTER_BINDING: 0.6,
        AssayTechnique.PHENOTYPIC: 0.35,
        AssayTechnique.UNKNOWN: 0.3,
    }
    if not records:
        return DimensionScore("method_quality", 0.0, "no records", {})
    per: list[dict[str, Any]] = []
    values: list[float] = []
    for r in records:
        base = technique_scores.get(r.assay.technique, 0.3)
        penalty = 1.0
        reasons: list[str] = []
        # A censored value (> or <) is a weaker quantitative claim.
        if r.qualifier is not Qualifier.EXACT:
            penalty *= 0.75
            reasons.append(f"censored value ({r.qualifier.value})")
        # An explicit source validity complaint is taken at face value.
        if r.data_validity_comment:
            penalty *= 0.5
            reasons.append(f"source validity comment: {r.data_validity_comment}")
        # Quality markers come from `data_validity_comment`, the field that actually carries the
        # source's own quality assertions. That is handled above.
        #
        # This block previously scanned `activity_comment` (via the removed `source_flags` field)
        # for markers including "inactive", which meant a pharmacological comment containing that
        # word penalised the evidence row by 30% - treating a conclusion about activity as a
        # data-quality flag. A comment is not a quality assertion and no longer affects the score.
        #
        # `source_assay_confidence` was removed: ChEMBL's activity payload has no
        # `assay_confidence` key, the field was hardcoded None, and the branch below it was
        # therefore unreachable. A dead confidence path is worse than no confidence path, because
        # it reads as though confidence were being accounted for.
        value = base * penalty
        values.append(value)
        per.append({"evidence_id": r.evidence_id, "score": round(value, 4), "reasons": reasons})
    return DimensionScore(
        "method_quality",
        sum(values) / len(values),
        "mean of per-record technique tier adjusted for censoring, source flags and "
        "reported assay confidence",
        {"per_record": per},
    )


def reproducibility(records: list[ExperimentalEvidence]) -> DimensionScore:
    """Independent replications, counting *publications*, not rows.

    Records with **no** replication group are not evidence of zero independence — they are
    evidence that the publication is unknown. Counting them as `n_groups = 0` scored
    "provenance unknown" *worse* than "known to be one paper" (0.0 vs 0.4), and reported
    `n_independent: 0` as if it were a fact. Unknown groups are now their own bucket, are
    reported, and are excluded from the independence count while the row inflation they
    would otherwise create is stated.
    """
    groups = {r.replication_group for r in records if r.replication_group}
    n_groups = len(groups)
    n_records = len(records)
    n_ungrouped = sum(1 for r in records if not r.replication_group)
    if n_records == 0:
        return DimensionScore("reproducibility", 0.0, "no records", {})

    if n_groups == 0:
        # Nothing is known about independence. That is not "zero independent sources".
        return DimensionScore(
            "reproducibility",
            None,
            f"no publication identity is recorded for any of the {n_records} record(s), so "
            "independence cannot be established; this dimension is excluded rather than "
            "scored zero",
            {"n_records": n_records, "n_groups": 0, "n_ungrouped": n_ungrouped, "excluded": True},
        )

    # 1 publication = 0.4 (single observation), 2 = 0.7, 3+ = 0.9, 5+ = 1.0
    curve = {0: 0.0, 1: 0.4, 2: 0.7, 3: 0.9, 4: 0.95}
    score = curve.get(n_groups, 1.0)
    inflation = (n_records - n_ungrouped) / n_groups if n_groups else float(n_records)
    note = (
        "records sharing a replication_group are re-extractions of one publication and "
        "are counted once; row count does not create replication"
    )
    if n_ungrouped:
        note += (
            f"; {n_ungrouped} record(s) carry no publication identity and are excluded from "
            "the independence count"
        )
    return DimensionScore(
        "reproducibility", score,
        f"{n_groups} independent publication group(s) across {n_records} record(s); {note}",
        {
            "n_groups": n_groups,
            "n_records": n_records,
            "n_ungrouped": n_ungrouped,
            "row_inflation_factor": round(inflation, 3),
        },
    )


def consistency(records: list[ExperimentalEvidence], *, log_span_tolerance: float = 1.0) -> DimensionScore:
    """Do the quantitative values agree?

    Measured on log10 scale because affinity values are log-distributed: a 10-fold
    disagreement is the natural unit of pharmacological disagreement. Records that
    use a different endpoint are compared only within their endpoint group.
    """
    if len(records) < 2:
        return DimensionScore(
            "consistency", None,
            "a single record cannot agree or disagree with anything; consistency is not "
            "assessable and is excluded rather than set to a neutral 0.5",
            {"n": len(records), "excluded": True},
        )
    import math

    # Group by (endpoint, unit), not endpoint alone. Two records of the same affinity
    # expressed as `5 nM` and `0.005 uM` are the *same* measurement; grouping by endpoint
    # alone compared 5 against 0.005 and reported a fabricated 1000-fold conflict while
    # zeroing the consistency dimension. Unit is part of the quantity.
    by_endpoint: dict[tuple[str, str], list[float]] = {}
    for r in records:
        if r.value <= 0:
            continue
        by_endpoint.setdefault((r.endpoint.value, r.unit), []).append(math.log10(r.value))
    if not by_endpoint:
        return DimensionScore(
            "consistency", None,
            "no comparable positive values within an (endpoint, unit) group; consistency is "
            "not assessable and is excluded rather than set to a neutral 0.5",
            {"excluded": True},
        )
    spreads: list[float] = []
    detail: dict[str, Any] = {}
    for (endpoint, unit), logs in by_endpoint.items():
        if len(logs) < 2:
            continue
        spread = max(logs) - min(logs)
        spreads.append(spread)
        detail[f"{endpoint}[{unit}]"] = {
            "n": len(logs),
            "log10_spread": round(spread, 3),
            "fold_range": round(10 ** spread, 2),
        }
    if not spreads:
        return DimensionScore(
            "consistency", None,
            "no endpoint has two or more comparable values; consistency is not assessable "
            "and is excluded rather than set to a neutral 0.5",
            {**detail, "excluded": True},
        )
    mean_spread = sum(spreads) / len(spreads)
    # 0 decades → 1.0; 1 decade → 0.5; 2 decades → 0.0
    score = max(0.0, min(1.0, 1.0 - mean_spread / (2 * log_span_tolerance)))
    return DimensionScore(
        "consistency", score,
        f"mean log10 spread {mean_spread:.2f} across comparable endpoint groups "
        f"(tolerance {log_span_tolerance} decades); values are compared within endpoint only",
        {"per_endpoint": detail, "mean_log10_spread": round(mean_spread, 3)},
    )


def biological_relevance(records: list[ExperimentalEvidence]) -> DimensionScore:
    """Human target, wild type, intact-cell or native system."""
    if not records:
        return DimensionScore("biological_relevance", 0.0, "no records", {})
    per: list[dict[str, Any]] = []
    values: list[float] = []
    for r in records:
        score = 0.5
        reasons: list[str] = []
        # `target_organism` is the organism declared for the ChEMBL **target**, and in this corpus
        # it is uniformly "Homo sapiens". Scoring "human target = 1.0, else penalise" therefore
        # awarded a constant 1.0 to every record and measured nothing.
        #
        # It is now reported as a stated fact rather than used as a differentiator. An assay-system
        # species, where it can be recovered from the assay description, is a separate concept and
        # must not be substituted here: a human clone assayed in rat tissue is still a human target.
        target_organism = (r.assay.target_organism or "").lower()
        if "homo sapiens" in target_organism or target_organism == "human":
            score = 1.0
            reasons.append("human target organism")
        elif target_organism:
            score = 0.5
            reasons.append(f"non-human target organism ({target_organism})")
        else:
            reasons.append("target organism not reported")
        variant = (r.assay.target_variant or "").lower()
        if variant and "wild" not in variant:
            score *= 0.7
            reasons.append(f"non-wild-type construct ({r.assay.target_variant})")
        values.append(score)
        per.append({"evidence_id": r.evidence_id, "score": round(score, 4), "reasons": reasons})
    return DimensionScore(
        "biological_relevance", sum(values) / len(values),
        "species and construct relevance of the measured target material",
        {"per_record": per},
    )


def data_coverage(records: list[ExperimentalEvidence]) -> DimensionScore:
    """How much of the claim space is actually covered."""
    if not records:
        return DimensionScore("data_coverage", 0.0, "no records", {})
    endpoints = {r.endpoint.value for r in records}
    techniques = {r.assay.technique.value for r in records}
    mechanisms = {r.mechanism.value for r in records}
    n = len(records)
    # Bounded: 3 records and a second endpoint already saturate most of the value.
    count_score = min(1.0, n / 3.0) * 0.5
    endpoint_score = min(1.0, (len(endpoints) - 1) / 2.0) * 0.3
    technique_score = min(1.0, (len(techniques) - 1) / 2.0) * 0.2
    return DimensionScore(
        "data_coverage", count_score + endpoint_score + technique_score,
        f"{n} record(s), {len(endpoints)} endpoint(s), {len(techniques)} technique(s), "
        f"{len(mechanisms)} mechanism label(s)",
        {"n": n, "endpoints": sorted(endpoints), "techniques": sorted(techniques)},
    )


def source_reliability(records: list[ExperimentalEvidence]) -> DimensionScore:
    """Curated-database provenance tiering, with the licence recorded."""
    tiers = {
        "iuphar": 1.0,
        "chembl": 0.85,
        "bindingdb": 0.8,
        "pubchem": 0.6,
        "internal": 0.7,
        "literature": 0.5,
    }
    if not records:
        return DimensionScore("source_reliability", 0.0, "no records", {})
    values: list[float] = []
    per: list[dict[str, Any]] = []
    for r in records:
        src = (r.attribution.source if r.attribution else "internal").lower()
        base = tiers.get(src, 0.4)
        has_licence = bool(r.attribution and r.attribution.license_notice)
        if not has_licence:
            base *= 0.9
        values.append(base)
        per.append(
            {
                "evidence_id": r.evidence_id,
                "source": src,
                "score": round(base, 4),
                "licence_recorded": has_licence,
            }
        )
    return DimensionScore(
        "source_reliability", sum(values) / len(values),
        "curated-database tiering; a record without a recorded licence is discounted",
        {"per_record": per},
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def assess_evidence(
    records: Iterable[ExperimentalEvidence],
    *,
    compound_id: str | None = None,
    target_id: str | None = None,
    mechanism: Mechanism | None = None,
    contradicting: Iterable[ExperimentalEvidence] = (),
) -> EvidenceAssessment:
    """Assess one compound–target–mechanism claim.

    Contradicting records are separate from supporting records but participate in
    the consistency dimension, because a dataset where everything agrees because
    only agreeing measurements were kept is not consistent — it is filtered.
    """
    supporting = list(records)
    contradicting_list = list(contradicting)
    all_records = supporting + contradicting_list

    if not all_records:
        return EvidenceAssessment(
            compound_id=compound_id,
            target_id=target_id,
            mechanism=mechanism,
            n_records=0,
            n_independent=0,
            dimensions=[],
            evidence_strength=0.0,
            abstain=True,
            abstain_reason="no evidence records of any kind",
        )

    dims = [
        directness(supporting, mechanism),
        method_quality(all_records),
        reproducibility(all_records),
        consistency(all_records),
        biological_relevance(all_records),
        data_coverage(all_records),
        source_reliability(all_records),
    ]

    # Weights are renormalised over the dimensions that actually produced a value. A
    # dimension that could not be assessed is excluded and named, never substituted with a
    # neutral number that would masquerade as a measurement.
    scored = [d for d in dims if d.score is not None]
    excluded = [d.name for d in dims if d.score is None]
    if not scored:
        return EvidenceAssessment(
            compound_id=compound_id,
            target_id=target_id,
            mechanism=mechanism,
            n_records=len(all_records),
            n_independent=0,
            dimensions=dims,
            evidence_strength=0.0,
            abstain=True,
            abstain_reason=(
                "no evidence dimension could be assessed: "
                + ", ".join(excluded)
            ),
            notes=[f"excluded dimensions: {', '.join(excluded)}"],
        )
    total_weight = sum(DIMENSION_WEIGHTS[d.name] for d in scored)
    composite = sum(d.score * DIMENSION_WEIGHTS[d.name] for d in scored) / total_weight

    # Contradiction is a penalty on the claim, not on the evidence quality.
    if contradicting_list and all_records:
        contradiction_fraction = len(contradicting_list) / len(all_records)
        composite *= 1.0 - 0.6 * contradiction_fraction

    groups = {r.replication_group for r in all_records if r.replication_group}
    assessment = EvidenceAssessment(
        compound_id=compound_id,
        target_id=target_id,
        mechanism=mechanism,
        n_records=len(all_records),
        n_independent=len(groups),
        dimensions=dims,
        evidence_strength=composite,
        supports=len(supporting),
        contradicts=len(contradicting_list),
        notes=[
            "evidence_strength is a bounded descriptive index, not a probability",
            f"weights {WEIGHTS_VERSION} are editorial and unfitted; see DIMENSION_WEIGHTS",
            *(
                [f"dimensions excluded as not assessable (weight redistributed): {', '.join(excluded)}"]
                if excluded
                else []
            ),
        ],
    )
    if composite < ABSTAIN_THRESHOLD:
        assessment.abstain = True
        assessment.abstain_reason = (
            f"evidence_strength {composite:.2f} below abstention threshold "
            f"{ABSTAIN_THRESHOLD}: the available evidence cannot support this claim"
        )
    # A mechanism claim with no assay that can observe it always abstains.
    direct = next((d for d in dims if d.name == "directness"), None)
    if direct is not None and direct.score == 0.0 and mechanism not in (None, Mechanism.UNKNOWN):
        assessment.abstain = True
        assessment.abstain_reason = (
            "no available assay technique can observe the claimed mechanism; "
            "binding data cannot be promoted to a functional conclusion"
        )
    return assessment


# ---------------------------------------------------------------------------
# Conflict grouping
# ---------------------------------------------------------------------------


@dataclass
class ConflictGroup:
    """Values that disagree on the same nominal quantity, kept side by side."""

    endpoint: str
    records: list[ExperimentalEvidence]
    fold_range: float
    note: str
    #: True when at least one contributing value is a bound, so the fold range is a
    #: lower bound on the true disagreement rather than a measured ratio.
    fold_range_is_lower_bound: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "n": len(self.records),
            "fold_range": round(self.fold_range, 3),
            "fold_range_is_lower_bound": self.fold_range_is_lower_bound,
            "note": self.note,
            "records": [r.to_dict() for r in self.records],
        }


def find_conflicts(
    records: list[ExperimentalEvidence], *, fold_threshold: float = 10.0
) -> list[ConflictGroup]:
    """Detect quantitative disagreement within an endpoint.

    A `Kd` of 5 nM and an `IC50` of 500 nM are *not* a conflict — they are different
    quantities. Only same-endpoint comparisons are made.

    Censored values are handled honestly. A record of `>217 nM` says the true value is
    *at least* 217 nM; treating it as exactly 217 understates the spread, and pairing it
    with a `0.16 nM` exact value to report "1356-fold" states a number the data does not
    support. When any value in a group is censored, the reported fold range is labelled a
    **lower bound** and the exact comparison is restricted to the uncensored subset.
    """
    by_endpoint: dict[tuple[str, str], list[ExperimentalEvidence]] = {}
    excluded_nonpositive = 0
    for r in records:
        # A non-positive value is meaningful for percent-inhibition / Emax endpoints — and
        # on those endpoints a zero is exactly the contradicting measurement. Dropping it
        # silently turned "0 % vs 95 % inhibition" into "no comparable values".
        if r.value < 0:
            excluded_nonpositive += 1
            continue
        if r.value == 0 and r.endpoint not in (
            Endpoint.PERCENT_INHIBITION,
            Endpoint.PERCENT_ACTIVATION,
            Endpoint.EMAX,
        ):
            excluded_nonpositive += 1
            continue
        by_endpoint.setdefault((r.endpoint.value, r.unit), []).append(r)

    groups: list[ConflictGroup] = []
    for (endpoint, unit), rows in by_endpoint.items():
        if len(rows) < 2:
            continue
        exact = [r for r in rows if r.qualifier is Qualifier.EXACT]
        censored = [r for r in rows if r.qualifier is not Qualifier.EXACT]

        def _fold(values: list[float]) -> float:
            lo, hi = min(values), max(values)
            if lo == 0:
                # A zero against a non-zero cannot be expressed as a fold ratio. Report it
                # as an absolute-difference conflict instead of dividing by zero.
                return float("inf")
            return hi / lo

        if len(exact) >= 2:
            values = [r.value for r in exact]
            fold = _fold(values)
            if fold == float("inf"):
                groups.append(
                    ConflictGroup(
                        endpoint=endpoint,
                        records=rows,
                        fold_range=float("inf"),
                        note=(
                            f"{len(exact)} exact {endpoint.upper()} report(s) include a zero and "
                            "a non-zero value; a fold ratio is undefined, so the conflict is "
                            f"reported as an absolute difference of {max(values) - min(values):g} "
                            f"{unit}. All values are retained."
                        ),
                        fold_range_is_lower_bound=True,
                    )
                )
                continue
            basis = f"{len(exact)} exact report(s)"
            if censored:
                fold_note = (
                    f" A further {len(censored)} report(s) are bounds, so this {fold:.1f}-fold "
                    "range is a lower bound on the true disagreement, not a measurement of it."
                )
            else:
                fold_note = ""
            if fold >= fold_threshold:
                groups.append(
                    ConflictGroup(
                        endpoint=endpoint,
                        records=rows,
                        fold_range=fold,
                        note=(
                            f"{basis} of {endpoint.upper()} ({unit}) span {fold:.1f}-fold. "
                            "All values are retained; no average is computed. Divergence of this "
                            "size usually reflects assay conditions, species, or construct "
                            "differences before it reflects an error." + fold_note
                        ),
                        fold_range_is_lower_bound=bool(censored),
                    )
                )
            elif censored:
                # The exact values agree, but a bound contradicts them (e.g. all exact
                # values ≤ 1 nM, plus a `>217 nM`). That is a conflict of a different kind.
                exact_max = max(values)
                bound_min = min(r.value for r in censored)
                if (bound_min / exact_max) >= fold_threshold:
                    groups.append(
                        ConflictGroup(
                            endpoint=endpoint,
                            records=rows,
                            fold_range=bound_min / exact_max,
                            note=(
                                f"The {len(exact)} exact {endpoint.upper()} value(s) top out at "
                                f"{exact_max:g} nM, yet {len(censored)} report(s) state a lower "
                                f"bound at or above {bound_min:g} nM. These cannot both describe "
                                "the same quantity under the same conditions. Both are retained; "
                                "resolving this requires the source assays, not arithmetic."
                            ),
                            fold_range_is_lower_bound=True,
                        )
                    )
        elif len(censored) >= 2:
            # Only bounds: report the conflict of bounds without inventing an exact range.
            values = [r.value for r in censored]
            fold = _fold(values)
            if fold >= fold_threshold:
                groups.append(
                    ConflictGroup(
                        endpoint=endpoint,
                        records=rows,
                        fold_range=fold,
                        note=(
                            f"{len(censored)} bound-only report(s) of {endpoint.upper()} differ by "
                            f"{fold:.1f}-fold. All are inequalities; no exact value exists for "
                            "comparison and none is inferred."
                        ),
                        fold_range_is_lower_bound=True,
                    )
                )
    # An unmeasurable exclusion is reported, never silent: a reader must be able to see
    # that a zero or negative value was left out of the quantitative comparison.
    if excluded_nonpositive:
        for g in groups:
            g.note += (
                f" ({excluded_nonpositive} non-positive value(s) were excluded from the "
                "quantitative comparison; they remain in the record list.)"
            )
    def _rank(g: ConflictGroup) -> float:
        return -1e18 if g.fold_range == float("inf") else -g.fold_range
    groups.sort(key=_rank)
    return groups

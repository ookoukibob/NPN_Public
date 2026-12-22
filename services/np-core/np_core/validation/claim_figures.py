"""Shared validation of the residual-table claim figures.

WHY THIS MODULE EXISTS

The pytest guard (`test_verification_layer_integrity.py`) validated each restatement with its own comparison
loop, and `scripts/prove_sensitivity_guard.py` re-implemented the same comparison:

    if abs(value - EXPECTED[label]) >= 0.05:
        return True, ...

So the prover mutated the document and then judged the mutation with its OWN logic. A passing "19/19" proved
that the prover could recognise numeric changes - not that the guard the project actually runs would reject
them. Two implementations of one rule can drift, and the prover would keep reporting success while the guard
checked something else.

Both now call `find_violations()` / `discover_occurrences()` here. The prover mutates a document, calls this
function, and the guard calls the same function on the same text.

WHAT IS SHARED AND WHAT IS NOT

Shared: the claim patterns, the value comparison, span discovery and deduplication.

Not shared: where the expected values come from. The guard computes them from PostgreSQL
(`compute_expected_from_data`); the prover reads them from the guard's asserts, which is how it confirms the
guard is checking against the data rather than a stale constant. Reading them from the guard is deliberate -
it means a change to the guard's expectations is picked up rather than silently diverging.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Tolerance for the ratio figure, which is a quotient and is stated to one decimal place.
RATIO_TOLERANCE = 0.05

# The claim patterns, in the order the document states the figures.
#   (pattern, label)
# The capture group 1 holds the numeric token.
CLAIM_PATTERNS: list[tuple[str, str]] = [
    # shared rows
    (r"(\d+)\s+rows (?:are )?in both", "shared rows"),
    (r"(\d+)\s+shared", "shared rows"),
    # narrow-only
    (r"\*\*(\d+)\*\*\s+(?:are in the\s+)?narrow[- ]only", "narrow-only"),
    (r"\*\*(\d+)\*\*\s+are in the narrow set only", "narrow-only"),
    (r"(?<![\d*])(\d+)\s+narrow[- ]only", "narrow-only"),
    # broad-only
    (r"\*\*(\d+)\*\*\s+(?:in the\s+)?broad[- ]?(?:set only|only|set)", "broad-only"),
    (r"(?<![\d*])(\d+)\s+broad[- ]only", "broad-only"),
    # ratio
    (r"([\d.]+)\u00d7", "ratio"),
    # single-pattern rows
    (r"alone gives (\d+)", "single-pattern rows"),
    (r"gives (\d+)\s+rows", "single-pattern rows"),
    (r"(\d+)\s+from one pattern", "single-pattern rows"),
    # rows added by the second pattern
    (r"adds (\d+)", "rows added by the second pattern"),
    (r"(\d+)\s+from the second", "rows added by the second pattern"),
]

REQUIRED_LABELS: tuple[str, ...] = (
    "shared rows",
    "narrow-only",
    "broad-only",
    "ratio",
    "single-pattern rows",
    "rows added by the second pattern",
)


@dataclass(frozen=True)
class Occurrence:
    """One physical numeric occurrence in the document."""

    label: str
    token: str
    value: float
    span: tuple[int, int]


def flatten(text: str) -> str:
    """Whitespace-flattened text, the coordinate space both callers use."""
    return " ".join(text.split())


def _as_value(token: str) -> float:
    return float(token) if "." in token else float(int(token))


def discover_occurrences(flat: str) -> list[Occurrence]:
    """Every distinct numeric occurrence the claim patterns match, deduplicated by span.

    Two patterns may match the same physical number; a number counted twice would inflate the denominator and
    let one surviving occurrence hide behind a duplicate.
    """
    seen: dict[tuple[int, int], Occurrence] = {}
    for pattern, label in CLAIM_PATTERNS:
        for m in re.finditer(pattern, flat):
            token = m.group(1)
            if token is None:
                continue
            span = m.span(1)
            seen.setdefault(span, Occurrence(label=label, token=token,
                                             value=_as_value(token), span=span))
    return sorted(seen.values(), key=lambda o: o.span)


def find_violations(flat: str, expected: dict[str, float]) -> list[tuple[str, str, float]]:
    """Every occurrence whose stated value disagrees with `expected`.

    Returns [(label, token, expected_value)]. An empty list means the text is consistent.
    """
    violations: list[tuple[str, str, float]] = []
    for occurrence in discover_occurrences(flat):
        want = expected.get(occurrence.label)
        if want is None:
            continue
        if abs(occurrence.value - want) >= RATIO_TOLERANCE:
            violations.append((occurrence.label, occurrence.token, want))
    return violations


def missing_labels(flat: str) -> list[str]:
    """Required claim labels with no occurrence at all.

    A label that disappears from the document must be reported, not silently dropped from the checks: a
    smaller matrix that looks green is worse than a failure.
    """
    present = {o.label for o in discover_occurrences(flat)}
    return [label for label in REQUIRED_LABELS if label not in present]


def is_clean(flat: str, expected: dict[str, float]) -> bool:
    """True when every discovered occurrence matches and no required label is missing."""
    return not find_violations(flat, expected) and not missing_labels(flat)

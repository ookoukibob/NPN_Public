"""Provenance completeness — a component matrix, overall status not stronger than the weakest link.

Phase 3.8.8's provenance contract named ten items. This module makes the completeness rule executable:
each required component has a state, and the overall status cannot exceed the weakest *content-affecting*
dependency. `NOT_APPLICABLE` is excluded from the minimum (it does not weaken the result); `UNKNOWN`
weakens it because an unidentified input could change the content.
"""
from __future__ import annotations

from typing import Any, Final

__all__ = [
    "STATES",
    "WEAKEST_ORDER",
    "REQUIRED_COMPONENTS",
    "assess",
]

STATES: Final[frozenset[str]] = frozenset({
    "VERIFIED", "PARTIALLY_VERIFIED", "UNKNOWN", "NOT_APPLICABLE",
})

#: Lower is weaker. NOT_APPLICABLE is not in this order — it does not count toward the minimum.
WEAKEST_ORDER: Final[tuple[str, ...]] = (
    "UNKNOWN", "PARTIALLY_VERIFIED", "VERIFIED",
)

#: The components that can materially change output content. `overall` is the minimum over these.
REQUIRED_COMPONENTS: Final[tuple[str, ...]] = (
    "source_snapshot",        # the source identity
    "source_artifact_digest",  # a digest over the actual source bytes
    "builder_commit",          # the commit that executed
    "working_tree_clean",      # the tree was clean at build time
    "configuration",           # transformation / extraction configuration
    "dependencies",            # python, pandas, pyarrow versions
    "cache_identity",          # the cache is the source here; its identity
    "transformation_version",  # implementation of the rules
    "schema_version",          # structural contract
    "semantic_contract_version",  # meaning contract
    "artifact_digest",         # the final artifact's digest
)


def assess(components: dict[str, str]) -> dict[str, Any]:
    """Return {components, status, weakest, unknown_components}.

    Raises ValueError on a state outside STATES, so an unrecognised state cannot silently pass.
    """
    bad = {k: v for k, v in components.items() if v not in STATES}
    if bad:
        raise ValueError(f"states outside the vocabulary: {bad}")

    required = {}
    for name in REQUIRED_COMPONENTS:
        required[name] = components.get(name, "UNKNOWN")

    # NOT_APPLICABLE is excluded from the minimum.
    contributing = {k: v for k, v in required.items() if v != "NOT_APPLICABLE"}
    if not contributing:
        status = "NOT_APPLICABLE"
        weakest = "NOT_APPLICABLE"
    else:
        weakest = min(contributing.values(), key=WEAKEST_ORDER.index)
        status = weakest

    unknown = sorted(k for k, v in required.items() if v == "UNKNOWN")
    partial = sorted(k for k, v in required.items() if v == "PARTIALLY_VERIFIED")

    return {
        "components": required,
        "status": status,
        "weakest": weakest,
        "unknown_components": unknown,
        "partial_components": partial,
    }

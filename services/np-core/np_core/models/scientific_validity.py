"""Explicit target-level holds for known scientific label-integrity defects.

These are conservative, reviewable serving gates, not permanent target exclusions.
The source finding is docs/validation/label-integrity-finding.md. Holds cover the two
current adapters whose target-specific training inputs consume the affected labels:
SEA reference ligand sets and the boosted classifier's supervised labels.

A hold must not be removed until corrected source annotations, a rebuilt dataset,
retrained artifacts, and independent validation exist.
"""

from __future__ import annotations

from typing import Final

SCIENTIFIC_VALIDITY_ISSUE: Final[str] = "C3_LABEL_INTEGRITY"
ENSEMBLE_META_MODEL_ISSUE: Final[str] = "C3_LABEL_INTEGRITY_META_MODEL"
BLOCKED_MODEL_IDS: Final[frozenset[str]] = frozenset(
    {"sea_lite", "boosted_target_clf"}
)

# (contaminated positive-labelled measurements, total measurements in that target's
# trained frame), transcribed from docs/validation/label-integrity-finding.md §4.
#
# Phase 3.3.8: four of these ids were transcribed without their `_HUMAN` suffix, so the hold
# matched no target in the registry or the activity table and the affected targets remained
# fully served — `TGT_PDE4A_HUMAN` returned boosted=1.0 while nominally "held". The ids below
# are the ones the source document and `data/targets/cns_targets.json` actually use, and
# `test_scientific_validity.py` now asserts every id resolves in the registry.
TARGET_LABEL_CONTAMINATION: Final[dict[str, tuple[int, int]]] = {
    "TGT_NTRK2_HUMAN": (614, 1000),
    "TGT_NTRK1_HUMAN": (421, 977),
    "TGT_HCRTR2_HUMAN": (350, 998),
    "TGT_GPR55_HUMAN": (237, 989),
    "TGT_TAAR1_HUMAN": (181, 995),
    "TGT_HCRTR1_HUMAN": (105, 1000),
    "TGT_PDE4A_HUMAN": (2, 973),
    "TGT_GRIN2B_HUMAN": (1, 990),
}
BLOCKED_TARGET_IDS: Final[tuple[str, ...]] = tuple(sorted(TARGET_LABEL_CONTAMINATION))

TARGET_LABEL_INTEGRITY_LIMITATION: Final[str] = (
    "Target-specific predictions are withheld for "
    + ", ".join(BLOCKED_TARGET_IDS)
    + " because the C3 label-integrity audit found source-declared inactive measurements "
    "included among positive-labelled training evidence. Holds apply to SEA ligand-set and "
    "boosted classifier outputs and remain until corrected annotations, rebuilt datasets, "
    "retrained artifacts, and independent validation are available. "
    "See docs/validation/label-integrity-finding.md."
)


def scientific_validity_issue_for(model_id: str, target_id: str) -> str | None:
    """Return the active scientific hold for a model-target pair, if one applies."""
    if model_id in BLOCKED_MODEL_IDS and target_id in TARGET_LABEL_CONTAMINATION:
        return SCIENTIFIC_VALIDITY_ISSUE
    return None

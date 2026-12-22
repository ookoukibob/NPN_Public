"""Evidence Semantic Remediation — Phase 3.9.4 (read-only over frozen inputs).

This package provides versioned, reproducible derived artifacts and typed semantics for:

* G-04 endpoint classification (canonical prediction; raw casing preserved);
* G-05 text/comment inventory (verbatim preservation; explicit epistemic status);
* G-06 pA2 independent review (all raw pA2 records; no automatic conversion);
* molecular identity remediation states using the existing Layer A index/resolver;
* deterministic controlled-vocabulary assay metadata extraction with per-field provenance;
* real-data pairwise comparability evaluation;
* a task-specific training qualification framework that never grants training qualification.

All outputs are derived, versioned and read-only over the frozen cache, frozen candidate and
persisted identity index. No model is trained, no candidate is overwritten, no database is
written.
"""
from __future__ import annotations

from .models import (
    REMEDIATION_VERSION,
    ENDPOINT_CLASSIFICATION_VERSION,
    TEXT_SEMANTICS_VERSION,
    PA2_REVIEW_VERSION,
    IDENTITY_REMEDIATION_VERSION,
    ASSAY_EXTRACTION_VERSION,
    COMPARABILITY_EVAL_VERSION,
    QUALIFICATION_FRAMEWORK_VERSION,
)

__all__ = [
    "REMEDIATION_VERSION",
    "ENDPOINT_CLASSIFICATION_VERSION",
    "TEXT_SEMANTICS_VERSION",
    "PA2_REVIEW_VERSION",
    "IDENTITY_REMEDIATION_VERSION",
    "ASSAY_EXTRACTION_VERSION",
    "COMPARABILITY_EVAL_VERSION",
    "QUALIFICATION_FRAMEWORK_VERSION",
]

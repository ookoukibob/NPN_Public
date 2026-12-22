"""Evidence Validation — Phase 3.9.5 (read-only over frozen inputs).

Separates three scientific judgments that Phase 3.9.4 found conflated:

* Assay Context Comparability (context only; no chemical identity claim);
* Molecular Identity Compatibility (exact/related/unknown/mismatch, using existing resolver state);
* Evidence Pair Admissibility (context + identity + measurement + provenance + intended use).

Also provides identity full-population audit models, extraction validation metrics (only from
independent labels), pA2 review queue helpers and qualification gate testing helpers.

No model training, no qualification grant, no frozen asset mutation.
"""
from __future__ import annotations

from .models import (
    VALIDATION_VERSION,
    COMPARABILITY_V2_RULE_VERSION,
    IDENTITY_RESOLUTION_V1_VERSION,
    EXTRACTION_VALIDATION_VERSION,
    QUALIFICATION_GATE_VALIDATION_VERSION,
    PA2_ADJUDICATION_VERSION,
    ContextComparabilityState,
    IdentityCompatibilityState,
    PairAdmissibilityState,
    ComparabilityV2Decision,
    IdentityResolutionRecord,
    FieldMetric,
)

__all__ = [
    "VALIDATION_VERSION",
    "COMPARABILITY_V2_RULE_VERSION",
    "IDENTITY_RESOLUTION_V1_VERSION",
    "EXTRACTION_VALIDATION_VERSION",
    "QUALIFICATION_GATE_VALIDATION_VERSION",
    "PA2_ADJUDICATION_VERSION",
    "ContextComparabilityState",
    "IdentityCompatibilityState",
    "PairAdmissibilityState",
    "ComparabilityV2Decision",
    "IdentityResolutionRecord",
    "FieldMetric",
]

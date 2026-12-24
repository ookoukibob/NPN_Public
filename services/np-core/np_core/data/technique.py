"""Evidence-first assay technique and endpoint-capability contract.

A ChEMBL ``assay_type`` code says only whether an assay was classified as binding
(``B``) or functional (``F``).  It does not name the experimental technique:
"binding" is not "filtration", and "functional" is not "phenotypic".  A prior
converter inferred ``FILTER_BINDING`` for every B assay and ``PHENOTYPIC`` for
every F assay whose description lacked a recognised keyword.  Both were
over-inferences.

This module therefore separates two facts:

* ``assay_modality`` (from the raw ``assay_type`` code) is a source annotation;
* ``technique`` is returned ONLY when the assay description (or another explicit
  source field) names the method.  Otherwise the technique is ``UNKNOWN`` and
  ``technique_basis`` says which evidence was<｜place▁holder▁no▁68｜>checked.

The keyword rules are deliberately narrow and auditable.  A keyword hit that is
ambiguous (for example "filter" in "filter binding" AND "filtration assay" is
fine, but "radio" alone is not enough to say radioligand displacement) stays
UNKNOWN rather than guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

from ..evidence.model import AssayTechnique

__all__ = [
    "TECHNIQUE_CLASSIFIER_VERSION",
    "TECHNIQUE_RULES",
    "TechniqueDecision",
    "classify_technique",
    "parser_supported_endpoints",
    "ACQUISITION_DEFAULT_ENDPOINTS",
    "CANDIDATE_STAGE_ENDPOINT_FILTER",
]

TECHNIQUE_CLASSIFIER_VERSION: Final[str] = "npn-technique-evidence-1.0.0"

#: The acquisition default. Kept identical to the historical builder so this phase
#: never silently widens what is fetched.
ACQUISITION_DEFAULT_ENDPOINTS: tuple[str, ...] = ("Ki", "Kd", "IC50", "EC50")

#: The candidate stage deliberately applies no endpoint filter of its own.
CANDIDATE_STAGE_ENDPOINT_FILTER: Final[str] = "none"

#: Ordered keyword rules over the source assay_description. The first match wins.
#: Each rule must name a method, not merely a modality.
TECHNIQUE_RULES: tuple[tuple[AssayTechnique, tuple[str, ...], str], ...] = (
    (
        AssayTechnique.RADIOLIGAND_BINDING,
        ("radioligand", "radioligand displacement", "radioligand binding", "radioligand competition"),
        "explicit radioligand method in assay description",
    ),
    (
        AssayTechnique.FILTER_BINDING,
        ("filter binding", "filtration binding", "filter assay", "filtration assay", "filter-based binding"),
        "explicit filter/filtration method in assay description",
    ),
    (
        AssayTechnique.SPA_BINDING,
        ("scintillation proximity", "spa binding", "scintillation proximity assay"),
        "explicit SPA method in assay description",
    ),
    (
        AssayTechnique.FRET_BINDING,
        ("fret", " fluorescence resonance energy transfer", "time-resolved fret", "traceless"),
        "explicit FRET method in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_CAMP,
        ("camp", "cyclic amp", "cyclic adenosine monophosphate"),
        "explicit cAMP readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_CALCIUM,
        ("calcium", "ca2+", "ca(2+)", "fluo-4", "fluo4"),
        "explicit calcium readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_ARRESTIN,
        ("arrestin", "beta-arrestin", "β-arrestin"),
        "explicit arrestin readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_GTP_GAMMA_S,
        ("gtp", "gtpγs", "gtp gamma s", "gtpgammas", "[35s]gtp"),
        "explicit GTP-binding readout in assay description",
    ),
    (
        AssayTechnique.ELECTROPHYSIOLOGY,
        ("electrophysiolog", "patch clamp", "patch-clamp", "voltage clamp", "whole-cell"),
        "explicit electrophysiology method in assay description",
    ),
    (
        AssayTechnique.TRANSPORTER_UPTAKE,
        ("uptake", "transporter uptake", "reuptake"),
        "explicit uptake readout in assay description",
    ),
    (
        AssayTechnique.TRANSPORTER_RELEASE,
        ("release", "efflux", "transporter release"),
        "explicit release/efflux readout in assay description",
    ),
)

@dataclass(frozen=True)
class TechniqueDecision:
    technique: AssayTechnique
    basis: str
    matched_rule: str | None = None


def _norm(text: Any) -> str:
    return " ".join(str(text or "").lower().replace("\u00a0", " ").split())


def _cue_is_negated(desc: str, start: int) -> bool:
    prefix = desc[max(0, start - 28):start]
    return bool(_NEGATION_PREFIX.search(prefix))


_NEGATION_PREFIX = re.compile(
    r"\b(?:not|no|without|non)\b[\w\s-]{0,18}$", re.IGNORECASE
)


def classify_technique(activity: dict[str, Any]) -> TechniqueDecision:
    """Classify an assay technique, or return UNKNOWN with an explicit basis.

    The assay_type code is never sufficient to name a technique.  A direct
    method phrase in the description is required.  When no rule fires the result
    is ``AssayTechnique.UNKNOWN`` — never ``FILTER_BINDING``/``PHENOTYPIC`` by
    default.
    """
    desc = _norm(activity.get("assay_description"))
    if not desc:
        return TechniqueDecision(
            AssayTechnique.UNKNOWN,
            "no_assay_description: technique cannot be inferred from assay_type alone",
        )
    for technique, cues, basis in TECHNIQUE_RULES:
        for cue in cues:
            idx = desc.find(cue)
            if idx < 0:
                continue
            if technique is AssayTechnique.FRET_BINDING and cue.strip() == "fret":
                # Avoid matching substring inside unrelated words such as "freight".
                if not re.search(r"\bfret\b", desc):
                    continue
            if _cue_is_negated(desc, idx):
                continue
            return TechniqueDecision(technique, basis, cue)
    return TechniqueDecision(
        AssayTechnique.UNKNOWN,
        "no_explicit_method_phrase_in_assay_description",
    )


def _standard_type_map() -> dict[str, Any]:
    from .chembl import STANDARD_TYPE_MAP

    return dict(STANDARD_TYPE_MAP)


def parser_supported_endpoints() -> list[str]:
    """Return the endpoint labels the parser can map, derived from the live map.

    This is a derived capability list, not the acquisition list.  The acquisition
    filter is narrower (Ki/Kd/IC50/EC50) and is declared separately in the manifest.
    """
    # Imported lazily to avoid a circular import: chembl imports this module for
    # the technique classifier, and the parser map lives in chembl.
    from .chembl import STANDARD_TYPE_MAP

    return sorted(STANDARD_TYPE_MAP)

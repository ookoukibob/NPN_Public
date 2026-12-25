"""Evidence-first assay technique and endpoint-capability contract.

A ChEMBL ``assay_type`` code says only whether an assay was classified as binding
(``B``) or functional (``F``).  It does not name the experimental technique:
"binding" is not "filtration", and "functional" is not "phenotypic".  A prior
converter inferred ``FILTER_BINDING`` for every B assay and ``PHENOTYPIC`` for
every F assay whose description lacked a recognised keyword.  Both were
over-inferences.

This module separates two facts:

* ``assay_modality`` (from the raw ``assay_type`` code) is a source annotation;
* ``technique`` is returned ONLY when the assay description names the method.
  Otherwise the technique is ``UNKNOWN`` and ``technique_basis`` says why.

The rules are deliberately narrow, boundary-aware and auditable.  Conflicting
technique cues in the same description produce ``UNKNOWN`` rather than selecting
the first rule.  A keyword hit is not evidence of a method when it is negated.
No keyword list expansion is used to chase coverage.

``PHENOTYPIC`` has no trusted explicit method phrase in this corpus and is
therefore declared unsupported rather than guessed from modality or a vague
word such as "phenotype".  Every other enum has an explicit, tested rule.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

from ..evidence.model import AssayTechnique

__all__ = [
    "TECHNIQUE_CLASSIFIER_VERSION",
    "TECHNIQUE_RULES",
    "SUPPORTED_TECHNIQUES",
    "UNSUPPORTED_TECHNIQUES",
    "TechniqueDecision",
    "classify_technique",
    "parser_supported_endpoints",
    "ACQUISITION_DEFAULT_ENDPOINTS",
    "CANDIDATE_STAGE_ENDPOINT_FILTER",
]

TECHNIQUE_CLASSIFIER_VERSION: Final[str] = "npn-technique-evidence-2.0.0"

#: The acquisition default. Kept identical to the historical builder so this phase
#: never silently widens what is fetched.
ACQUISITION_DEFAULT_ENDPOINTS: tuple[str, ...] = ("Ki", "Kd", "IC50", "EC50")

#: The candidate stage deliberately applies no *additional* endpoint filter of its own.
#: This does not describe source acquisition coverage; see the manifest endpoint contract.
CANDIDATE_STAGE_ENDPOINT_FILTER: Final[str] = "none"

#: Ordered keyword-rule table.  Patterns are regular expressions evaluated with
#: word/boundary guards, not substring `in` tests.  Each rule names a method or
#: readout, never merely a modality.  The order is only a deterministic tie-breaker
#: when the same technique matches more than one cue; conflicting techniques are
#: resolved to UNKNOWN.
TECHNIQUE_RULES: tuple[tuple[AssayTechnique, tuple[str, ...], str], ...] = (
    (
        AssayTechnique.RADIOLIGAND_BINDING,
        (
            r"\bradioligand\b",
            r"\bradioligand\s+(?:displacement|binding|competition)\b",
        ),
        "explicit radioligand method in assay description",
    ),
    (
        AssayTechnique.FILTER_BINDING,
        (
            r"\bfilter\s+binding\b",
            r"\bfiltration\s+binding\b",
            r"\bfilter\s+assay\b",
            r"\bfiltration\s+assay\b",
            r"\bfilter[-\s]based\s+binding\b",
        ),
        "explicit filter/filtration method in assay description",
    ),
    (
        AssayTechnique.SPA_BINDING,
        (
            r"\bscintillation\s+proximity(?:\s+assay)?\b",
            r"\bspa\s+binding\b",
            r"\bspa\s+assay\b",
        ),
        "explicit SPA method in assay description",
    ),
    (
        AssayTechnique.FRET_BINDING,
        (
            r"\bfret\b",
            r"\bfluorescence\s+resonance\s+energy\s+transfer\b",
            r"\btime[-\s]?resolved\s+fret\b",
        ),
        "explicit FRET method in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_CAMP,
        (
            r"\bcamp\b",
            r"\bcyclic\s+amp\b",
            r"\bcyclic\s+adenosine\s+monophosphate\b",
        ),
        "explicit cAMP readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_CALCIUM,
        (
            r"\bcalcium\b",
            r"(?<![a-z0-9])ca\s*\(?2\+\)?(?![a-z0-9])",
            r"\bfluo[-\s]?4\b",
        ),
        "explicit calcium readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_GCAMP,
        (
            r"\bgcamp\b",
            r"\bg\s*[-\s]\s*camp\b",
            r"\bgcamp\d+\b",
        ),
        "explicit GCaMP readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_ARRESTIN,
        (
            r"\barrestin\b",
            r"\bbeta[-\s]?arrestin\b",
            r"β[-\s]?arrestin",
        ),
        "explicit arrestin readout in assay description",
    ),
    (
        AssayTechnique.FUNCTIONAL_GTP_GAMMA_S,
        (
            r"\bgtp\b",
            r"\bgtp\s*γ\s*s\b",
            r"\bgtp\s*gamma\s*s\b",
            r"\bgtpgammas\b",
        ),
        "explicit GTP-binding readout in assay description",
    ),
    (
        AssayTechnique.ELECTROPHYSIOLOGY,
        (
            r"\belectrophysiolog\w*\b",
            r"\bpatch[-\s]?clamp\b",
            r"\bvoltage[-\s]?clamp\b",
            r"\bwhole[-\s]?cell\b",
        ),
        "explicit electrophysiology method in assay description",
    ),
    (
        AssayTechnique.TRANSPORTER_UPTAKE,
        (
            r"\buptake\b",
            r"\breuptake\b",
            r"\btransporter\s+uptake\b",
        ),
        "explicit uptake readout in assay description",
    ),
    (
        AssayTechnique.TRANSPORTER_RELEASE,
        (
            r"\brelease\b",
            r"\befflux\b",
            r"\btransporter\s+release\b",
        ),
        "explicit release/efflux readout in assay description",
    ),
    (
        AssayTechnique.ENZYME_ACTIVITY,
        (
            r"\benzyme\s+activity\b",
            r"\benzymatic\s+activity\b",
            r"\benzyme\s+activity\s+assay\b",
        ),
        "explicit enzyme activity readout in assay description",
    ),
)

#: Enums with a trustworthy explicit-phrase rule in this classifier.
SUPPORTED_TECHNIQUES: Final[frozenset[AssayTechnique]] = frozenset(
    {technique for technique, _cues, _basis in TECHNIQUE_RULES}
)
#: Enums without a trusted explicit-phrase rule. They are never guessed.
UNSUPPORTED_TECHNIQUES: Final[frozenset[AssayTechnique]] = frozenset(
    set(AssayTechnique) - SUPPORTED_TECHNIQUES - {AssayTechnique.UNKNOWN}
)

_COMPILED_RULES: tuple[tuple[AssayTechnique, tuple[re.Pattern[str], ...], str], ...] = tuple(
    (technique, tuple(re.compile(cue, re.IGNORECASE) for cue in cues), basis)
    for technique, cues, basis in TECHNIQUE_RULES
)

_NEGATION_PREFIX = re.compile(
    r"\b(?:not|no|without|non|never|neither|nor)\b[\w\s\-/]{0,24}$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TechniqueDecision:
    technique: AssayTechnique
    basis: str
    matched_rule: str | None = None


def _norm(text: Any) -> str:
    return " ".join(str(text or "").lower().replace("\u00a0", " ").split())


def _cue_is_negated(desc: str, start: int) -> bool:
    prefix = desc[max(0, start - 36):start]
    return bool(_NEGATION_PREFIX.search(prefix))


def classify_technique(activity: dict[str, Any]) -> TechniqueDecision:
    """Classify an assay technique, or return UNKNOWN with an explicit basis.

    The assay_type code is never sufficient to name a technique.  A direct
    method phrase in the description is required.  When no rule fires the result
    is ``AssayTechnique.UNKNOWN`` — never ``FILTER_BINDING``/``PHENOTYPIC`` by
    default.  When two different techniques are explicitly named in the same
    description, the result is UNKNOWN with an ambiguity basis rather than the
    first matching rule.
    """
    desc = _norm(activity.get("assay_description"))
    if not desc:
        return TechniqueDecision(
            AssayTechnique.UNKNOWN,
            "no_assay_description: technique cannot be inferred from assay_type alone",
        )

    hits: list[tuple[AssayTechnique, str, str]] = []
    for technique, patterns, basis in _COMPILED_RULES:
        for pattern in patterns:
            match = pattern.search(desc)
            if match is None:
                continue
            if _cue_is_negated(desc, match.start()):
                continue
            if technique is AssayTechnique.FUNCTIONAL_CALCIUM and re.search(r"\bgcamp\d*\b|\bg\s*-?\s*camp\b", desc):
                # A GCaMP indicator is a genetically encoded calcium reporter;
                # naming the indicator is more specific than the generic ion.
                continue
            hits.append((technique, basis, pattern.pattern))
            break

    distinct = sorted({hit[0].value for hit in hits})
    if not distinct:
        return TechniqueDecision(
            AssayTechnique.UNKNOWN,
            "no_explicit_method_phrase_in_assay_description",
        )
    if len(distinct) > 1:
        return TechniqueDecision(
            AssayTechnique.UNKNOWN,
            "ambiguous_conflicting_technique_cues:" + ",".join(distinct),
            "conflicting:" + ",".join(distinct),
        )
    technique = hits[0][0]
    return TechniqueDecision(technique, hits[0][1], hits[0][2])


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

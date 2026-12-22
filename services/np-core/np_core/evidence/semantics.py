"""Explicit semantic helpers separating assay modality, functional effect and mechanism.

The pre-3.9.1 converter had one `mechanism` field doing three jobs: target-class
annotation, binding/functional modality and source action label. These helpers keep the
three ideas separate and make the fallback vocabulary explicit (`unknown` never silently
means a functional class).
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "AUTHORITATIVE_TARGET_FAMILIES",
    "ASSAY_TYPE_MODALITY",
    "FUNCTIONAL_EFFECT_BY_ACTION",
    "MECHANISM_MAPPING_VERSION",
    "MECHANISM_SCOPES",
    "action_type_text",
    "assay_modality_for",
    "functional_effect_for",
    "mechanism_scope_for",
    "target_family_or_unknown",
    "is_functional_effect_record",
]

#: Version of the target-family/action normalization rules. A rule change must move
#: this string and the candidate semantic/transformation versions together.
MECHANISM_MAPPING_VERSION: str = "cns-mechanism-mapping-1.3.0"

#: Closed vocabulary for how a record's `mechanism` value may be used.
#:  * functional_effect_supported   - functional assay with an explicit source-supported effect
#:  * functional_effect_unknown     - functional assay whose effect is explicitly unknown
#:  * binding_observation           - binding-category observation with no functional claim
#:  * source_action_annotation_only - a source action annotation attached to a binding assay;
#:                                    it is not an effect demonstrated by that assay
#:  * unclassified                  - legacy record or modality/effect not recorded/assessed
MECHANISM_SCOPES: frozenset[str] = frozenset({
    "functional_effect_supported",
    "functional_effect_unknown",
    "binding_observation",
    "source_action_annotation_only",
    "unclassified",
})

#: ChEMBL assay_type code -> modality name. Unknown/missing stays explicit `unknown`.
ASSAY_TYPE_MODALITY: dict[str, str] = {
    "B": "binding",
    "F": "functional",
    "A": "adme",
    "T": "toxicity",
    "P": "physicochemical",
    "U": "unknown",
}

#: Direct source action annotation -> functional-effect vocabulary. This is only
#: populated for assays whose modality is `functional`; a binding measurement never
#: acquires a functional-effect claim from its assay descriptor alone.
FUNCTIONAL_EFFECT_BY_ACTION: dict[str, str] = {
    "AGONIST": "agonist",
    "PARTIAL AGONIST": "partial_agonist",
    "ANTAGONIST": "antagonist",
    "INVERSE AGONIST": "inverse_agonist",
    "POSITIVE ALLOSTERIC MODULATOR": "positive_allosteric_modulator",
    "NEGATIVE ALLOSTERIC MODULATOR": "negative_allosteric_modulator",
    "ALLOSTERIC MODULATOR": "allosteric_modulator_unspecified",
    "ACTIVATOR": "activator",
    "BLOCKER": "blocker",
    "OPENER": "opener",
    "INHIBITOR": "inhibitor",
    "SUBSTRATE": "substrate",
    "RELEASER": "releaser",
}


def action_type_text(value: Any) -> str | None:
    """Return the source action_type text verbatim (unwrapped if the API used a dict).

    The value is deliberately not uppercased or stripped: the original source spelling
    belongs in `source_action_type`. Parsing sites normalize separately.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    if isinstance(value, dict):
        for key in ("action_type", "value", "name", "label"):
            inner = value.get(key)
            if isinstance(inner, str) and inner != "":
                return inner
        return None
    text = str(value)
    return text if text != "" else None


def assay_modality_for(assay_type_raw: Any) -> str:
    """Map raw ChEMBL assay_type to a closed modality vocabulary.

    Missing or unrecognised codes become `unknown`; they are never guessed to be
    binding or functional.
    """
    code = "" if assay_type_raw is None else str(assay_type_raw).strip().upper()
    return ASSAY_TYPE_MODALITY.get(code, "unknown")


def functional_effect_for(action_type_raw: str | None, assay_modality: str) -> str | None:
    """Return a source-supported functional effect only for verified functional assays.

    - non-functional modalities: `None` (not assessed; never inferred from binding);
    - functional assay with no/unrecognised source action: `"unknown"`;
    - functional assay with recognised action: the normalised action effect.
    """
    if assay_modality != "functional":
        return None
    if not action_type_raw:
        return "unknown"
    action = action_type_raw.strip().upper()
    if not action:
        return "unknown"
    return FUNCTIONAL_EFFECT_BY_ACTION.get(action, "unknown")


#: Families declared by the authoritative CNS target registry (cns-targets-v1). Any
#: other string supplied by a caller is treated as unknown, never guessed at.
AUTHORITATIVE_TARGET_FAMILIES = frozenset({
    "gpcr", "ion_channel", "transporter", "enzyme", "kinase",
    "nuclear_receptor", "other",
})


def target_family_or_unknown(value: Any) -> str:
    """Normalise an authoritative registry family; unknown stays explicit unknown.

    Any value outside the registry's declared family vocabulary is mapped to
    `unknown` rather than passed through or guessed from a target name.
    """
    if value is None:
        return "unknown"
    text = str(value).strip().lower()
    if text not in AUTHORITATIVE_TARGET_FAMILIES:
        return "unknown"
    return text


#: Functional-class mechanism values that describe an effect measured by a functional assay.
#: Binding-source annotations are never allowed to become a functional-effect claim through
#: these values unless the row's `functional_effect` also supports it.
FUNCTIONAL_EFFECT_MECHANISMS: frozenset[str] = frozenset({
    "agonist", "partial_agonist", "antagonist", "inverse_agonist",
    "positive_allosteric_modulator", "negative_allosteric_modulator",
    "allosteric_modulator_unspecified",
    "transporter_substrate", "transporter_inhibitor", "transporter_releaser",
    "channel_blocker", "channel_opener",
    "enzyme_inhibitor", "enzyme_substrate",
})


def is_functional_effect_record(record: Any) -> bool:
    """True only for a record whose `mechanism` is a demonstrated functional effect.

    Single shared eligibility rule for active aggregation/label consumers: functional assay with
    an explicit source-supported effect, and a mechanism that is neither `unknown` nor
    `binding_only`. A binding source annotation, a functional assay with unknown effect and a
    legacy/unclassified record are all excluded. Accepts an object with the four semantic
    attributes (an `ExperimentalEvidence`) or a mapping with the same names.
    """
    if isinstance(record, dict):
        def get(name: str) -> Any:
            return record.get(name)
    else:
        def get(name: str) -> Any:
            return getattr(record, name, None)
    scope = mechanism_scope_for(
        assay_modality=get("assay_modality"),
        functional_effect=get("functional_effect"),
        mechanism=get("mechanism"),
        source_action_type=get("source_action_type"),
    )
    mechanism = get("mechanism")
    if not isinstance(mechanism, str):
        mechanism = getattr(mechanism, "value", None)
    value = (mechanism or "").strip().lower()
    return scope == "functional_effect_supported" and value not in ("", "unknown", "binding_only")


def mechanism_scope_for(
    *,
    assay_modality: str | None,
    functional_effect: str | None,
    mechanism: str | None,
    source_action_type: str | None,
) -> str:
    """Classify the evidential scope of a record's mechanism/action label.

    This is the single rule consumers use to decide whether `mechanism` can be read as a
    functional effect of the assay or only as a source annotation attached to a binding
    observation. Legacy records with no modality/effect metadata stay `unclassified`: they do
    not silently acquire a functional interpretation.
    """
    modality = (assay_modality or "").strip().lower()
    effect = functional_effect
    mech = (mechanism or "").strip().lower()
    if modality == "functional":
        if effect and effect != "unknown":
            return "functional_effect_supported"
        return "functional_effect_unknown"
    if modality == "binding":
        if mech == "binding_only":
            return "binding_observation"
        if source_action_type:
            return "source_action_annotation_only"
        return "binding_observation"
    return "unclassified"

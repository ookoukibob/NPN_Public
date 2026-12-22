"""Measurement semantics helpers for Evidence Contract v1.

This module maps the existing ChEMBL parser output (``np_core.data.chembl.parse_measurement``)
into the contract's Layer 1 parsed observation and Layer 2 normalized measurement. It does not
re-implement endpoint, relation, unit or log-transform rules; it exposes the parser's decisions
with explicit provenance and applies the contract's semantic-class, pA2 and censoring rules.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from ..data.chembl import Measurement, _text
from ..evidence.semantics import action_type_text
from .contract import (
    Interval,
    LogParse,
    MEASUREMENT_NORMALIZATION_VERSION,
    MeasurementEndpoint,
    MeasurementScale,
    MeasurementSemanticClass,
    NormalizationStatus,
    NormalizationStep,
    NormalizedMeasurement,
    NumericParse,
    PA2Observation,
    ParsedObservation,
    QualifierValue,
    RelationParse,
    _CONCENTRATION_ENDPOINTS,
    _ENDPOINT_CLASS,
    _KINETIC_ENDPOINTS,
    _PERCENT_ENDPOINTS,
    _raw_text,
)

_ENDPOINT_BY_VALUE: dict[str, MeasurementEndpoint] = {
    e.value: e for e in MeasurementEndpoint
}
_CONTRACT_QUARANTINE_ENDPOINTS = frozenset({
    MeasurementEndpoint.OTHER,
    MeasurementEndpoint.UNKNOWN,
})
_UNSUPPORTED_QUARANTINE_ENDPOINTS = frozenset({
    MeasurementEndpoint.KON,
    MeasurementEndpoint.KOFF,
    MeasurementEndpoint.KINACT,
    MeasurementEndpoint.T_HALF,
    MeasurementEndpoint.HILL_SLOPE,
    MeasurementEndpoint.POTENCY,
    MeasurementEndpoint.UPTAKE_INHIBITION,
})


def _endpoint(value: Any) -> MeasurementEndpoint | None:
    if value is None:
        return None
    raw = value.value if hasattr(value, "value") else str(value)
    return _ENDPOINT_BY_VALUE.get(raw)


def _qualifier(value: Any) -> QualifierValue | None:
    if value is None:
        return None
    raw = value.value if hasattr(value, "value") else str(value)
    return QualifierValue(raw)


def _int_status(value: Any) -> tuple[int | None, str]:
    if value is None or value == "":
        return None, "absent"
    try:
        return int(value), "ok"
    except (TypeError, ValueError):
        return None, "not_parseable"


def _float_status(value: Any) -> tuple[float | None, str]:
    if value is None or value == "":
        return None, "absent"
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None, "not_parseable"
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None, "not_parseable"
    return parsed, "ok"


def build_parsed_observation(
    activity: dict[str, Any], measurement: Measurement
) -> ParsedObservation:
    """Layer 1: exactly what the parser read from the raw payload, before normalisation."""
    numeric = measurement.numeric
    relation = measurement.relation
    potential_duplicate, pd_status = _int_status(activity.get("potential_duplicate"))
    pchembl, pchembl_status = _float_status(activity.get("pchembl_value"))
    return ParsedObservation(
        activity_id=str(activity.get("activity_id")),
        raw_standard_type=_raw_text(activity.get("standard_type")),
        raw_type=_raw_text(activity.get("type")),
        raw_standard_value=_raw_text(activity.get("standard_value")),
        raw_standard_units=_raw_text(activity.get("standard_units")),
        raw_standard_relation=_raw_text(activity.get("standard_relation")),
        raw_relation=_raw_text(activity.get("relation")),
        raw_value=_raw_text(activity.get("value")),
        raw_units=_raw_text(activity.get("units")),
        raw_standard_upper_value=_raw_text(activity.get("standard_upper_value")),
        raw_upper_value=_raw_text(activity.get("upper_value")),
        raw_standard_text_value=_raw_text(activity.get("standard_text_value")),
        raw_text_value=_raw_text(activity.get("text_value")),
        raw_activity_comment=_raw_text(activity.get("activity_comment")),
        raw_data_validity_comment=_raw_text(activity.get("data_validity_comment")),
        raw_assay_type=_raw_text(activity.get("assay_type")),
        raw_assay_description=_raw_text(activity.get("assay_description")),
        raw_assay_chembl_id=_raw_text(activity.get("assay_chembl_id")),
        raw_action_type=action_type_text(activity.get("action_type")),
        raw_target_chembl_id=_raw_text(activity.get("target_chembl_id")),
        raw_target_organism=_raw_text(activity.get("target_organism")),
        raw_target_pref_name=_raw_text(activity.get("target_pref_name")),
        raw_assay_variant_mutation=_raw_text(activity.get("assay_variant_mutation")),
        raw_assay_variant_accession=_raw_text(activity.get("assay_variant_accession")),
        raw_bao_label=_raw_text(activity.get("bao_label")),
        raw_bao_endpoint=_raw_text(activity.get("bao_endpoint")),
        raw_potential_duplicate=potential_duplicate,
        raw_potential_duplicate_status=pd_status,  # type: ignore[arg-type]
        raw_pchembl_value=pchembl,
        raw_pchembl_value_status=pchembl_status,  # type: ignore[arg-type]
        raw_molecule_chembl_id=_raw_text(activity.get("molecule_chembl_id")),
        raw_parent_molecule_chembl_id=_raw_text(activity.get("parent_molecule_chembl_id")),
        raw_canonical_smiles=_raw_text(activity.get("canonical_smiles")),
        raw_document_chembl_id=_raw_text(activity.get("document_chembl_id")),
        raw_record_id=_raw_text(activity.get("record_id")),
        raw_src_id=_raw_text(activity.get("src_id")),
        numeric_parse=NumericParse(
            raw=numeric.raw,
            status=numeric.status,  # type: ignore[arg-type]
            decimal_value=numeric.value,
        ),
        relation_parse=RelationParse(
            raw=relation.raw,
            outcome=relation.outcome,
            source_field=relation.source_field,
            qualifier=_qualifier(relation.qualifier),
        ),
        log_parse=LogParse(
            log_form=measurement.log_form,
            declared_unit=measurement.log_declared_unit,
            label=measurement.log_label,
            exponent_raw=measurement.exponent_raw,
            exponent=measurement.exponent,
        ),
        endpoint_raw=_raw_text(activity.get("standard_type")),
        endpoint_parsed=_endpoint(measurement.endpoint),
        parse_status=measurement.parse_status,
        parse_reason=measurement.reason,
        parse_quarantined=bool(measurement.quarantined),
        parse_notes=list(measurement.notes),
    )


def _step(
    step: str,
    rule_id: str,
    inputs: list[str],
    outputs: list[str],
    description: str,
) -> NormalizationStep:
    return NormalizationStep(
        step=step,
        rule_id=rule_id,
        rule_version=MEASUREMENT_NORMALIZATION_VERSION,
        inputs=inputs,
        outputs=outputs,
        description=description,
    )


def _quarantined(
    *, reason: str, steps: list[NormalizationStep], qualifier: QualifierValue | None
) -> NormalizedMeasurement:
    return NormalizedMeasurement(
        endpoint=None,
        semantic_class=None,
        normalized_value=None,
        normalized_unit=None,
        scale=None,
        qualifier=qualifier,
        is_censored=True,
        point_estimate_valid=False,
        interval=None,
        derived_concentration_nm=None,
        pa2=None,
        normalization_status=NormalizationStatus.QUARANTINED,
        quarantine_reason=reason,
        normalization_version=MEASUREMENT_NORMALIZATION_VERSION,
        normalization_steps=steps,
    )


def build_normalized_measurement(
    activity: dict[str, Any], measurement: Measurement
) -> NormalizedMeasurement:
    """Layer 2: normalized measurement or explicit refusal.

    The parser is the single source of unit/relation/log decisions. This function adds the
    contract's semantic class, censoring interval and pA2 separation. A parser refusal becomes a
    QUARANTINED record with the parser's exact reason; a parser acceptance that the contract
    cannot represent semantically is also quarantined, with a declared contract reason.
    """
    endpoint = _endpoint(measurement.endpoint)
    qualifier = _qualifier(measurement.relation.qualifier)
    steps: list[NormalizationStep] = [
        _step(
            "parse_measurement",
            "np_core.data.chembl.parse_measurement",
            ["standard_type", "type", "standard_value", "standard_units",
             "standard_relation", "relation", "value"],
            ["endpoint", "numeric_parse", "relation_parse", "log_parse", "parse_status"],
            "Existing ChEMBL parser result; contract does not re-implement conversion rules.",
        )
    ]

    if measurement.quarantined:
        steps.append(
            _step(
                "parser_refusal",
                f"parser_reason:{measurement.reason}",
                ["parse_status", "parse_reason"],
                ["normalization_status=QUARANTINED"],
                "Parser refused the measurement; the raw observation and parser fields are preserved.",
            )
        )
        return _quarantined(reason=measurement.reason, steps=steps, qualifier=qualifier)

    if endpoint is None or measurement.endpoint is None:
        steps.append(
            _step(
                "endpoint_contract_refusal",
                "contract:unsupported_endpoint",
                ["endpoint"],
                ["normalization_status=QUARANTINED"],
                "Contract could not represent the parser endpoint; refused rather than guessed.",
            )
        )
        return _quarantined(
            reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=qualifier
        )

    if endpoint in _CONTRACT_QUARANTINE_ENDPOINTS:
        steps.append(
            _step(
                "endpoint_contract_refusal",
                "contract:unsupported_endpoint",
                ["endpoint"],
                ["normalization_status=QUARANTINED"],
                "Endpoint has no contract semantic class; quarantined as unsupported.",
            )
        )
        return _quarantined(
            reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=qualifier
        )

    if endpoint in _UNSUPPORTED_QUARANTINE_ENDPOINTS:
        steps.append(
            _step(
                "semantic_class_contract_refusal",
                "contract:unsupported_semantic_class",
                ["endpoint", "parse_status"],
                ["normalization_status=QUARANTINED"],
                "The contract v1 does not define safe normalization for this endpoint class; "
                "quarantined rather than reusing a concentration rule.",
            )
        )
        return _quarantined(
            reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=qualifier
        )

    if qualifier is None:
        steps.append(
            _step(
                "relation_contract_refusal",
                "contract:missing_qualifier",
                ["relation_parse.qualifier"],
                ["normalization_status=QUARANTINED"],
                "Parser accepted without a qualifier; contract refuses rather than assuming exact.",
            )
        )
        return _quarantined(
            reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=None
        )

    if endpoint == MeasurementEndpoint.PA2:
        return _normalize_pa2(measurement, endpoint, qualifier, steps)

    if endpoint in _PERCENT_ENDPOINTS:
        return _normalize_percent(measurement, endpoint, qualifier, steps)

    if endpoint in _CONCENTRATION_ENDPOINTS:
        return _normalize_concentration(measurement, endpoint, qualifier, steps)

    steps.append(
        _step(
            "semantic_class_contract_refusal",
            "contract:unsupported_semantic_class",
            ["endpoint"],
            ["normalization_status=QUARANTINED"],
            "Endpoint is not in a supported v1 semantic class.",
        )
    )
    return _quarantined(
        reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=qualifier
    )


def _normalize_concentration(
    measurement: Measurement,
    endpoint: MeasurementEndpoint,
    qualifier: QualifierValue,
    steps: list[NormalizationStep],
) -> NormalizedMeasurement:
    value = measurement.quantity
    if value is None or not value.is_finite():
        steps.append(
            _step(
                "missing_normalized_value",
                "contract:missing_value",
                ["parse_status"],
                ["normalization_status=QUARANTINED"],
                "Parser status did not provide a finite concentration; refused.",
            )
        )
        return _quarantined(
            reason="INVALID_MEASUREMENT_VALUE", steps=steps, qualifier=qualifier
        )
    if measurement.unit_stored != "nM":
        steps.append(
            _step(
                "unit_contract_refusal",
                "contract:unexpected_normalized_unit",
                ["unit_stored"],
                ["normalization_status=QUARANTINED"],
                "Concentration endpoint did not normalize to nM; refused.",
            )
        )
        return _quarantined(reason="UNKNOWN_UNIT", steps=steps, qualifier=qualifier)
    if value <= 0 or value > Decimal("1e9"):
        steps.append(
            _step(
                "domain_contract_refusal",
                "contract:concentration_domain",
                ["normalized_value"],
                ["normalization_status=QUARANTINED"],
                "Concentration outside (0, 1 mol/L] domain; refused.",
            )
        )
        return _quarantined(
            reason="INVALID_TRANSFORMATION_ASSUMPTIONS", steps=steps, qualifier=qualifier
        )
    if measurement.log_form is not None:
        scale = MeasurementScale.LINEARIZED_CONCENTRATION_FROM_LOG
        steps.append(
            _step(
                "log_to_concentration",
                f"parser:log_form={measurement.log_form}",
                ["log_parse.exponent", "log_parse.declared_unit"],
                ["normalized_value", "normalized_unit"],
                "Parser linearized a log-transformed endpoint; the raw exponent is preserved in "
                "Layer 1 and the published/reconstructed values remain in the parser provenance.",
            )
        )
    else:
        scale = MeasurementScale.LINEAR_CONCENTRATION
        steps.append(
            _step(
                "linear_concentration",
                "parser:ok_linear",
                ["numeric_parse.decimal_value", "standard_units"],
                ["normalized_value", "normalized_unit"],
                "Parser accepted a linear concentration and converted it to nM.",
            )
        )
    exact = qualifier == QualifierValue.EXACT
    interval: Interval | None
    if exact:
        interval = Interval(lower=value, upper=value, unit="nM", interpretation="CONCENTRATION")
    elif qualifier in (QualifierValue.GREATER_THAN, QualifierValue.GREATER_EQUAL):
        interval = Interval(lower=value, upper=None, unit="nM", interpretation="CONCENTRATION")
    elif qualifier in (QualifierValue.LESS_THAN, QualifierValue.LESS_EQUAL):
        interval = Interval(lower=None, upper=value, unit="nM", interpretation="CONCENTRATION")
    else:
        interval = None
    steps.append(
        _step(
            "censoring_interval",
            f"contract:qualifier={qualifier.value}",
            ["qualifier", "normalized_value"],
            ["interval", "is_censored", "point_estimate_valid"],
            "A constructed concentration interval is emitted only for exact and directional "
            "relations; approximate and unspecified relations carry no interval.",
        )
    )
    return NormalizedMeasurement(
        endpoint=endpoint,
        semantic_class=_ENDPOINT_CLASS[endpoint],
        normalized_value=value,
        normalized_unit="nM",
        scale=scale,
        qualifier=qualifier,
        is_censored=not exact,
        point_estimate_valid=exact,
        interval=interval,
        derived_concentration_nm=None,
        pa2=None,
        normalization_status=NormalizationStatus.NORMALIZED,
        quarantine_reason=None,
        normalization_version=MEASUREMENT_NORMALIZATION_VERSION,
        normalization_steps=steps,
    )


def _normalize_percent(
    measurement: Measurement,
    endpoint: MeasurementEndpoint,
    qualifier: QualifierValue,
    steps: list[NormalizationStep],
) -> NormalizedMeasurement:
    value = measurement.quantity
    if value is None or not value.is_finite():
        steps.append(
            _step(
                "missing_normalized_value",
                "contract:missing_value",
                ["parse_status"],
                ["normalization_status=QUARANTINED"],
                "Parser status did not provide a finite percent effect; refused.",
            )
        )
        return _quarantined(
            reason="INVALID_MEASUREMENT_VALUE", steps=steps, qualifier=qualifier
        )
    unit = measurement.unit_stored or "%"
    if unit not in ("%", "percent", "unitless_percent"):
        steps.append(
            _step(
                "unit_contract_refusal",
                "contract:unexpected_percent_unit",
                ["unit_stored"],
                ["normalization_status=QUARANTINED"],
                "Percent endpoint did not carry a percent unit; refused.",
            )
        )
        return _quarantined(reason="UNKNOWN_UNIT", steps=steps, qualifier=qualifier)
    exact = qualifier == QualifierValue.EXACT
    interval: Interval | None
    if exact:
        interval = Interval(lower=value, upper=value, unit="%", interpretation="PERCENT")
    elif qualifier in (QualifierValue.GREATER_THAN, QualifierValue.GREATER_EQUAL):
        interval = Interval(lower=value, upper=None, unit="%", interpretation="PERCENT")
    elif qualifier in (QualifierValue.LESS_THAN, QualifierValue.LESS_EQUAL):
        interval = Interval(lower=None, upper=value, unit="%", interpretation="PERCENT")
    else:
        interval = None
    steps.append(
        _step(
            "percent_effect",
            f"contract:qualifier={qualifier.value}",
            ["numeric_parse.decimal_value", "standard_units"],
            ["normalized_value", "interval"],
            "Percent effect stays in percent units; no concentration conversion is applied.",
        )
    )
    return NormalizedMeasurement(
        endpoint=endpoint,
        semantic_class=_ENDPOINT_CLASS[endpoint],
        normalized_value=value,
        normalized_unit="%",
        scale=MeasurementScale.PERCENT_EFFECT,
        qualifier=qualifier,
        is_censored=not exact,
        point_estimate_valid=exact,
        interval=interval,
        derived_concentration_nm=None,
        pa2=None,
        normalization_status=NormalizationStatus.NORMALIZED,
        quarantine_reason=None,
        normalization_version=MEASUREMENT_NORMALIZATION_VERSION,
        normalization_steps=steps,
    )


def _normalize_pa2(
    measurement: Measurement,
    endpoint: MeasurementEndpoint,
    qualifier: QualifierValue,
    steps: list[NormalizationStep],
) -> NormalizedMeasurement:
    """pA2 is a dimensionless Schild functional potency, never a binding Ki/Kd.

    The parser has already overridden ``standard_type='Kd'`` to ``Endpoint.PA2`` and has
    reconstructed a concentration in nM. The contract exposes the dimensionless pA2 value
    (the negative log10 exponent) as the native normalized value and keeps the derived
    concentration separately labelled. A non-exact pA2 relation is preserved with an explicit
    review flag because the direction of a relation on a negative-log scale is not adjudicated
    in v1.
    """
    exponent = measurement.exponent
    concentration = measurement.quantity
    if exponent is None or not exponent.is_finite() or concentration is None or not concentration.is_finite():
        steps.append(
            _step(
                "pa2_contract_refusal",
                "contract:pa2_missing_exponent_or_concentration",
                ["log_parse.exponent", "quantity"],
                ["normalization_status=QUARANTINED"],
                "pA2 requires a finite exponent and a finite derived concentration; refused.",
            )
        )
        return _quarantined(
            reason="INVALID_MEASUREMENT_VALUE", steps=steps, qualifier=qualifier
        )
    if concentration <= 0 or concentration > Decimal("1e9"):
        steps.append(
            _step(
                "pa2_domain_refusal",
                "contract:pa2_derived_concentration_domain",
                ["quantity"],
                ["normalization_status=QUARANTINED"],
                "pA2 derived concentration is outside the concentration domain; refused.",
            )
        )
        return _quarantined(
            reason="INVALID_TRANSFORMATION_ASSUMPTIONS", steps=steps, qualifier=qualifier
        )
    if measurement.log_form != "negative_log10":
        steps.append(
            _step(
                "pa2_contract_refusal",
                "contract:pa2_requires_negative_log10",
                ["log_form"],
                ["normalization_status=QUARANTINED"],
                "pA2 must use the negative_log10 scale; refused rather than reinterpreted.",
            )
        )
        return _quarantined(
            reason="UNSUPPORTED_MEASUREMENT_SEMANTICS", steps=steps, qualifier=qualifier
        )
    exact = qualifier == QualifierValue.EXACT
    steps.append(
        _step(
            "pa2_separation",
            "contract:pa2_dimensionless_schild",
            ["log_parse.exponent", "quantity", "qualifier"],
            ["normalized_value", "derived_concentration_nm", "pa2"],
            "pA2 is exposed as a dimensionless negative-log10 Schild potency. The concentration "
            "derived from it is a separate, labelled field and is not a binding Ki/Kd.",
        )
    )
    if not exact:
        steps.append(
            _step(
                "pa2_relation_review",
                "contract:pa2_non_exact_relation_direction",
                ["qualifier"],
                ["review_flags", "abstentions"],
                "The direction of a non-exact relation on the pA2 negative-log scale is not "
                "adjudicated in v1; the value is preserved with a review flag.",
            )
        )
    pa2 = PA2Observation(
        pa2_value=exponent,
        scale="negative_log10_schild",
        derived_concentration_nm=concentration,
        relation=qualifier,
        relation_direction_requires_review=not exact,
    )
    return NormalizedMeasurement(
        endpoint=endpoint,
        semantic_class=MeasurementSemanticClass.FUNCTIONAL_ANTAGONIST_SCHILD_POTENCY,
        normalized_value=exponent,
        normalized_unit="dimensionless",
        scale=MeasurementScale.NEGATIVE_LOG10_SCHILD,
        qualifier=qualifier,
        is_censored=not exact,
        point_estimate_valid=exact,
        interval=None,
        derived_concentration_nm=concentration,
        pa2=pa2,
        normalization_status=NormalizationStatus.NORMALIZED,
        quarantine_reason=None,
        normalization_version=MEASUREMENT_NORMALIZATION_VERSION,
        normalization_steps=steps,
    )


__all__ = ["build_parsed_observation", "build_normalized_measurement"]

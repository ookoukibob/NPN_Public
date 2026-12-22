"""Workstream C — deterministic controlled-vocabulary assay metadata extraction.

Extraction is read-only over the source ``assay_description`` (plus explicit source fields such
as ``assay_type``). Every extracted value carries its original text, source field, exact source
span, extraction method, parser version, extraction status, epistemic status and validation
status.

Rules:
* Only explicit textual evidence is extracted. A target organism/accession never implies the
  assay-system species; assay type never implies experimental conditions.
* The original text is always preserved in ``raw_assay_description``.
* A rule match is ``RULE_DERIVED``, never ``CURATED``, and is ``NOT_VALIDATED`` because no
  independent human-annotated validation set exists in this phase.
* Conflicting explicit mentions of one field produce ``CONFLICTING`` with no value asserted.
* A rule match is not converted into a pH/temperature/incubation where the text does not state it.
"""
from __future__ import annotations

import re
from typing import Any

from .models import (
    ASSAY_EXTRACTION_VERSION,
    AssayExtractionRecord,
    EpistemicStatus,
    ExtractedField,
    ExtractionStatus,
    ValidationStatus,
)

#: Stable rule ids. Bump ASSAY_EXTRACTION_VERSION if the rules change.
RULE_VERSION = ASSAY_EXTRACTION_VERSION

#: Controlled species vocabulary: canonical value -> regex patterns. Only explicit species words.
_SPECIES_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Homo sapiens", r"\bhuman\b|\bhomo sapiens\b"),
    ("Rattus norvegicus", r"\brat\b|\brats\b|\brattus\b"),
    ("Mus musculus", r"\bmouse\b|\bmice\b|\bmus musculus\b"),
    ("Cavia porcellus", r"\bguinea[\s-]?pig\b"),
    ("Bos taurus", r"\bbovine\b|\bcalves\b|\bcalf\b"),
    ("Oryctolagus cuniculus", r"\brabbit\b"),
    ("Sus scrofa", r"\bporcine\b|\bpig\b|\bswine\b"),
    ("Canis lupus familiaris", r"\bdog\b|\bcanine\b"),
    ("Macaca mulatta", r"\bmonkey\b|\bmacaque\b|\brhesus\b"),
)

#: Controlled cell-line vocabulary. The canonical token is the cell line name.
_CELL_LINE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("CHO", r"\bcho(?:[\s-]?(?:k1|flpin))?\b"),
    ("HEK293", r"\bhek(?:[\s-]?293)?\b|\bhek293\b"),
    ("HeLa", r"\bhela\b"),
    ("COS", r"\bcos(?:[\s-]?7)?\b"),
    ("U2OS", r"\bu2os\b"),
    ("PC12", r"\bpc12\b"),
    ("SH-SY5Y", r"\bsh[\s-]?sy5y\b"),
    ("NG108-15", r"\bng108[\s-]?15\b"),
)

#: Biological system controlled vocabulary. The contract separates ``biological_system``
#: (preparation/biological source: membrane, intact cell, tissue, organ, synaptosome, microsome)
#: from ``cell_line`` (host cell line) and ``expression_system`` (recombinant/transfected wording).
#: These axes are not mutually exclusive and are reported separately.
_SYSTEM_PATTERNS: tuple[tuple[str, str], ...] = (
    ("cell membrane", r"\b(?:cell\s+)?membranes?\b"),
    ("intact cell", r"\bintact\s+cells?\b|\bwhole\s+cells?\b"),
    ("tissue", r"\btissues?\b|\blung\s+strips?\b|\baorta\b|\bileum\b"),
    ("synaptosome", r"\bsynaptosom"),
    ("microsome", r"\bmicrosom"),
)

#: Mutually exclusive biological-preparation categories for the single biological_system field.
_BIOLOGICAL_SOURCE_GROUPS = _SYSTEM_PATTERNS
_EXPRESSION_MODALITY = r"\brecombinant\b|\btransfected\b|\boverexpressed\b|\bexpressed\s+in\b"

#: Explicit construct/format wording only.
_CONSTRUCT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("wild type", r"\bwild[\s-]?type\b|\bwt\b"),
    ("mutant", r"\bmutants?\b|\bmutated\b"),
    ("chimeric", r"\bchimeric\b|\bchimera\b"),
    ("truncated", r"\btruncated\b"),
    ("tagged", r"\b(?:his|gst|flag|ha|gfp|fusion)[\s-]?tagged\b|\btagged\b"),
    ("isoform", r"\bisoform\b"),
)

#: Assay/readout vocabulary. These are *reported method words*, not scientific equivalence claims.
_METHOD_PATTERNS: tuple[tuple[str, str, str], ...] = (
    # (field_name, value, regex)
    ("assay_format", "radioligand binding", r"\bradioligand\b|\bradioligand\s+binding\b"),
    ("assay_format", "filter binding", r"\bfilter\s+binding\b|\bfiltration\b"),
    ("assay_format", "SPA", r"\bspa\b|\bscintillation proximity\b"),
    ("assay_format", "FRET", r"\bfret\b|\btret\b|\bhunter\b|\benzyme fragment complementation\b"),
    ("assay_format", "luminescence", r"\bluminescence\b|\bchemiluminescent\b|\bluciferase\b|\bglo\b"),
    ("assay_format", "fluorescence", r"\bfluorescence\b|\bfluorescent\b|\bgfp\b"),
    ("assay_format", "absorbance", r"\babsorbance\b|\bcolorimetric\b"),
    ("assay_format", "electrophysiology", r"\belectrophysiolog|\bpatch[\s-]?clamp\b|\bvoltage[\s-]?clamp\b"),
    ("assay_format", "GTPgammaS binding", r"\bgtp\s*gamma\s*s\b|\bgtpγs\b|\bgtpgammas\b|\[35s\]gtp"),
    ("assay_format", "cAMP assay", r"\bcamp\b"),
    ("assay_format", "calcium assay", r"\bcalcium\b|\bca2\+"),
    ("assay_format", "beta-arrestin recruitment", r"\bbeta[\s-]?arrestin\b|\barrestin\b"),
    ("readout", "specific binding", r"\bspecific\s+binding\b|\bdisplacement\b|\bbinding\s+affinity\b"),
    ("readout", "inhibition", r"\binhibition\b|\binhibitor\b|\binhibit\b"),
    ("readout", "activation", r"\bactivation\b|\bactivator\b|\bagonist\b"),
    ("readout", "contraction", r"\bcontraction\b|\brelaxation\b"),
    ("readout", "phosphorylation", r"\bphosphorylation\b"),
    ("readout", "uptake", r"\buptake\b"),
    ("readout", "release", r"\brelease\b"),
)

_RADIOLIGAND_RE = re.compile(
    r"\[(?:3H|125I|35S|14C|33P|32P|45Ca|86Rb|22Na)\](?:[-\s]?[A-Za-z0-9]+)?",
    re.IGNORECASE,
)
_TEMP_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:°|º)?\s*(?:c|°c)\b", re.IGNORECASE)
_PH_RE = re.compile(r"\bph\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_INCUBATION_RE = re.compile(
    r"\b(?:incubat\w*|preincubat\w*|pre-incubat\w*)\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*(s|sec|seconds?|min|mins|minutes?|h|hrs?|hours?)\b",
    re.IGNORECASE,
)
_INCUBATION_AFTER_RE = re.compile(
    r"\bafter\s+(\d+(?:\.\d+)?)\s*(s|sec|seconds?|min|mins|minutes?|h|hrs?|hours?)\b",
    re.IGNORECASE,
)


def _span(text: str, match: re.Match[str]) -> dict[str, int]:
    return {"start": match.start(), "end": match.end()}


def _extract_multi(
    text: str,
    *,
    field_name: str,
    source_field: str,
    patterns: tuple[tuple[str, str], ...],
) -> tuple[ExtractedField | None, list[str]]:
    """Extract controlled-vocabulary field; multiple distinct values -> CONFLICTING."""
    found: dict[str, re.Match[str]] = {}
    for value, pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m is not None:
            found[value] = m
    if not found:
        return None, []
    if len(found) > 1:
        conflicts = sorted(found)
        first = found[conflicts[0]]
        return ExtractedField(
            field_name=field_name,
            value=None,
            original_text=text,
            source_field=source_field,
            source_span=_span(text, first),
            extraction_method="CONTROLLED_VOCABULARY",
            parser_version=RULE_VERSION,
            extraction_status=ExtractionStatus.CONFLICTING,
            epistemic_status=EpistemicStatus.UNRESOLVED,
            validation_status=ValidationStatus.NOT_VALIDATED,
            confidence=None,
            uncertainty_note=(
                f"description mentions multiple {field_name} values {conflicts}; no single "
                "value asserted"
            ),
            conflicts=conflicts,
        ), conflicts
    value, m = next(iter(found.items()))
    return ExtractedField(
        field_name=field_name,
        value=value,
        original_text=text,
        source_field=source_field,
        source_span=_span(text, m),
        extraction_method="CONTROLLED_VOCABULARY",
        parser_version=RULE_VERSION,
        extraction_status=ExtractionStatus.EXTRACTED,
        epistemic_status=EpistemicStatus.RULE_DERIVED,
        validation_status=ValidationStatus.NOT_VALIDATED,
        confidence=None,
        uncertainty_note=(
            "Explicit textual term mapped through a controlled vocabulary. Rule-derived, not "
            "curated and not independently validated."
        ),
        conflicts=[],
    ), []


def extract_from_description(description: str | None, *, raw_assay_type: str | None = None) -> list[ExtractedField]:
    """Extract structured assay metadata from one assay description. Deterministic."""
    fields: list[ExtractedField] = []
    text = description or ""

    # Explicit source field: assay type is copied, not inferred. There is no text span for an
    # explicit structured field; source_span is None rather than a fabricated 0,0 locator.
    # This field is independent of whether the free-text description exists.
    if raw_assay_type is not None:
        fields.append(
            ExtractedField(
                field_name="assay_type",
                value=raw_assay_type,
                original_text=raw_assay_type,
                source_field="assay_type",
                source_span=None,
                extraction_method="EXPLICIT_SOURCE_FIELD",
                epistemic_status=EpistemicStatus.SOURCE_REPORTED,
                validation_status=ValidationStatus.NOT_VALIDATED,
                parser_version=RULE_VERSION,
                extraction_status=ExtractionStatus.EXTRACTED,
                confidence=None,
                uncertainty_note=(
                    "Copied from the explicit source assay_type field; no text span exists for "
                    "this structured source field."
                ),
                conflicts=[],
            )
        )

    if not text:
        return fields

    for field_name, patterns in (
        ("species", _SPECIES_PATTERNS),
        ("cell_line", _CELL_LINE_PATTERNS),
    ):
        field, _ = _extract_multi(
            text, field_name=field_name, source_field="assay_description", patterns=patterns
        )
        if field is not None:
            fields.append(field)

    # Construct attributes are not mutually exclusive: a receptor can be both mutant and tagged.
    # Emit each explicit term separately rather than manufacturing a conflict.
    for value, pattern in _CONSTRUCT_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            fields.append(
                ExtractedField(
                    field_name="receptor_construct",
                    value=value,
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, m),
                    extraction_method="CONTROLLED_VOCABULARY",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.EXTRACTED,
                    epistemic_status=EpistemicStatus.RULE_DERIVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note=(
                        "Explicit construct/isoform wording; multiple attributes can coexist."
                    ),
                    conflicts=[],
                )
            )

    # Biological source: mutually exclusive categories; expression modality reported separately.
    bio_field, _ = _extract_multi(
        text, field_name="biological_system", source_field="assay_description",
        patterns=_BIOLOGICAL_SOURCE_GROUPS,
    )
    if bio_field is not None:
        fields.append(bio_field)
    expr = re.search(_EXPRESSION_MODALITY, text, re.IGNORECASE)
    if expr is not None:
        fields.append(
            ExtractedField(
                field_name="expression_system",
                value="recombinant/transfected expression wording",
                original_text=text,
                source_field="assay_description",
                source_span=_span(text, expr),
                extraction_method="CONTROLLED_VOCABULARY",
                parser_version=RULE_VERSION,
                extraction_status=ExtractionStatus.EXTRACTED,
                epistemic_status=EpistemicStatus.RULE_DERIVED,
                validation_status=ValidationStatus.NOT_VALIDATED,
                confidence=None,
                uncertainty_note=(
                    "Explicit expression-system wording; co-occurs with cell line/membrane and is "
                    "not a mutually exclusive biological-source category."
                ),
                conflicts=[],
            )
        )

    # Method / readout terms: collect all distinct values; multiple values are not necessarily
    # conflicting (a description can legitimately mention e.g. radioligand and luminescence).
    # We report each matched method/readout as a separate RULE_DERIVED field with its own span.
    for field_name, value, pattern in _METHOD_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            fields.append(
                ExtractedField(
                    field_name=field_name,
                    value=value,
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, m),
                    extraction_method="CONTROLLED_VOCABULARY",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.EXTRACTED,
                    epistemic_status=EpistemicStatus.RULE_DERIVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note=(
                        "Explicit textual method/readout term; multiple terms can coexist. "
                        "Rule-derived, not curated."
                    ),
                    conflicts=[],
                )
            )

    # Radioligand token(s).
    ligands = list(_RADIOLIGAND_RE.finditer(text))
    for m in ligands:
        fields.append(
            ExtractedField(
                field_name="substrate_or_ligand",
                value=m.group(0),
                original_text=text,
                source_field="assay_description",
                source_span=_span(text, m),
                extraction_method="DETERMINISTIC_PATTERN",
                parser_version=RULE_VERSION,
                extraction_status=ExtractionStatus.EXTRACTED,
                epistemic_status=EpistemicStatus.RULE_DERIVED,
                validation_status=ValidationStatus.NOT_VALIDATED,
                confidence=None,
                uncertainty_note=(
                    "Explicit radioligand token preserved verbatim; the token is not asserted to "
                    "be the sole or primary ligand."
                ),
                conflicts=[],
            )
        )

    # Conditions: extract explicit temperature, pH and incubation only.
    temps = list(_TEMP_RE.finditer(text))
    if temps:
        values = sorted({m.group(1) for m in temps})
        if len(values) == 1:
            m = temps[0]
            fields.append(
                ExtractedField(
                    field_name="temperature_c",
                    value=float(values[0]),
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, m),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.EXTRACTED,
                    epistemic_status=EpistemicStatus.RULE_DERIVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note="Explicit temperature in Celsius; rule-derived.",
                    conflicts=[],
                )
            )
        else:
            fields.append(
                ExtractedField(
                    field_name="temperature_c",
                    value=None,
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, temps[0]),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.CONFLICTING,
                    epistemic_status=EpistemicStatus.UNRESOLVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note=f"multiple temperatures {values}; no single value asserted",
                    conflicts=values,
                )
            )

    phs = list(_PH_RE.finditer(text))
    if phs:
        values = sorted({m.group(1) for m in phs})
        if len(values) == 1:
            m = phs[0]
            fields.append(
                ExtractedField(
                    field_name="ph",
                    value=float(values[0]),
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, m),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.EXTRACTED,
                    epistemic_status=EpistemicStatus.RULE_DERIVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note="Explicit pH value; rule-derived.",
                    conflicts=[],
                )
            )
        else:
            fields.append(
                ExtractedField(
                    field_name="ph",
                    value=None,
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, phs[0]),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.CONFLICTING,
                    epistemic_status=EpistemicStatus.UNRESOLVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note=f"multiple pH values {values}; no single value asserted",
                    conflicts=values,
                )
            )

    incubations: list[re.Match[str]] = []
    seen_spans: set[tuple[int, int]] = set()
    for pattern in (_INCUBATION_RE, _INCUBATION_AFTER_RE):
        for m in pattern.finditer(text):
            key = (m.start(), m.end())
            if key not in seen_spans:
                seen_spans.add(key)
                incubations.append(m)
    if incubations:
        values = sorted({f"{m.group(1)} {m.group(2).lower()}" for m in incubations})
        if len(values) == 1:
            m = incubations[0]
            fields.append(
                ExtractedField(
                    field_name="incubation",
                    value=f"{m.group(1)} {m.group(2).lower()}",
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, m),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.EXTRACTED,
                    epistemic_status=EpistemicStatus.RULE_DERIVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note="Explicit incubation duration phrase; rule-derived.",
                    conflicts=[],
                )
            )
        else:
            fields.append(
                ExtractedField(
                    field_name="incubation",
                    value=None,
                    original_text=text,
                    source_field="assay_description",
                    source_span=_span(text, incubations[0]),
                    extraction_method="DETERMINISTIC_PATTERN",
                    parser_version=RULE_VERSION,
                    extraction_status=ExtractionStatus.CONFLICTING,
                    epistemic_status=EpistemicStatus.UNRESOLVED,
                    validation_status=ValidationStatus.NOT_VALIDATED,
                    confidence=None,
                    uncertainty_note=f"multiple incubation durations {values}; no single value asserted",
                    conflicts=values,
                )
            )
    return fields


def build_extraction_record(
    activity: dict[str, Any], *, source_file: str = ""
) -> AssayExtractionRecord:
    description = activity.get("assay_description")
    desc_text = description if isinstance(description, str) else None
    raw_assay_type = activity.get("assay_type")
    fields = extract_from_description(
        desc_text, raw_assay_type=str(raw_assay_type) if raw_assay_type is not None else None
    )
    unresolved = sorted({f.field_name for f in fields if f.extraction_status == ExtractionStatus.CONFLICTING})
    conflicting = sorted({f.field_name for f in fields if f.conflicts})
    # Status is the worst status across description-derived fields. A record with no
    # description cannot support assay metadata beyond the explicit source assay_type.
    desc_fields = [f for f in fields if f.source_field == "assay_description"]
    if conflicting:
        status = ExtractionStatus.CONFLICTING
    elif desc_fields and any(f.extraction_status == ExtractionStatus.EXTRACTED for f in desc_fields):
        status = ExtractionStatus.EXTRACTED
    elif desc_text is None:
        status = ExtractionStatus.UNSUPPORTED
    else:
        status = ExtractionStatus.MISSING
    return AssayExtractionRecord(
        activity_id=str(activity.get("activity_id")),
        assay_chembl_id=activity.get("assay_chembl_id") if activity.get("assay_chembl_id") is None else str(activity.get("assay_chembl_id")),
        source_file=source_file,
        extraction_version=ASSAY_EXTRACTION_VERSION,
        raw_assay_type=str(raw_assay_type) if raw_assay_type is not None else None,
        raw_assay_description=desc_text,
        fields=fields,
        unresolved_fields=unresolved,
        conflicting_fields=conflicting,
        field_count=len(fields),
        extraction_status=status,
        requires_human_review=True,
    )


__all__ = [
    "ASSAY_EXTRACTION_VERSION",
    "extract_from_description",
    "build_extraction_record",
]

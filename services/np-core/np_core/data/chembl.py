"""ChEMBL ingestion — CNS-relevant activity data, with leakage-aware curation.

What this module is careful about
--------------------------------
1. **Only standardised measurements enter the dataset.** `standard_type` /
   `standard_value` / `standard_units` are used, never the raw `type`/`value`
   pair, because the raw pair is not comparable across assays.
2. **Censored values are flagged, not silently included.** A `>10000 nM` record
   is not a 10000 nM measurement; it is stored with its qualifier so downstream
   training can either drop it or treat it as a bound.
3. **Unknown is not negative.** This module produces *positives only*. A pair
   absent from the dataset is unlabelled; the benchmark code decides how to
   construct negatives, and records that decision explicitly.
4. **Duplicates are visible.** ChEMBL re-extracts the same publication many
   times. `document_chembl_id` becomes the replication group, and
   `potential_duplicate` / `data_validity_comment` are carried through.
5. **Activity cliffs within a target are kept.** Averaging replicates within a
   target would destroy exactly the signal a model must learn.

Unit handling
-------------
Everything molar is normalised to nM for storage, with the original unit and
value retained verbatim in the record. `%` endpoints stay in `%`.

Parse provenance
----------------
Every conversion is a *parse*, and every parse has an outcome that is recorded:

* the relation string is preserved verbatim (`relation_raw`) and mapped through an
  explicit operator table — a string outside that table is never promoted to `=`, and an
  **absent** relation is recorded as `UNSPECIFIED` rather than as an equality, because
  silence from the source is not a claim of exactness;
* numeric values are read as `decimal.Decimal`, so no binary-float rounding is
  introduced before the unit factor is applied;
* log-transformed endpoints (`Log Ki`, `pIC50`, `-Log IC50`, `pIC50(uM)`, …) carry
  their value as an **exponent**, and the published `standard_value` is
  *reconstructed* from that exponent and cross-checked rather than trusted;
* a value outside the physical domain (a concentration that is not positive, or
  above 1 mol/L) is **quarantined**, never clamped and never rescaled by a guess.

The outcome of all of this travels with the record in `transform_chain` as
`key=value` tokens, so the conversion of any single row can be audited from the
built artifact alone (`provenance_from_chain`, `evidence_to_frame`).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from ..evidence.semantics import (
    action_type_text,
    assay_modality_for,
    functional_effect_for,
    target_family_or_unknown,
)
from ..evidence.textnorm import normalise_text
from ..evidence.model import (
    AssayContext,
    AssayTechnique,
    Endpoint,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    SourceAttribution,
    make_evidence_id,
)

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"

#: ChEMBL licence, verbatim as stated by the source.
CHEMBL_LICENSE = "CC BY-SA 3.0 Unported (ChEMBL data is made available under a Creative Commons Attribution-ShareAlike 3.0 Unported licence)"
CHEMBL_LICENSE_URL = "https://chembl.gitbook.io/chembl-interface-documentation/about"

#: Standard types we accept, mapped onto our endpoint vocabulary.
#: A type absent from this map is not ingested — no guessing.
STANDARD_TYPE_MAP: dict[str, Endpoint] = {
    "Ki": Endpoint.KI,
    "Kd": Endpoint.KD,
    "IC50": Endpoint.IC50,
    "EC50": Endpoint.EC50,
    "AC50": Endpoint.AC50,
    "Potency": Endpoint.POTENCY,
    "Emax": Endpoint.EMAX,
    "% inhibition": Endpoint.PERCENT_INHIBITION,
    "% activation": Endpoint.PERCENT_ACTIVATION,
    # NOT Endpoint.KD. An apparent constant is conditional on the assay system and must not be
    # presented as a binding constant; 701 snapshot rows carry this label.
    "Kd app": Endpoint.KD_APPARENT,
    "kon": Endpoint.KON,
    "koff": Endpoint.KOFF,
    "T1/2": Endpoint.T_HALF,
}

#: Unit conversion to nM for molar units. A unit absent here is not converted.
TO_NM: dict[str, float] = {
    "M": 1e9,
    "mM": 1e6,
    "uM": 1e3,
    "µM": 1e3,
    "μM": 1e3,
    "nM": 1.0,
    "pM": 1e-3,
    "fM": 1e-6,
}

#: Relation operator table: source string -> (outcome name, qualifier).
#:
#: This table is the **only** route from a source relation to a qualifier. A string that
#: is not in it never becomes `EXACT`: `>>` (ChEMBL's "not determined") and `--` (seen in
#: the raw `relation` field) are *known* to carry no ordering, and anything else is
#: syntax we do not understand. Both are refused, with the raw text preserved.
RELATION_OPERATORS: dict[str, tuple[str, Qualifier]] = {
    "=": ("exact", Qualifier.EXACT),
    "<": ("less_than", Qualifier.LESS_THAN),
    ">": ("greater_than", Qualifier.GREATER_THAN),
    "<=": ("less_equal", Qualifier.LESS_EQUAL),
    ">=": ("greater_equal", Qualifier.GREATER_EQUAL),
    "~": ("approximate", Qualifier.APPROXIMATE),
}

#: Relation strings that are documented as carrying no ordering information.
NOT_DETERMINED_RELATIONS = frozenset({">>", "--"})

RELATION_ABSENT = "absent"
RELATION_UNRECOGNISED = "unrecognised"
RELATION_NOT_DETERMINED = "not_determined"

#: 1 mol/L expressed in nM — the ceiling of the concentration domain, not a tuned cut.
#: A potency above it is not a measurement any assay can produce: the most dilute
#: possible "no effect" is still bounded by the concentration the assay can reach.
#: Records above it are quarantined, never clamped to a plausible-looking number.
MOLAR_CEILING_NM = Decimal("1e9")

#: Tolerance for "the published standardised value follows from the stated exponent".
#: ChEMBL rounds published values to ~4 significant digits (10**1.8 = 63.0957 is
#: published as 63.1), so this is deliberately loose: a ratio within a factor of two
#: proves the same order of magnitude and therefore the same conversion convention.
RECONSTRUCTION_FACTOR_TOLERANCE = Decimal("2")

#: Endpoints whose value is an effect size in percent, not a concentration.
PERCENT_ENDPOINTS = frozenset(
    {Endpoint.PERCENT_INHIBITION, Endpoint.PERCENT_ACTIVATION, Endpoint.EMAX}
)

#: Recognises log-transformed endpoint labels: `Log Ki`, `Log IC50(nM)`, `-Log IC50`,
#: `pIC50`, `pIC50(uM)`, `pA2`. The `p` prefix must be followed by an upper-case
#: letter so that `Potency` is not read as a p-scale; the quantity name after the
#: prefix must be a known potency label so that `Log S`, `Log P` and free text do not
#: silently become a molar concentration.
_LOG_PREFIX_LOG10 = "log10"
_LOG_PREFIX_NEGATIVE_LOG10 = "negative_log10"
_LOG_QUANTITY_LABELS = frozenset({"ki", "kd", "ic50", "ec50", "ac50", "a2", "ec", "pki", "pkd"})
_LOG_QUANTITY_SUFFIX_RE = re.compile(r"^(?P<label>[^()]+?)\s*\(\s*(?P<unit>[^()]+?)\s*\)$")

#: Assay type code → technique guess. 'B' = binding, 'F' = functional, 'A' = ADME,
#: 'T' = toxicity, 'P' = physicochemical. Only B and F carry mechanism meaning.
ASSAY_TYPE_MEANING = {
    "B": "binding",
    "F": "functional",
    "A": "adme",
    "T": "toxicity",
    "P": "physicochemical",
    "U": "unknown",
}


@dataclass
class IngestionReport:
    target_id: str
    chembl_target_id: str
    fetched: int
    kept: int
    dropped_unmapped_type: int
    dropped_no_value: int
    dropped_unconvertible_unit: int
    dropped_ambiguous_unit: int
    dropped_unmapped_relation: int
    n_documents: int
    n_molecules: int
    notes: list[str]
    dropped_no_smiles: int = 0
    dropped_unparseable_structure: int = 0
    dropped_percent_unit: int = 0
    dropped_non_positive_value: int = 0
    dropped_implausible_magnitude: int = 0
    dropped_log_transform_inconsistent: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "chembl_target_id": self.chembl_target_id,
            "fetched": self.fetched,
            "kept": self.kept,
            "dropped_unmapped_type": self.dropped_unmapped_type,
            "dropped_no_value": self.dropped_no_value,
            "dropped_unconvertible_unit": self.dropped_unconvertible_unit,
            "dropped_ambiguous_unit": self.dropped_ambiguous_unit,
            "dropped_unmapped_relation": self.dropped_unmapped_relation,
            "dropped_no_smiles": self.dropped_no_smiles,
            "dropped_unparseable_structure": self.dropped_unparseable_structure,
            "dropped_percent_unit": self.dropped_percent_unit,
            "dropped_non_positive_value": self.dropped_non_positive_value,
            "dropped_implausible_magnitude": self.dropped_implausible_magnitude,
            "dropped_log_transform_inconsistent": self.dropped_log_transform_inconsistent,
            "n_documents": self.n_documents,
            "n_molecules": self.n_molecules,
            "notes": self.notes,
            "retention_rate": round(self.kept / self.fetched, 4) if self.fetched else None,
        }


class CacheMiss(RuntimeError):
    """A page the caller needs is not on disk and network access was not permitted."""


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "np-core/0.1 (CNS research; non-commercial)"})
    return s


def fetch_target_activities(
    chembl_target_id: str,
    *,
    limit: int = 1000,
    page_size: int = 1000,
    max_records: int | None = None,
    standard_types: Iterable[str] | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
    session: requests.Session | None = None,
    allow_network: bool = True,
) -> list[dict[str, Any]]:
    """Page through ChEMBL activities for one target.

    Responses are cached per (target, page) so a re-run does not re-fetch, and a
    partial crawl can be resumed.

    llow_network
        When False, a page missing from cache_dir raises instead of being fetched. This is the
        only place the distinction can be enforced reliably: an earlier attempt wrapped the call
        site in a monkeypatch of 
equests.Session.get, but the caller's fallback path ran
        *outside* that context and reached the network anyway. Enforcing it here means every
        caller — including fallbacks and retries — is covered by construction.
    """
    session = session or _session()
    types = list(standard_types) if standard_types else ["Ki", "Kd", "IC50", "EC50"]
    collected: list[dict[str, Any]] = []
    offset = 0
    while True:
        if max_records is not None and len(collected) >= max_records:
            break
        cache_key = f"chembl_act_{chembl_target_id}_{'_'.join(types)}_{offset}_{limit}"
        cache_path = (cache_dir / f"{cache_key}.json") if cache_dir else None
        payload: dict[str, Any] | None = None
        if cache_path and cache_path.exists() and not refresh:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload is None:
            if not allow_network:
                raise CacheMiss(
                    f"cache-only: page not on disk for {chembl_target_id} at offset {offset}"
                )
            params = {
                "target_chembl_id": chembl_target_id,
                "standard_type__in": ",".join(types),
                "limit": min(page_size, limit),
                "offset": offset,
                "format": "json",
            }
            for attempt in range(4):
                try:
                    r = session.get(f"{CHEMBL_API}/activity.json", params=params, timeout=90)
                    if r.status_code == 200:
                        payload = r.json()
                        break
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2 * (attempt + 1))
                        continue
                    raise RuntimeError(f"ChEMBL HTTP {r.status_code} for {chembl_target_id}")
                except requests.RequestException:
                    time.sleep(2 * (attempt + 1))
            if payload is None:
                raise RuntimeError(f"failed to fetch activities for {chembl_target_id}")
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
        acts = payload.get("activities") or []
        collected.extend(acts)
        total = payload.get("page_meta", {}).get("total_count")
        offset += len(acts)
        if not acts:
            break
        if total is not None and offset >= int(total):
            break
        if len(acts) < min(page_size, limit):
            break
        if max_records is not None and len(collected) >= max_records:
            break
        time.sleep(0.2)
    if max_records is not None:
        collected = collected[:max_records]
    return collected


def _parse_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


@dataclass(frozen=True)
class NumericParse:
    """One numeric field, read exactly.

    `raw` is the source text verbatim; `value` is a `Decimal` so that no binary-float
    rounding is introduced before the unit factor is applied. `status` is one of
    `ok`, `absent`, `not_numeric`, `non_finite` — a status other than `ok` is a refusal,
    never a zero and never a silent fallback.
    """

    raw: str
    value: Decimal | None
    status: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _parse_decimal(v: Any) -> NumericParse:
    """Read a ChEMBL numeric field as an exact decimal.

    ChEMBL sends numbers as strings (`"12882495516931.32"`), floats, or `None`. Going
    through `Decimal(str(v))` keeps the digits the source actually wrote; `float()` on a
    17-digit value has already lost them.
    """
    if v is None:
        return NumericParse("", None, "absent")
    if isinstance(v, str):
        text = v.strip()
        if not text:
            return NumericParse("", None, "absent")
    else:
        text = str(v)
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return NumericParse(text, None, "not_numeric")
    if not value.is_finite():
        return NumericParse(text, None, "non_finite")
    return NumericParse(text, value, "ok")


@dataclass(frozen=True)
class RelationParse:
    """The relation, parsed explicitly.

    `outcome` names what the parser decided; it is never inferred from the absence of a
    parse failure. `qualifier` is `None` for `not_determined` and `unrecognised`, which
    are the two outcomes that must **not** become an equality.
    """

    raw: str
    outcome: str
    qualifier: Qualifier | None
    source_field: str

    @property
    def recognised(self) -> bool:
        return self.qualifier is not None


def _parse_relation(activity: dict[str, Any]) -> RelationParse:
    """Parse the relation from `standard_relation`, falling back to the raw field.

    Two rules matter for integrity:

    1. An operator outside :data:`RELATION_OPERATORS` is `unrecognised` — it is refused,
       never mapped to `=`. ChEMBL's `>>` ("not determined") is a *known-unknown*: the
       value is reported but its censoring is not, so it cannot be compared as exact.
    2. When `standard_relation` is empty the raw `relation` field is still consulted. A
       record whose raw relation is `--` (two records in the corpus) means "not
       determined"; reading the empty standardised field as `=` would promote it.
    """
    standard = _text(activity.get("standard_relation")).strip()
    if standard:
        hit = RELATION_OPERATORS.get(standard)
        if hit is not None:
            return RelationParse(standard, hit[0], hit[1], "standard_relation")
        outcome = (
            RELATION_NOT_DETERMINED if standard in NOT_DETERMINED_RELATIONS else RELATION_UNRECOGNISED
        )
        return RelationParse(standard, outcome, None, "standard_relation")

    raw_field = _text(activity.get("relation")).strip()
    if raw_field:
        outcome = (
            RELATION_NOT_DETERMINED if raw_field in NOT_DETERMINED_RELATIONS else RELATION_UNRECOGNISED
        )
        return RelationParse(raw_field, outcome, None, "relation")

    # No relation anywhere: the source reported a number and did not say how it relates to
    # the true value. That is **not** an equality — "=" is a claim the source never made —
    # and it is not a parse failure either, so the record is kept with the honest
    # `UNSPECIFIED` qualifier instead of being promoted or discarded. 2 172 rows of the
    # shipped build are in this state and were all published as `=`.
    return RelationParse("", RELATION_ABSENT, Qualifier.UNSPECIFIED, "none")


def _qualifier(raw: str | None) -> Qualifier | None:
    """Map a source relation to our qualifier, or `None` when it is not understood.

    Three outcomes, deliberately distinct:

    * a known operator maps to its qualifier (`RELATION_OPERATORS`);
    * an **absent** relation maps to `UNSPECIFIED` — the row is usable, but it is not an
      equality, because the source never claimed one. Returning `EXACT` here was the same
      class of error as promoting `>>`: it fabricated a measurement claim;
    * anything **unrecognised** returns `None`, which forces the caller to refuse the
      record with a stated reason.

    Kept as the narrow, string-in/qualifier-out entry point; :func:`_parse_relation` adds
    the outcome and the field the string came from.
    """
    if raw is None or not str(raw).strip():
        return Qualifier.UNSPECIFIED
    hit = RELATION_OPERATORS.get(str(raw).strip())
    return hit[1] if hit is not None else None


def _log_form(activity: dict[str, Any]) -> tuple[str, str, str] | None:
    """Detect a log-transformed endpoint label and its declared unit.

    Returns `(form, declared_unit, label)` where `form` is `log10` (the value is the
    base-10 log of the concentration) or `negative_log10` (the value is its negative,
    i.e. a p-scale), and `declared_unit` is the unit the label itself names — `M` when
    the label names none, `nM` for `Log IC50(nM)`, `uM` for `pIC50(uM)`.

    This is a **format** decision, made from the label alone: no magnitude is inspected,
    so a corrupt value cannot hide by looking like a different format.
    """
    label = _text(activity.get("type")).strip()
    if not label:
        label = _text(activity.get("standard_type")).strip()
    if not label:
        return None

    low = label.lower()
    form: str | None = None
    rest = ""
    if low.startswith("-log"):
        form, rest = _LOG_PREFIX_NEGATIVE_LOG10, label[4:]
    elif low.startswith("log"):
        form, rest = _LOG_PREFIX_LOG10, label[3:]
    elif label[0] == "p" and label[1:2].isupper():
        # pKi, pIC50, pA2 … but not Potency.
        form, rest = _LOG_PREFIX_NEGATIVE_LOG10, label[1:]
    if form is None:
        return None

    rest = rest.strip()
    if rest.lower().startswith("10"):
        rest = rest[2:].strip()
    declared_unit = "M"
    quantity = rest
    match = _LOG_QUANTITY_SUFFIX_RE.match(rest)
    if match:
        quantity = match.group("label")
        declared_unit = match.group("unit").strip()
    if quantity.strip().lower().replace("'", "") not in _LOG_QUANTITY_LABELS:
        return None
    if declared_unit not in TO_NM:
        # The label names a unit we cannot convert; the reconstruction is undefined.
        return form, declared_unit, label
    return form, declared_unit, label


@dataclass(frozen=True)
class Measurement:
    """Everything the parser decided about one activity's numeric measurement.

    Every field is populated even when the record is quarantined, so that the reason a
    row was excluded can be audited from the record alone: the raw text, the parsed
    decimal, the exponent, the relation, the units, the published value, the value
    reconstructed from the exponent, and the outcome.
    """

    activity_id: str
    standard_type: str
    endpoint: Endpoint | None
    units_raw: str
    relation: RelationParse
    numeric: NumericParse
    log_form: str | None
    log_declared_unit: str | None
    log_label: str | None
    exponent_raw: str
    exponent: Decimal | None
    factor: float | None
    unit_stored: str
    quantity: Decimal | None
    value_published_nm: Decimal | None
    value_reconstructed_nm: Decimal | None
    reconstruction_ratio: Decimal | None
    parse_status: str
    reason: str
    quarantined: bool
    notes: tuple[str, ...] = ()

    @property
    def value_nm(self) -> Decimal | None:
        """The stored quantity: nM for a molar endpoint, percent for a percent one."""
        return self.quantity

    def provenance(self) -> dict[str, str]:
        """The auditable conversion record, as plain strings."""
        return {
            "relation_raw": self.relation.raw,
            "relation_outcome": self.relation.outcome,
            "relation_field": self.relation.source_field,
            "value_raw": self.numeric.raw,
            "value_decimal": str(self.numeric.value) if self.numeric.value is not None else "",
            "units_raw": self.units_raw,
            "unit_stored": self.unit_stored,
            "log_label": self.log_label or "",
            "log_form": self.log_form or "",
            "log_declared_unit": self.log_declared_unit or "",
            "exponent_raw": self.exponent_raw,
            "value_published_nm": _dec(self.value_published_nm),
            "value_reconstructed_nm": _dec(self.value_reconstructed_nm),
            "reconstruction_ratio": _dec(self.reconstruction_ratio),
            "value_stored": _dec(self.quantity),
            "parse_status": self.parse_status,
        }

    def provenance_tokens(self) -> tuple[str, ...]:
        """`key=value` tokens for `transform_chain`."""
        return tuple(f"{k}={v}" for k, v in self.provenance().items())


def _dec(value: Decimal | None) -> str:
    """Render a Decimal in plain notation, so provenance stays greppable."""
    if value is None:
        return ""
    return format(value.normalize(), "f")


#: Tokens in `transform_chain` that carry parse provenance, as opposed to the
#: human-readable legacy entries.
_PROVENANCE_TOKEN_RE = re.compile(r"^(?P<key>[a-z][a-z0-9_]*)=(?P<value>.*)$")


def provenance_from_chain(chain: Iterable[str]) -> dict[str, str]:
    """Recover the parse provenance written into `transform_chain`."""
    out: dict[str, str] = {}
    for entry in chain or ():
        match = _PROVENANCE_TOKEN_RE.match(str(entry))
        if match:
            out[match.group("key")] = match.group("value")
    return out


def parse_measurement(activity: dict[str, Any]) -> Measurement:
    """Parse one ChEMBL activity's measurement, with an explicit outcome.

    The single conversion path used by :func:`activity_to_evidence` and by the audit
    script. Evaluation order is fixed and documented, because a record can break more
    than one rule and the bucket it lands in must be reproducible:

    1. endpoint mapping,
    2. relation operator,
    3. numeric presence / finiteness,
    4. percent endpoints (value kept in %),
    5. unit resolution (`%` on a molar endpoint is its own refusal),
    6. positivity of the concentration,
    7. conversion to nM,
    8. concentration ceiling (1 mol/L),
    9. log-transform reconstruction and cross-check against the published value.

    A record refused at any step keeps every field parsed so far: the outcome is a
    *quarantine*, not a discard.
    """
    activity_id = str(activity.get("activity_id"))
    standard_type = _text(activity.get("standard_type"))
    endpoint = STANDARD_TYPE_MAP.get(standard_type)
    # A more specific source `type` can override the coarser `standard_type`.
    #
    # `pA2` records arrive with standard_type='Kd' but are Schild functional antagonist potencies,
    # 90.9% from functional assays. Reading only `standard_type` filed them as binding Kd.
    _type_raw = _text(activity.get("type")).strip().lower()
    if _type_raw == "pa2":
        endpoint = Endpoint.PA2
    elif "apparent" in _type_raw or "(app)" in _type_raw.replace(" ", ""):
        # An apparent constant is conditional on the assay system and is not the thermodynamic
        # dissociation constant. Keyed on `type` because `standard_type` never carries 'Kd app' in
        # this snapshot - the fetch filter makes that mapping entry unreachable.
        if endpoint is Endpoint.KD:
            endpoint = Endpoint.KD_APPARENT
        elif endpoint is Endpoint.KI:
            endpoint = Endpoint.KI_APPARENT
    units_raw = _text(activity.get("standard_units")).strip()
    relation = _parse_relation(activity)
    numeric = _parse_decimal(activity.get("standard_value"))
    log = _log_form(activity)
    log_form, log_declared_unit, log_label = (log if log else (None, None, None))

    exponent_raw = ""
    exponent: Decimal | None = None
    if log_form is not None:
        raw_exponent = _parse_decimal(activity.get("value"))
        exponent_raw = raw_exponent.raw
        if raw_exponent.ok:
            exponent = raw_exponent.value

    def build(
        *,
        status: str,
        reason: str = "",
        factor: float | None = None,
        unit_stored: str = "",
        quantity: Decimal | None = None,
        published: Decimal | None = None,
        reconstructed: Decimal | None = None,
        ratio: Decimal | None = None,
        notes: tuple[str, ...] = (),
    ) -> Measurement:
        return Measurement(
            activity_id=activity_id,
            standard_type=standard_type,
            endpoint=endpoint,
            units_raw=units_raw,
            relation=relation,
            numeric=numeric,
            log_form=log_form,
            log_declared_unit=log_declared_unit,
            log_label=log_label,
            exponent_raw=exponent_raw,
            exponent=exponent,
            factor=factor,
            unit_stored=unit_stored,
            quantity=quantity,
            value_published_nm=published,
            value_reconstructed_nm=reconstructed,
            reconstruction_ratio=ratio,
            parse_status=status,
            reason=reason,
            quarantined=bool(reason),
            notes=notes,
        )

    if endpoint is None:
        return build(status="unmapped_type", reason="unmapped_type")

    if relation.qualifier is None:
        status = (
            "relation_not_determined"
            if relation.outcome == RELATION_NOT_DETERMINED
            else "relation_unrecognised"
        )
        return build(
            status=status,
            reason="unmapped_relation",
            notes=(f"relation {relation.raw!r} from {relation.source_field}",),
        )

    if not numeric.ok:
        status = "numeric_not_finite" if numeric.status == "non_finite" else "no_value"
        return build(status=status, reason="no_value", notes=(f"value status {numeric.status}",))

    if endpoint in PERCENT_ENDPOINTS:
        return build(
            status="ok_percent",
            unit_stored=units_raw or "%",
            quantity=numeric.value,
        )

    if units_raw == "%":
        # A percentage filed against a molar endpoint: the number is an effect size, so
        # there is no concentration to convert. Converting it would invent a potency.
        return build(status="unit_percent_on_molar_endpoint", reason="percent_unit")

    factor = TO_NM.get(units_raw)
    if factor is None:
        return build(status="unit_unconvertible", reason="unconvertible_unit")

    if numeric.value <= 0:
        return build(
            status="non_positive_value",
            reason="non_positive_value",
            factor=factor,
            notes=("a concentration must be positive; 0 or negative is not a measurement",),
        )

    published = numeric.value * Decimal(str(factor))
    reconstructed = _reconstruct(exponent, log_form, log_declared_unit)
    ratio: Decimal | None = None
    if reconstructed is not None and reconstructed != 0:
        ratio = published / reconstructed

    if published > MOLAR_CEILING_NM:
        return build(
            status="implausible_magnitude",
            reason="implausible_magnitude",
            factor=factor,
            published=published,
            reconstructed=reconstructed,
            ratio=ratio,
            notes=(f"above the 1 mol/L ceiling ({MOLAR_CEILING_NM} nM)",),
        )

    status = "ok_linear"
    if log_form is not None:
        if exponent is None:
            # The label says the value is an exponent and the exponent is missing: the
            # published number cannot be checked, so it is kept but flagged.
            status = "log_exponent_absent"
        elif reconstructed is None:
            return build(
                status="log_unit_unresolved",
                reason="log_transform_inconsistent",
                factor=factor,
                published=published,
                notes=(f"declared unit {log_declared_unit!r} is not convertible",),
            )
        else:
            if not (
                Decimal(1) / RECONSTRUCTION_FACTOR_TOLERANCE
                <= ratio
                <= RECONSTRUCTION_FACTOR_TOLERANCE
            ):
                return build(
                    status="log_transform_inconsistent",
                    reason="log_transform_inconsistent",
                    factor=factor,
                    published=published,
                    reconstructed=reconstructed,
                    ratio=ratio,
                    notes=(
                        "published standard_value does not follow from the stated exponent",
                    ),
                )
            status = "ok_log_molar"

    return build(
        status=status,
        factor=factor,
        unit_stored="nM",
        quantity=published,
        published=published,
        reconstructed=reconstructed,
        ratio=ratio,
    )


def _reconstruct(exponent: Decimal | None, form: str | None, declared_unit: str | None) -> Decimal | None:
    """Recompute the concentration in nM from a logged value.

    `Log X` carries the base-10 log of the concentration, `pX` / `-Log X` its negative.
    The label may name its own unit (`Log IC50(nM)`, `pIC50(uM)`); when it does not, the
    concentration is molar. The arithmetic is done in `Decimal`, so `10**4.11` is not
    first rounded to a float.
    """
    if exponent is None or form is None:
        return None
    factor = TO_NM.get((declared_unit or "M").strip())
    if factor is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 34
        ten = Decimal(10)
        if form == _LOG_PREFIX_LOG10:
            molar_nm = ten**exponent * Decimal(str(factor))
        else:
            molar_nm = ten ** (-exponent) * Decimal(str(factor))
    return molar_nm


def _text(value: Any) -> str:
    """Coerce a ChEMBL field to text.

    The ChEMBL API returns some fields as plain strings in older records and as
    nested objects in newer ones — `action_type` is a dict with an `action_type`
    key for annotated activities. Treating both shapes is required; assuming a
    string silently drops every annotated record.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("action_type", "value", "name", "label"):
            if isinstance(value.get(key), str):
                return value[key]
        return ""
    return str(value)


def _int_or_none(value: Any) -> int | None:
    """Coerce a ChEMBL field to int, or None.

    `potential_duplicate` arrives as 0/1 in this payload. Returning None for an unparseable value
    rather than 0 is deliberate: a flag we could not read must not be recorded as "not a
    duplicate", because that would assert something the source never said.
    """
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    """Coerce a ChEMBL field to float, or None.

    Used for `pchembl_value`, which is absent for 27% of records. Missing must stay missing: a
    computed potency of 0.0 would be a potency nobody measured.
    """
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None  # reject NaN


#: Endpoints that are direct binding quantities. `binding_only` is assigned only on
#: a binding assay when one of these is reported and no conflicting source action
#: claims a functional mechanism. IC50/EC50 are excluded: they are effect-size
#: endpoints and do not, by themselves, identify a binding-only measurement.
_BINDING_ENDPOINTS = frozenset({Endpoint.KI, Endpoint.KD})


def _mechanism_from_activity(
    activity: dict[str, Any], endpoint: Endpoint, target_family: str | None = None
) -> Mechanism:
    """Map a ChEMBL activity onto our mechanism vocabulary — conservatively.

    G-02: a family-specific reading is only made from the authoritative target
    family. Missing/unknown family or a class-inconsistent action stays UNKNOWN.
    G-03: binding-only is a modality statement, never a functional class; an assay
    with no explicit action annotation is not promoted by its endpoint alone.
    """
    action_raw = action_type_text(activity.get("action_type"))
    action = (action_raw or "").strip().upper()
    family = target_family_or_unknown(target_family)
    modality = assay_modality_for(activity.get("assay_type"))

    # Only binding and functional assays carry a target-mechanism interpretation
    # in this vocabulary. ADME, toxicity, physicochemical and unknown assay types
    # retain their raw source annotation and modality, but not a mechanism claim.
    if modality not in ("binding", "functional"):
        return Mechanism.UNKNOWN

    # A functional assay with no explicit source action never becomes
    # `binding_only` merely because its measured endpoint is Ki/Kd/IC50.
    if modality == "functional" and not action:
        return Mechanism.UNKNOWN

    # G-03: binding_only is a single explicit measurement assertion on a binding
    # assay only when the source calls it a binding agent or supplies an
    # unannotated direct binding constant (Ki/Kd). IC50/EC50 and other
    # effect-size endpoints never become binding_only by themselves. Explicit
    # source action annotations are still mapped below; functional_effect remains
    # None on every binding modality assay.
    if modality == "binding":
        if action == "BINDING AGENT":
            return (Mechanism.BINDING_ONLY
                    if endpoint in _BINDING_ENDPOINTS else Mechanism.UNKNOWN)
        if not action:
            return (Mechanism.BINDING_ONLY
                    if endpoint in _BINDING_ENDPOINTS else Mechanism.UNKNOWN)

    # Explicit actions are interpreted only within a compatible target family.
    # INHIBITOR is class-dependent: enzyme/kinase/transporter are class-specific;
    # receptor-side families have no INHIBITOR entry and therefore stay UNKNOWN.
    #
    # Phase 3.9.1.1 mapping review (rule version MECHANISM_MAPPING_VERSION):
    #   * ACTIVATOR is a generic "positive effect on protein function" annotation
    #     (ChEMBL description includes enzyme activation / clotting-precursor
    #     cleavage). It is NOT a receptor agonist; removed from all receptor maps
    #     and stays UNKNOWN. On functional assays functional_effect still records
    #     the source word `activator`, which is a source-effect label, not an
    #     agonist call.
    #   * BLOCKER and OPENER are ion-channel source terms ("negatively/positively
    #     effects the normal functioning of an ion channel"). They are mapped only
    #     for the ion_channel family; removed from gpcr and nuclear_receptor.
    #   * POSITIVE MODULATOR / NEGATIVE MODULATOR aliases are not present in the
    #     frozen source action vocabulary (the source uses the ALLOSTERIC forms).
    #     Their mapping to allosteric modulators is unresolved and was removed;
    #     if they appear they stay UNKNOWN and source_action_type is preserved.
    #   * Kinase + INHIBITOR -> ENZYME_INHIBITOR is an explicit category-level
    #     rule: kinases are enzymes and the vocabulary has no separate kinase
    #     inhibitor member. It asserts enzyme-class inhibition only, NOT a
    #     detailed mechanism (ATP-competitive, covalent, reversible, allosteric
    #     etc. are not implied). It does not assert a receptor mechanism.
    #   * BINDING AGENT is handled above for binding assays (Ki/Kd -> binding_only,
    #     otherwise UNKNOWN) and rejected as contradictory for functional assays.
    #     No common BINDING_AGENT table entry is needed.
    family_maps: dict[str, dict[str, Mechanism]] = {
        "enzyme": {
            "INHIBITOR": Mechanism.ENZYME_INHIBITOR,
            "SUBSTRATE": Mechanism.ENZYME_SUBSTRATE,
        },
        "transporter": {
            "INHIBITOR": Mechanism.TRANSPORTER_INHIBITOR,
            "SUBSTRATE": Mechanism.TRANSPORTER_SUBSTRATE,
            "RELEASER": Mechanism.TRANSPORTER_RELEASER,
        },
        "gpcr": {
            "AGONIST": Mechanism.AGONIST,
            "PARTIAL AGONIST": Mechanism.PARTIAL_AGONIST,
            "ANTAGONIST": Mechanism.ANTAGONIST,
            "INVERSE AGONIST": Mechanism.INVERSE_AGONIST,
            "POSITIVE ALLOSTERIC MODULATOR": Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            "NEGATIVE ALLOSTERIC MODULATOR": Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
            "ALLOSTERIC MODULATOR": Mechanism.ALLOSTERIC_MODULATOR_UNSPECIFIED,
        },
        "ion_channel": {
            "BLOCKER": Mechanism.CHANNEL_BLOCKER,
            "OPENER": Mechanism.CHANNEL_OPENER,
            "AGONIST": Mechanism.AGONIST,
            "PARTIAL AGONIST": Mechanism.PARTIAL_AGONIST,
            "ANTAGONIST": Mechanism.ANTAGONIST,
            "INVERSE AGONIST": Mechanism.INVERSE_AGONIST,
            "POSITIVE ALLOSTERIC MODULATOR": Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            "NEGATIVE ALLOSTERIC MODULATOR": Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
            "ALLOSTERIC MODULATOR": Mechanism.ALLOSTERIC_MODULATOR_UNSPECIFIED,
        },
        "kinase": {
            # Category-level rule; see comment above. Not a detailed mechanism.
            "INHIBITOR": Mechanism.ENZYME_INHIBITOR,
        },
        "nuclear_receptor": {
            "AGONIST": Mechanism.AGONIST,
            "PARTIAL AGONIST": Mechanism.PARTIAL_AGONIST,
            "ANTAGONIST": Mechanism.ANTAGONIST,
            "INVERSE AGONIST": Mechanism.INVERSE_AGONIST,
            "POSITIVE ALLOSTERIC MODULATOR": Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
            "NEGATIVE ALLOSTERIC MODULATOR": Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
            "ALLOSTERIC MODULATOR": Mechanism.ALLOSTERIC_MODULATOR_UNSPECIFIED,
        },
    }
    table = family_maps.get(family, {})
    if action == "BINDING AGENT":
        # Binding agent on a functional assay is contradictory for this vocabulary;
        # preserve the raw annotation but assert no functional mechanism.
        return Mechanism.UNKNOWN
    if action in table:
        # Explicit source action annotations map within the compatible target
        # family (binding assays already handled above for binding_only).
        return table[action]
    return Mechanism.UNKNOWN


def _technique(activity: dict[str, Any]) -> AssayTechnique:
    """Return the technique supported by explicit method evidence only.

    ``assay_type`` is a modality annotation, not a method.  Every B assay used to
    become FILTER_BINDING and every unrecognised F assay became PHENOTYPIC; both
    were over-inferences.  The classifier now returns UNKNOWN unless the assay
    description names a method (see ``np_core.data.technique``).
    """
    from .technique import classify_technique

    return classify_technique(activity).technique


def _technique_decision(activity: dict[str, Any]):
    from .technique import classify_technique

    return classify_technique(activity)


def _raw_scalar_text(value: Any) -> str | None:
    """Serialise a raw source scalar without normalising its content.

    Missing values stay None; an empty string is preserved as the empty string it
    was in the source. Numbers are stringified with str() so no precision is lost.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return str(value)


def _raw_json_text(value: Any) -> str | None:
    """Serialise a raw dict/list source field deterministically; None stays None."""
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def activity_to_evidence(
    activity: dict[str, Any],
    *,
    target_id: str | None,
    compound_key: str,
    target_family: str | None = None,
    target_chembl_id: str | None = None,
    target_identity_status: str | None = None,
    target_identity_rule: str | None = None,
) -> tuple[ExperimentalEvidence | None, str]:
    """Convert one ChEMBL activity to our evidence record.

    Returns ``(record, "")`` on success or ``(None, drop_reason)``. A drop reason is
    always one of the explicit codes below — never a silent skip:

    `unmapped_type`, `no_value`, `unconvertible_unit`, `percent_unit`,
    `unmapped_relation`, `non_positive_value`, `implausible_magnitude`,
    `log_transform_inconsistent`.

    The measurement itself is parsed by :func:`parse_measurement`; this function only
    assembles the record. `target_family` is required for a class-consistent mechanism
    mapping: the same `action_type` string means different things on an enzyme and on a
    receptor.
    """
    measurement = parse_measurement(activity)
    if measurement.quarantined:
        return None, measurement.reason

    endpoint = measurement.endpoint
    assert endpoint is not None  # parse_measurement refuses an unmapped type
    qualifier = measurement.relation.qualifier
    assert qualifier is not None  # parse_measurement refuses an unknown relation
    units = measurement.units_raw
    stored_unit = measurement.unit_stored
    stored_value = float(measurement.quantity)
    technique_decision = _technique_decision(activity)

    assay = AssayContext(
        technique=technique_decision.technique,
        technique_basis=technique_decision.basis,
        assay_type_raw=_text(activity.get("assay_type")) or None,
        assay_description=normalise_text(activity.get("assay_description"),
                                         field="assay_description"),
        target_organism=_text(activity.get("target_organism")) or None,
        target_variant=_text(activity.get("assay_variant_mutation")) or None,
        target_variant_accession=_text(activity.get("assay_variant_accession")) or None,
        bao_label=_text(activity.get("bao_label")) or None,
        radiologand=None,
    )
    document = _text(activity.get("document_chembl_id")) or None
    attribution = SourceAttribution(
        source="chembl",
        source_name="ChEMBL",
        record_id=str(activity.get("activity_id")),
        record_url=f"https://www.ebi.ac.uk/chembl/activity/index/#display_on_load=true&activity_id={activity.get('activity_id')}",
        retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        license_notice=CHEMBL_LICENSE,
        license_url=CHEMBL_LICENSE_URL,
        citation=(
            f"{_text(activity.get('document_journal')) or 'ChEMBL'} "
            f"{_text(activity.get('document_year'))}".strip()
        ),
    )

    action_text = action_type_text(activity.get("action_type"))
    modality = assay_modality_for(activity.get("assay_type"))
    family = target_family_or_unknown(target_family)
    effect = functional_effect_for(action_text, modality)

    technique_decision = _technique_decision(activity)
    raw_target_chembl = _text(activity.get("target_chembl_id")) or None
    resolved_chembl = target_chembl_id if target_chembl_id is not None else raw_target_chembl
    resolved_status = target_identity_status
    resolved_rule = target_identity_rule
    canonical_target_id = target_id
    if canonical_target_id is not None and str(canonical_target_id).upper().startswith("CHEMBL"):
        # Canonical namespace rule: a ChEMBL id is never an internal target_id.
        resolved_chembl = resolved_chembl or str(canonical_target_id)
        canonical_target_id = None
        if resolved_status is None:
            resolved_status = "UNRESOLVED"
            resolved_rule = "legacy_caller_passed_chembl_as_target_id"
    if resolved_status is None:
        if canonical_target_id is not None and str(canonical_target_id).strip():
            resolved_status = "RESOLVED"
            resolved_rule = "caller_supplied_internal_target_id"
        else:
            resolved_status = "UNRESOLVED"
            resolved_rule = "no_internal_target_id_supplied"
    if resolved_status != "RESOLVED":
        # An unresolved identity has no internal target id by contract.
        canonical_target_id = None

    evidence = ExperimentalEvidence(
        evidence_id=make_evidence_id(
            "chembl", str(activity.get("activity_id")), str(canonical_target_id or ""), compound_key
        ),
        compound_id=compound_key,
        target_id=canonical_target_id,
        endpoint=endpoint,
        value=stored_value,
        unit=stored_unit,
        qualifier=qualifier,
        mechanism=_mechanism_from_activity(activity, endpoint, target_family),
        assay=assay,
        attribution=attribution,
        replication_group=document,
        publication_doi=None,
        publication_pmid=None,
        data_validity_comment=normalise_text(activity.get("data_validity_comment"),
                                             field="data_validity_comment"),
        activity_comment=normalise_text(activity.get("activity_comment"),
                                        field="activity_comment"),
        # --- Phase 3.3.9: source fields v1 parsed past or discarded ------------------
        # Each of these exists in the payload. Retaining them makes the observation
        # independently inspectable: a reader can see the source's own text verdict, its
        # duplicate flag, and the specific assay the number came from, none of which the v1
        # artifact could answer.
        standard_text_value=_raw_scalar_text(activity.get("standard_text_value")),
        text_value=_raw_scalar_text(activity.get("text_value")),
        standard_text_value_normalized=normalise_text(activity.get("standard_text_value"),
                                                       field="standard_text_value"),
        text_value_normalized=normalise_text(activity.get("text_value"), field="text_value"),
        potential_duplicate=_int_or_none(activity.get("potential_duplicate")),
        assay_chembl_id=_text(activity.get("assay_chembl_id")) or None,
        document_chembl_id=_text(activity.get("document_chembl_id")) or None,
        source_record_id_secondary=_text(activity.get("record_id")) or None,
        bao_endpoint=_text(activity.get("bao_endpoint")) or None,
        bao_label=_text(activity.get("bao_label")) or None,
        src_id=_text(activity.get("src_id")) or None,
        pchembl_value=_float_or_none(activity.get("pchembl_value")),
        source_action_type=action_text,
        target_family=family,
        assay_modality=modality,
        functional_effect=effect,
        target_chembl_id=resolved_chembl,
        target_identity_status=resolved_status,
        target_identity_rule=resolved_rule,
        endpoint_raw=_raw_scalar_text(activity.get("standard_type")),
        type_raw=_raw_scalar_text(activity.get("type")),
        activity_comment_raw=_raw_scalar_text(activity.get("activity_comment")),
        data_validity_comment_raw=_raw_scalar_text(activity.get("data_validity_comment")),
        assay_description_raw=_raw_scalar_text(activity.get("assay_description")),
        molecule_chembl_id=_text(activity.get("molecule_chembl_id")) or None,
        parent_molecule_chembl_id=_text(activity.get("parent_molecule_chembl_id")) or None,
        action_type_raw=_raw_scalar_text(activity.get("action_type")),
        activity_properties_json=_raw_json_text(activity.get("activity_properties")),
        bao_format=_raw_scalar_text(activity.get("bao_format")),
        canonical_smiles=_raw_scalar_text(activity.get("canonical_smiles")),
        data_validity_description=_raw_scalar_text(activity.get("data_validity_description")),
        document_journal=_raw_scalar_text(activity.get("document_journal")),
        document_year=_raw_scalar_text(activity.get("document_year")),
        ligand_efficiency_json=_raw_json_text(activity.get("ligand_efficiency")),
        modality_raw=_raw_scalar_text(activity.get("modality")),
        molecule_pref_name=_raw_scalar_text(activity.get("molecule_pref_name")),
        qudt_units=_raw_scalar_text(activity.get("qudt_units")),
        standard_flag=_raw_scalar_text(activity.get("standard_flag")),
        standard_upper_value=_raw_scalar_text(activity.get("standard_upper_value")),
        target_pref_name=_raw_scalar_text(activity.get("target_pref_name")),
        target_tax_id=_raw_scalar_text(activity.get("target_tax_id")),
        toid=_raw_scalar_text(activity.get("toid")),
        source_units_raw=_raw_scalar_text(activity.get("units")),
        uo_units=_raw_scalar_text(activity.get("uo_units")),
        upper_value=_raw_scalar_text(activity.get("upper_value")),
        source_value_raw=_raw_scalar_text(activity.get("value")),
        standard_relation_raw=_raw_scalar_text(activity.get("standard_relation")),
        relation_source_raw=_raw_scalar_text(activity.get("relation")),
        relation_field=measurement.relation.source_field,
        pchembl_value_raw=_raw_scalar_text(activity.get("pchembl_value")),
        raw_activity_json=_raw_json_text(activity),
        transform_chain=(
            f"units:{units or 'none'}->{stored_unit} (factor {TO_NM.get(units, 1.0)})",
            f"standard_type:{measurement.standard_type}->endpoint:{endpoint.value}",
            f"relation:{measurement.relation.raw or 'null'}->qualifier:{qualifier.value}",
            *measurement.provenance_tokens(),
        ),
    )
    return evidence, ""


def ingest_target(
    *,
    target_id: str,
    chembl_target_id: str,
    cache_dir: Path,
    max_records: int | None = None,
    refresh: bool = False,
    target_family: str | None = None,
    allow_network: bool = True,
) -> tuple[list[ExperimentalEvidence], IngestionReport]:
    """Fetch and convert one target's activities.

    `compound_key` is derived from the ChEMBL canonical SMILES through a real
    RDKit parse + InChIKey, so the same molecule reached via a different source
    lands on the same key.

    `target_family` is passed through to the mechanism mapping. Omitting it does not
    fail, but the family becomes `unknown` and all class-specific action mappings are
    skipped (source_action_type and assay_modality are still preserved). Callers that
    have the authoritative target registry should pass `target.family`.
    """
    from ..chem.standardize import standardize
    from ..evidence.model import compound_key as make_compound_key

    raw = fetch_target_activities(
        chembl_target_id,
        cache_dir=cache_dir,
        refresh=refresh,
        max_records=max_records,
        allow_network=allow_network,
    )
    records: list[ExperimentalEvidence] = []
    dropped = {
        "unmapped_type": 0,
        "no_value": 0,
        "unconvertible_unit": 0,
        "percent_unit": 0,
        "unmapped_relation": 0,
        "non_positive_value": 0,
        "implausible_magnitude": 0,
        "log_transform_inconsistent": 0,
        "no_smiles": 0,
        "unparseable_structure": 0,
    }
    documents: set[str] = set()
    molecules: set[str] = set()
    smiles_cache: dict[str, str] = {}

    for activity in raw:
        smiles = activity.get("canonical_smiles")
        if not smiles:
            # Missing structure is its own refusal. It used to be counted as `no_value`,
            # which made the report say 4 880 records had no number when 137 of them had
            # a number and no molecule.
            dropped["no_smiles"] += 1
            continue
        key = smiles_cache.get(smiles)
        if key is None:
            try:
                structure = standardize(smiles, compute_tautomer=False)
                key = make_compound_key(structure.inchikey, structure.canonical_smiles)
            except Exception:
                # A structure we cannot parse is not an ambiguous *unit*. It was reported
                # under `dropped_ambiguous_unit` since the first build, which mislabelled
                # the 6 rows of one 530-atom peptide as a unit problem.
                dropped["unparseable_structure"] += 1
                continue
            smiles_cache[smiles] = key
        evidence, reason = activity_to_evidence(
            activity, target_id=target_id, compound_key=key, target_family=target_family
        )
        if evidence is None:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        records.append(evidence)
        if evidence.replication_group:
            documents.add(evidence.replication_group)
        molecules.add(key)

    report = IngestionReport(
        target_id=target_id,
        chembl_target_id=chembl_target_id,
        fetched=len(raw),
        kept=len(records),
        dropped_unmapped_type=dropped.get("unmapped_type", 0),
        dropped_no_value=dropped.get("no_value", 0),
        dropped_unconvertible_unit=dropped.get("unconvertible_unit", 0),
        dropped_ambiguous_unit=0,
        dropped_unmapped_relation=dropped.get("unmapped_relation", 0),
        dropped_no_smiles=dropped.get("no_smiles", 0),
        dropped_unparseable_structure=dropped.get("unparseable_structure", 0),
        dropped_percent_unit=dropped.get("percent_unit", 0),
        dropped_non_positive_value=dropped.get("non_positive_value", 0),
        dropped_implausible_magnitude=dropped.get("implausible_magnitude", 0),
        dropped_log_transform_inconsistent=dropped.get("log_transform_inconsistent", 0),
        n_documents=len(documents),
        n_molecules=len(molecules),
        notes=[
            "only standardised ChEMBL measurements ingested",
            "censored values retained with their qualifier",
            "absent pairs are unlabelled, not negative",
            "`dropped_ambiguous_unit` is retained as a zero-valued alias: it never "
            "described a unit, it described a structure that could not be parsed "
            "(now `dropped_unparseable_structure`)",
        ],
    )
    return records, report


def evidence_to_frame(records: Iterable[ExperimentalEvidence]) -> pd.DataFrame:
    """Flat table for benchmarking. Keeps every provenance column.

    Every emitted column is declared in :mod:`np_core.evidence.field_provenance`.
    Raw source fields are emitted beside their normalised counterparts; a reader can
    audit a conversion without re-reading the frozen payload.  ``raw_activity_json``
    carries the exact raw activity object so even a quarantined row loses nothing.
    """
    rows = []
    for r in records:
        provenance = provenance_from_chain(r.transform_chain)
        rows.append(
            {
                "evidence_id": r.evidence_id,
                "compound_key": r.compound_id,
                "target_id": r.target_id,
                "target_chembl_id": r.target_chembl_id,
                "target_identity_status": r.target_identity_status,
                "target_identity_rule": r.target_identity_rule,
                "endpoint": r.endpoint.value,
                "endpoint_raw": r.endpoint_raw,
                "type_raw": r.type_raw,
                "value": r.value,
                "unit": r.unit,
                "qualifier": r.qualifier.value,
                "mechanism": r.mechanism.value,
                "source_action_type": r.source_action_type,
                "target_family": r.target_family,
                "assay_modality": r.assay_modality,
                "functional_effect": r.functional_effect,
                "technique": r.assay.technique.value,
                "technique_basis": r.assay.technique_basis,
                "target_organism": r.assay.target_organism,
                "assay_type": r.assay.assay_type_raw,
                "replication_group": r.replication_group,
                "source": r.attribution.source if r.attribution else None,
                # `activity_id` is the measurement key; `source_record_id` is a legacy
                # alias only. `source_record_id_secondary` is ChEMBL's `record_id`.
                "activity_id": r.attribution.record_id if r.attribution else None,
                "source_record_id": r.attribution.record_id if r.attribution else None,
                "data_validity_comment": r.data_validity_comment,
                "data_validity_comment_raw": r.data_validity_comment_raw,
                "activity_comment": r.activity_comment,
                "activity_comment_raw": r.activity_comment_raw,
                "license_notice": r.attribution.license_notice if r.attribution else None,
                "relation_raw": provenance.get("relation_raw"),
                "relation_outcome": provenance.get("relation_outcome"),
                "value_raw": provenance.get("value_raw"),
                "units_raw": provenance.get("units_raw"),
                "source_value_raw": r.source_value_raw,
                "source_units_raw": r.source_units_raw,
                "standard_relation_raw": r.standard_relation_raw,
                "relation_source_raw": r.relation_source_raw,
                "relation_field": r.relation_field,
                "log_form": provenance.get("log_form"),
                "exponent_raw": provenance.get("exponent_raw"),
                "value_published_nm": provenance.get("value_published_nm"),
                "value_reconstructed_nm": provenance.get("value_reconstructed_nm"),
                "reconstruction_ratio": provenance.get("reconstruction_ratio"),
                "parse_status": provenance.get("parse_status"),
                "transform_chain": " | ".join(r.transform_chain),
                # --- source fields retained on the evidence record ----------------------
                "standard_text_value": r.standard_text_value,
                "text_value": r.text_value,
                "standard_text_value_normalized": r.standard_text_value_normalized,
                "text_value_normalized": r.text_value_normalized,
                "potential_duplicate": r.potential_duplicate,
                "assay_chembl_id": r.assay_chembl_id,
                "document_chembl_id": r.document_chembl_id,
                "source_record_id_secondary": r.source_record_id_secondary,
                "bao_endpoint": r.bao_endpoint,
                "bao_format": r.bao_format,
                "bao_label": r.bao_label,
                "src_id": r.src_id,
                "pchembl_value": r.pchembl_value,
                "pchembl_value_raw": r.pchembl_value_raw,
                "assay_description": r.assay.assay_description,
                "assay_description_raw": r.assay_description_raw,
                "target_organism": r.assay.target_organism,
                "assay_variant_mutation": r.assay.target_variant,
                "assay_variant_accession": r.assay.target_variant_accession,
                "molecule_chembl_id": r.molecule_chembl_id,
                "parent_molecule_chembl_id": r.parent_molecule_chembl_id,
                "action_type_raw": r.action_type_raw,
                "activity_properties_json": r.activity_properties_json,
                "canonical_smiles": r.canonical_smiles,
                "data_validity_description": r.data_validity_description,
                "document_journal": r.document_journal,
                "document_year": r.document_year,
                "ligand_efficiency_json": r.ligand_efficiency_json,
                "modality_raw": r.modality_raw,
                "molecule_pref_name": r.molecule_pref_name,
                "qudt_units": r.qudt_units,
                "standard_flag": r.standard_flag,
                "standard_upper_value": r.standard_upper_value,
                "target_pref_name": r.target_pref_name,
                "target_tax_id": r.target_tax_id,
                "toid": r.toid,
                "uo_units": r.uo_units,
                "upper_value": r.upper_value,
                "raw_activity_json": r.raw_activity_json,
            }
        )
    return pd.DataFrame(rows)

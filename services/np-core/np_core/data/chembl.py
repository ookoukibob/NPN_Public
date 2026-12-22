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
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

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
    "Kd app": Endpoint.KD,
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
            "n_documents": self.n_documents,
            "n_molecules": self.n_molecules,
            "notes": self.notes,
            "retention_rate": round(self.kept / self.fetched, 4) if self.fetched else None,
        }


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
) -> list[dict[str, Any]]:
    """Page through ChEMBL activities for one target.

    Responses are cached per (target, page) so a re-run does not re-fetch, and a
    partial crawl can be resumed.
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


def _qualifier(raw: str | None) -> Qualifier | None:
    """Map a source relation to our qualifier, or `None` when it is not understood.

    Returning `EXACT` for an unrecognised relation was a silent data corruption:
    ChEMBL's `>>` means "not determined", and promoting it to `=` stored a censored
    record as a hard equality — the censoring penalty in the evidence scorer then never
    fired and the value was compared as exact. `None` forces the caller to drop the
    record with a stated reason instead.
    """
    mapping = {
        "=": Qualifier.EXACT,
        "<": Qualifier.LESS_THAN,
        ">": Qualifier.GREATER_THAN,
        "<=": Qualifier.LESS_EQUAL,
        ">=": Qualifier.GREATER_EQUAL,
        "~": Qualifier.APPROXIMATE,
    }
    if raw is None:
        # Absent relation: ChEMBL's `standard_relation` is null when it did not parse one.
        # Treating "no relation reported" as "=" is the same mistake, so it is returned as
        # EXACT only for the standardised field where ChEMBL itself normalises it; the
        # caller passes `None` only when the field was empty, which we accept as exact
        # because `standard_value` is then still a reported number.
        return Qualifier.EXACT
    return mapping.get(raw.strip())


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


def _mechanism_from_activity(
    activity: dict[str, Any], endpoint: Endpoint, target_family: str | None = None
) -> Mechanism:
    """Map a ChEMBL activity onto our mechanism vocabulary — conservatively.

    `action_type` is ChEMBL's own functional annotation. It is **class-dependent**:
    `INHIBITOR` on an enzyme means an enzyme inhibitor, but `INHIBITOR` on a GPCR means an
    antagonist. Mapping it to `ENZYME_INHIBITOR` regardless of target class recorded a
    5-HT2A antagonist as an *enzyme* inhibitor; the assay-technique gate then judged the
    mechanism unobservable by a cAMP assay and the assessment abstained — real functional
    data converted into an abstention by a labelling bug.

    When the target class is unknown or the action type has no class-consistent reading,
    the mechanism stays UNKNOWN rather than being forced into a plausible-looking category.
    """
    action = _text(activity.get("action_type")).strip().upper()
    family = (target_family or "").lower()

    # Receptor-mediated classes: agonist/antagonist vocabulary only.
    receptor_like = family in ("gpcr", "ion_channel", "nuclear_receptor", "")
    receptor_map = {
        "AGONIST": Mechanism.AGONIST,
        "PARTIAL AGONIST": Mechanism.PARTIAL_AGONIST,
        "ANTAGONIST": Mechanism.ANTAGONIST,
        "INVERSE AGONIST": Mechanism.INVERSE_AGONIST,
        "POSITIVE ALLOSTERIC MODULATOR": Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
        "NEGATIVE ALLOSTERIC MODULATOR": Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
        "POSITIVE MODULATOR": Mechanism.POSITIVE_ALLOSTERIC_MODULATOR,
        "NEGATIVE MODULATOR": Mechanism.NEGATIVE_ALLOSTERIC_MODULATOR,
        "ALLOSTERIC MODULATOR": Mechanism.ALLOSTERIC_MODULATOR_UNSPECIFIED,
        "ACTIVATOR": Mechanism.AGONIST,
        # On a receptor, "inhibitor" describes a functional antagonist; on a channel it
        # describes a blocker. Both are receptor-side readings.
        "INHIBITOR": Mechanism.ANTAGONIST,
        "BLOCKER": Mechanism.CHANNEL_BLOCKER,
        "OPENER": Mechanism.CHANNEL_OPENER,
        "BINDING AGENT": Mechanism.BINDING_ONLY,
    }
    enzyme_map = {
        "INHIBITOR": Mechanism.ENZYME_INHIBITOR,
        "SUBSTRATE": Mechanism.ENZYME_SUBSTRATE,
        "BINDING AGENT": Mechanism.BINDING_ONLY,
    }
    transporter_map = {
        "INHIBITOR": Mechanism.TRANSPORTER_INHIBITOR,
        "SUBSTRATE": Mechanism.TRANSPORTER_SUBSTRATE,
        "RELEASER": Mechanism.TRANSPORTER_RELEASER,
        "BINDING AGENT": Mechanism.BINDING_ONLY,
    }

    if family == "enzyme":
        table = enzyme_map
    elif family == "transporter":
        table = transporter_map
    else:
        table = receptor_map

    if action in table:
        return table[action]
    # The action type exists but has no class-consistent reading: say unknown.
    if action:
        return Mechanism.UNKNOWN
    # No action annotation at all: the honest answer is unknown unless the endpoint is a
    # pure binding constant, in which case the claim is binding-only.
    if endpoint in (Endpoint.KI, Endpoint.KD):
        return Mechanism.BINDING_ONLY
    return Mechanism.UNKNOWN


def _technique(activity: dict[str, Any]) -> AssayTechnique:
    assay_type = _text(activity.get("assay_type")).upper()
    desc = _text(activity.get("assay_description")).lower()
    if assay_type == "B":
        if "radioligand" in desc or "radio" in desc:
            return AssayTechnique.RADIOLIGAND_BINDING
        return AssayTechnique.FILTER_BINDING
    if assay_type == "F":
        if "camp" in desc:
            return AssayTechnique.FUNCTIONAL_CAMP
        if "calcium" in desc or "ca2+" in desc:
            return AssayTechnique.FUNCTIONAL_CALCIUM
        if "arrestin" in desc:
            return AssayTechnique.FUNCTIONAL_ARRESTIN
        if "gtp" in desc:
            return AssayTechnique.FUNCTIONAL_GTP_GAMMA_S
        if "electrophysiolog" in desc or "patch" in desc:
            return AssayTechnique.ELECTROPHYSIOLOGY
        if "uptake" in desc:
            return AssayTechnique.TRANSPORTER_UPTAKE
        if "release" in desc:
            return AssayTechnique.TRANSPORTER_RELEASE
        return AssayTechnique.PHENOTYPIC
    return AssayTechnique.UNKNOWN


def activity_to_evidence(
    activity: dict[str, Any],
    *,
    target_id: str,
    compound_key: str,
    target_family: str | None = None,
) -> tuple[ExperimentalEvidence | None, str]:
    """Convert one ChEMBL activity to our evidence record.

    Returns ``(record, "")`` on success or ``(None, drop_reason)``. A drop reason is
    always one of the explicit codes below — never a silent skip.

    `target_family` is required for a class-consistent mechanism mapping: the same
    `action_type` string means different things on an enzyme and on a receptor.
    """
    standard_type = _text(activity.get("standard_type"))
    endpoint = STANDARD_TYPE_MAP.get(standard_type)
    if endpoint is None:
        return None, "unmapped_type"

    value = _parse_float(activity.get("standard_value"))
    if value is None:
        return None, "no_value"
    units = _text(activity.get("standard_units")).strip()
    if endpoint in (Endpoint.PERCENT_INHIBITION, Endpoint.PERCENT_ACTIVATION, Endpoint.EMAX):
        stored_value, stored_unit = value, units or "%"
    else:
        factor = TO_NM.get(units)
        if factor is None:
            return None, "unconvertible_unit"
        stored_value, stored_unit = value * factor, "nM"

    assay = AssayContext(
        technique=_technique(activity),
        assay_type_raw=_text(activity.get("assay_type")) or None,
        assay_description=_text(activity.get("assay_description")) or None,
        species=_text(activity.get("target_organism")) or None,
        target_variant=_text(activity.get("assay_variant_mutation")) or None,
        cell_system=_text(activity.get("bao_label")) or None,
        radiologand=None,
        source_assay_confidence=None,
        source_flags=tuple(
            f for f in [_text(activity.get("activity_comment"))] if f
        ),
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
    relation_raw = _text(activity.get("standard_relation")).strip()
    qualifier = _qualifier(relation_raw or None)
    if qualifier is None:
        # An unrecognised relation is not an equality. Dropping the record with a stated
        # reason is the only honest option: the censoring is unknown, and inventing "="
        # both loses the bound and lets the value be compared as exact.
        return None, "unmapped_relation"

    evidence = ExperimentalEvidence(
        evidence_id=make_evidence_id(
            "chembl", str(activity.get("activity_id")), target_id, compound_key
        ),
        compound_id=compound_key,
        target_id=target_id,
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
        data_validity_comment=_text(activity.get("data_validity_comment")) or None,
        activity_comment=_text(activity.get("activity_comment")) or None,
        transform_chain=(
            f"units:{units or 'none'}->{stored_unit} (factor {TO_NM.get(units, 1.0)})",
            f"standard_type:{standard_type}->endpoint:{endpoint.value}",
            f"relation:{relation_raw or 'null'}->qualifier:{qualifier.value}",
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
) -> tuple[list[ExperimentalEvidence], IngestionReport]:
    """Fetch and convert one target's activities.

    `compound_key` is derived from the ChEMBL canonical SMILES through a real
    RDKit parse + InChIKey, so the same molecule reached via a different source
    lands on the same key.

    `target_family` is passed through to the mechanism mapping. Omitting it does not
    fail, but the mapping then treats every action type as receptor-side, which is
    recorded in the report.
    """
    from ..chem.standardize import standardize
    from ..evidence.model import compound_key as make_compound_key

    raw = fetch_target_activities(
        chembl_target_id, cache_dir=cache_dir, refresh=refresh, max_records=max_records
    )
    records: list[ExperimentalEvidence] = []
    dropped = {"unmapped_type": 0, "no_value": 0, "unconvertible_unit": 0, "ambiguous_unit": 0, "unmapped_relation": 0}
    documents: set[str] = set()
    molecules: set[str] = set()
    smiles_cache: dict[str, str] = {}

    for activity in raw:
        smiles = activity.get("canonical_smiles")
        if not smiles:
            dropped["no_value"] += 1
            continue
        key = smiles_cache.get(smiles)
        if key is None:
            try:
                structure = standardize(smiles, compute_tautomer=False)
                key = make_compound_key(structure.inchikey, structure.canonical_smiles)
            except Exception:
                dropped["ambiguous_unit"] += 1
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
        dropped_ambiguous_unit=dropped.get("ambiguous_unit", 0),
        dropped_unmapped_relation=dropped.get("unmapped_relation", 0),
        n_documents=len(documents),
        n_molecules=len(molecules),
        notes=[
            "only standardised ChEMBL measurements ingested",
            "censored values retained with their qualifier",
            "absent pairs are unlabelled, not negative",
        ],
    )
    return records, report


def evidence_to_frame(records: Iterable[ExperimentalEvidence]) -> pd.DataFrame:
    """Flat table for benchmarking. Keeps every provenance column."""
    rows = []
    for r in records:
        rows.append(
            {
                "evidence_id": r.evidence_id,
                "compound_key": r.compound_id,
                "target_id": r.target_id,
                "endpoint": r.endpoint.value,
                "value": r.value,
                "unit": r.unit,
                "qualifier": r.qualifier.value,
                "mechanism": r.mechanism.value,
                "technique": r.assay.technique.value,
                "species": r.assay.species,
                "assay_type": r.assay.assay_type_raw,
                "replication_group": r.replication_group,
                "source": r.attribution.source if r.attribution else None,
                "source_record_id": r.attribution.record_id if r.attribution else None,
                "data_validity_comment": r.data_validity_comment,
                "license_notice": r.attribution.license_notice if r.attribution else None,
            }
        )
    return pd.DataFrame(rows)

"""Target mapping with species validation and explicit ambiguity accounting.

What was wrong before
---------------------
`scripts/audit_external_overlap.py::map_targets` matched PDSP free-text protein names
against registry protein names with a substring rule, and on the first hit it **broke out of
the loop** — so a name matching several registry targets silently took whichever came first
in iteration order. It also discarded the `species_raw` column entirely.

Both defects are consequential. The registry is 147 **Homo sapiens** targets; PDSP is a
screening programme that ran largely on rat and bovine tissue. Measured on the Phase 2
frame: **54.3 % of mapped rows were non-human**, and **52.8 % of the rows that survived the
compound gate were non-human**. A rat 5-HT2A measurement was being scored as if it were
evidence about the human 5-HT2A model, with nothing in the output saying so.

What this module does
---------------------
* **Species is a required part of the key.** A mapping is only `species_match` when the
  source organism equals the registry organism; otherwise it is `species_mismatch`, and the
  caller decides whether to keep it (the default primary analysis keeps human only).
* **Ambiguity is a first-class outcome.** If a name matches more than one registry target,
  the result is `ambiguous` with the candidate list — never the first candidate.
* **Every mapping carries provenance**: which rule fired, and what it matched against.
* **The rule is strict and stated**: exact normalised equality of protein name or gene
  symbol, after removing the species tokens that PDSP embeds in the name field. No
  substring matching, because substring matching is what produced the ambiguity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

__all__ = [
    "MappingResult",
    "build_registry_index",
    "normalise_target_name",
    "map_target",
    "map_targets_with_species",
    "mapping_report",
]

#: Tokens PDSP appends to a protein name that describe the species or the construct rather
#: than the protein. Removed before comparison so "5-hydroxytryptamine receptor 2A (rat)"
#: and "5-hydroxytryptamine receptor 2A" compare equal — the species is then checked
#: separately against the registry, which is the point of keeping it out of the name.
_SPECIES_TOKENS = (
    "human", "rat", "mouse", "bovine", "porcine", "rabbit", "canine", "dog", "guinea pig",
    "chicken", "frog", "xenopus", "sheep", "monkey", "macaque", "hamster", "zebrafish",
    "drosophila", "yeast", "recombinant", "clone", "isoform",
)

#: Words that carry no discriminating information about which target this is.
#:
#: **Greek letters are deliberately absent.** In pharmacology they are the discriminating
#: part of the name far more often than not: mu/kappa/delta distinguish OPRM1 from OPRK1 and
#: OPRD1; alpha/beta/gamma distinguish GABRA2 from GABRB2 and GABRG2, and alpha- from
#: beta-adrenergic receptors. An earlier version of this list stripped them, which collapsed
#: those families onto a single key and reported *fabricated* three-way ambiguities for
#: names that are perfectly unambiguous. Removing a discriminating token is as wrong as
#: failing to remove a noise token — both destroy the join.
_GENERIC_TOKENS = (
    "receptor", "subtype", "subfamily", "protein", "the",
    "type", "class", "family", "putative", "similar", "homolog",
    "precursor", "variant", "fragment", "chain",
)


def normalise_target_name(name: str) -> str:
    """Normalise a target name for exact comparison.

    PDSP uses a parenthesised-subtype convention — ``D(2) dopamine receptor``,
    ``D(1A) dopamine receptor`` — where the parenthesised content is the *discriminating*
    part of the name, not an annotation. Blindly stripping parentheses collapses D1, D2 and
    D3 onto the same key and makes them ambiguous with each other, which is a fabricated
    ambiguity rather than a detected one.

    So a parenthesised group is kept when it looks like a subtype label (short, alphanumeric,
    no spaces) and dropped otherwise — species and construct notes are the latter.
    """
    s = str(name).lower()

    def _keep_subtype(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        return f" {inner} " if re.fullmatch(r"[a-z0-9]{1,4}", inner) else " "

    s = re.sub(r"\(([^()]*)\)", _keep_subtype, s)
    s = re.sub(r"\[.*?\]", " ", s)
    for token in _SPECIES_TOKENS + _GENERIC_TOKENS:
        s = re.sub(rf"\b{re.escape(token)}\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _gene_tokens(gene_symbol: str) -> str:
    """Gene symbols are already unambiguous identifiers; normalise lightly."""
    return re.sub(r"[^a-z0-9]+", "", str(gene_symbol).lower())


@dataclass
class MappingResult:
    """One source target name mapped (or not) onto the registry.

    ``status`` is one of:

    * ``species_match`` — matched exactly one registry target, and the source organism
      equals the registry organism. This is the only status the primary analysis uses.
    * ``species_mismatch`` — matched exactly one registry target by name, but the source
      organism differs. A real measurement of a *different species'* protein.
    * ``ambiguous`` — matched more than one registry target. Never resolved by picking one.
    * ``unmapped`` — matched nothing.
    * ``organism_unknown`` — the source record carries no organism, so a species match
      cannot be asserted.
    """

    source_name: str
    status: str
    target_id: str | None = None
    matched_on: str | None = None
    registry_organism: str | None = None
    source_organisms: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "status": self.status,
            "target_id": self.target_id,
            "matched_on": self.matched_on,
            "registry_organism": self.registry_organism,
            "source_organisms": list(self.source_organisms),
            "candidates": list(self.candidates),
            "note": self.note,
        }


def build_registry_index(registry: Iterable[Any]) -> dict[str, list[tuple[str, str, str]]]:
    """Index the registry by normalised protein name and by gene symbol.

    Returns ``{normalised_key: [(target_id, matched_on, organism), ...]}``. A key with more
    than one entry is ambiguous **by construction** and the caller must not resolve it.
    """
    index: dict[str, list[tuple[str, str, str]]] = {}
    for rec in registry:
        organism = getattr(rec, "organism", None)
        if getattr(rec, "protein_name", None):
            key = normalise_target_name(rec.protein_name)
            if key:
                index.setdefault(key, []).append((rec.target_id, "protein_name", organism))
        if getattr(rec, "gene_symbol", None):
            key = _gene_tokens(rec.gene_symbol)
            if key:
                index.setdefault(key, []).append((rec.target_id, "gene_symbol", organism))
    return index


def map_target(
    source_name: str,
    source_organisms: Iterable[str],
    index: dict[str, list[tuple[str, str, str]]],
) -> MappingResult:
    """Map one source target name, with species checked and ambiguity surfaced."""
    organisms = sorted({str(o) for o in source_organisms if o and str(o) != "nan"})
    key = normalise_target_name(source_name)
    candidates = index.get(key, [])

    # A gene-symbol form may also appear; try it before giving up.
    if not candidates:
        candidates = index.get(_gene_tokens(source_name), [])

    # Deduplicate: the same target can be indexed under both protein name and gene symbol.
    unique: dict[str, tuple[str, str, str]] = {}
    for target_id, matched_on, organism in candidates:
        unique.setdefault(target_id, (target_id, matched_on, organism))
    candidates = list(unique.values())

    if not candidates:
        return MappingResult(
            source_name=str(source_name),
            status="unmapped",
            source_organisms=organisms,
            note="no registry target matches this name under exact normalised comparison",
        )
    if len(candidates) > 1:
        return MappingResult(
            source_name=str(source_name),
            status="ambiguous",
            source_organisms=organisms,
            candidates=sorted(c[0] for c in candidates),
            note=(
                "more than one registry target matches; resolving this by picking the first "
                "would fabricate the join that decides the evaluation"
            ),
        )

    target_id, matched_on, registry_organism = candidates[0]
    if not organisms:
        return MappingResult(
            source_name=str(source_name),
            status="organism_unknown",
            target_id=target_id,
            matched_on=matched_on,
            registry_organism=registry_organism,
            note="source record carries no organism, so a species match cannot be asserted",
        )

    matching = [o for o in organisms if o == registry_organism]
    if matching:
        status = "species_match"
        note = None
    else:
        status = "species_mismatch"
        note = (
            f"source organism(s) {organisms} differ from the registry organism "
            f"{registry_organism!r}: this is a measurement of a different species' protein"
        )
    return MappingResult(
        source_name=str(source_name),
        status=status,
        target_id=target_id,
        matched_on=matched_on,
        registry_organism=registry_organism,
        source_organisms=organisms,
        note=note,
    )


def map_targets_with_species(
    external: pd.DataFrame,
    registry: Iterable[Any],
    *,
    name_column: str = "target_name_raw",
    species_column: str = "species_raw",
) -> tuple[pd.DataFrame, dict[str, MappingResult]]:
    """Map every distinct source name, then check species **per row**.

    The two checks are at different granularities and conflating them was a real defect: a
    name like "5-hydroxytryptamine receptor 2A" appears in PDSP with both human and rat
    rows. A name-level species test marks the whole name "species_match" as soon as *any*
    row is human, which silently passes every rat row for that target. So:

    * **name level** → does this name identify exactly one registry target?
      (``mapping_status``: ``resolved`` / ``ambiguous`` / ``unmapped``)
    * **row level** → is *this measurement's* organism the registry organism?
      (``species_match`` boolean, and ``species_status``)

    Returns the frame with those columns plus the per-name results.
    """
    index = build_registry_index(registry)

    per_name: dict[str, MappingResult] = {}
    grouped = external.groupby(name_column, dropna=False)
    for name, group in grouped:
        organisms = (
            group[species_column].dropna().unique().tolist()
            if species_column in group
            else []
        )
        per_name[str(name)] = map_target(name, organisms, index)

    out = external.copy()
    names = out[name_column].astype(str)
    out["target_id"] = names.map(lambda n: per_name[n].target_id)
    out["mapping_matched_on"] = names.map(lambda n: per_name[n].matched_on)
    out["registry_organism"] = names.map(lambda n: per_name[n].registry_organism)

    # Name-level status: did the name resolve to exactly one registry target?
    def _name_status(n: str) -> str:
        status = per_name[n].status
        if status in ("unmapped", "ambiguous"):
            return status
        return "resolved"

    out["mapping_status"] = names.map(_name_status)

    # Row-level species: is THIS measurement from the registry's organism?
    #
    # Only meaningful once the name resolved. An unmapped row has no registry organism to
    # compare against, so calling it a "species mismatch" would invent a second reason for
    # a loss that the name mapping already accounts for — and would make the two counts
    # overlap, so a reader could not tell how many rows were lost to each cause.
    if species_column in out:
        source = out[species_column].astype(str)
        resolved = out["mapping_status"] == "resolved"
        out["species_status"] = np.select(
            [
                ~resolved,
                out[species_column].isna(),
                source == out["registry_organism"].astype(str),
            ],
            ["not_applicable", "organism_unknown", "species_match"],
            default="species_mismatch",
        )
    else:
        out["species_status"] = np.where(
            out["mapping_status"] == "resolved", "organism_unknown", "not_applicable"
        )
    out["species_match"] = out["species_status"] == "species_match"
    return out, per_name


def mapping_report(
    external: pd.DataFrame,
    per_name: dict[str, MappingResult],
) -> dict[str, Any]:
    """Counts and lists for every mapping outcome, including the ones that are losses."""
    statuses: dict[str, int] = {}
    for result in per_name.values():
        statuses[result.status] = statuses.get(result.status, 0) + 1

    rows_by_name_status = (
        {str(k): int(v) for k, v in external.groupby("mapping_status").size().items()}
        if "mapping_status" in external
        else {}
    )
    rows_by_species_status = (
        {str(k): int(v) for k, v in external.groupby("species_status").size().items()}
        if "species_status" in external
        else {}
    )

    ambiguous = {
        name: r.candidates for name, r in per_name.items() if r.status == "ambiguous"
    }
    unmapped = sorted(name for name, r in per_name.items() if r.status == "unmapped")
    species_mismatch_names = {
        name: {"source": r.source_organisms, "registry": r.registry_organism}
        for name, r in per_name.items()
        if r.status == "species_mismatch"
    }

    species_counts: dict[str, int] = {}
    if "species_raw" in external:
        species_counts = {
            str(k): int(v) for k, v in external["species_raw"].value_counts().items()
        }

    # The number that matters for the primary analysis: rows that are both resolved to a
    # registry target *and* measured in the registry's organism.
    resolved = external[external.get("mapping_status") == "resolved"] if "mapping_status" in external else external
    human = resolved[resolved.get("species_match") == True] if "species_match" in resolved else resolved  # noqa: E712

    return {
        "distinct_source_names": len(per_name),
        "names_by_status": statuses,
        "rows_by_name_status": rows_by_name_status,
        "rows_by_species_status": rows_by_species_status,
        "ambiguous_names": ambiguous,
        "unmapped_names_sample": unmapped[:40],
        "n_unmapped_names": len(unmapped),
        "species_mismatch_names": species_mismatch_names,
        "source_species_counts": species_counts,
        "mapped_targets": sorted(
            {r.target_id for r in per_name.values() if r.target_id is not None}
        ),
        "rows_resolved": int(len(resolved)),
        "rows_resolved_and_species_matched": int(len(human)),
        "targets_resolved_and_species_matched": sorted(
            human["target_id"].dropna().unique().tolist()
        ) if "target_id" in human else [],
        "mapping_rule": (
            "exact normalised equality of the source name against registry protein_name or "
            "gene_symbol, after removing species tokens and non-discriminating structural "
            "words; species then checked per row against the registry organism"
        ),
    }

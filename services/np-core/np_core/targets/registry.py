"""Target registry construction utilities.

The registry itself is data (`data/targets/cns_targets.json`), not code, so it can
be reviewed, versioned and extended without touching Python. This module gives
the code side: schema, validation, lookup helpers and the merge rule used when the
registry is reconciled against a live UniProt/ChEMBL fetch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

TargetFamily = Literal[
    "gpcr",
    "transporter",
    "ion_channel",
    "enzyme",
    "nuclear_receptor",
    "kinase",
    "other",
]

CNSRole = Literal[
    "primary",       # a canonical CNS drug target
    "secondary",     # CNS-relevant, usually downstream or modulatory
    "peripheral",    # relevant to CNS drug safety/PK rather than mechanism
]


@dataclass(frozen=True)
class TargetRecord:
    """One target in the CNS registry.

    Identity is explicit and multi-source: no display name is ever used as a key.
    """

    target_id: str                      #: internal stable id, e.g. "TGT_HTR2A_HUMAN"
    gene_symbol: str                    #: HGNC symbol, e.g. "HTR2A"
    protein_name: str
    family: TargetFamily
    subfamily: str
    organism: str                       #: NCBI taxon name, e.g. "Homo sapiens"
    taxid: int
    uniprot_id: str | None = None
    chembl_target_id: str | None = None
    #: Ligand-gated vs voltage-gated vs other channel class, GPCR class, etc.
    target_class: str | None = None
    cns_role: CNSRole = "primary"
    #: Neurotransmitter system(s) the target belongs to.
    systems: tuple[str, ...] = ()
    #: Known reference agonists/antagonists, as names — never used as identity.
    reference_ligands: tuple[str, ...] = ()
    #: Sequence length from UniProt, when fetched.
    sequence_length: int | None = None
    #: Whether a experimental structure exists in the PDB.
    pdb_structures: tuple[str, ...] = ()
    notes: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "gene_symbol": self.gene_symbol,
            "protein_name": self.protein_name,
            "family": self.family,
            "subfamily": self.subfamily,
            "organism": self.organism,
            "taxid": self.taxid,
            "uniprot_id": self.uniprot_id,
            "chembl_target_id": self.chembl_target_id,
            "target_class": self.target_class,
            "cns_role": self.cns_role,
            "systems": list(self.systems),
            "reference_ligands": list(self.reference_ligands),
            "sequence_length": self.sequence_length,
            "pdb_structures": list(self.pdb_structures),
            "notes": self.notes,
            "provenance": dict(self.provenance),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TargetRecord":
        return TargetRecord(
            target_id=d["target_id"],
            gene_symbol=d["gene_symbol"],
            protein_name=d["protein_name"],
            family=d["family"],
            subfamily=d["subfamily"],
            organism=d["organism"],
            taxid=int(d["taxid"]),
            uniprot_id=d.get("uniprot_id"),
            chembl_target_id=d.get("chembl_target_id"),
            target_class=d.get("target_class"),
            cns_role=d.get("cns_role", "primary"),
            systems=tuple(d.get("systems", [])),
            reference_ligands=tuple(d.get("reference_ligands", [])),
            sequence_length=d.get("sequence_length"),
            pdb_structures=tuple(d.get("pdb_structures", [])),
            notes=d.get("notes"),
            provenance=dict(d.get("provenance", {})),
        )


class TargetRegistry:
    """In-memory index over the registry file."""

    def __init__(self, records: list[TargetRecord], *, version: str, source: str):
        self._records = list(records)
        self.version = version
        self.source = source
        # Fail closed on both identity keys. A dict comprehension would silently
        # keep one record per key and make lookup order-dependent.
        id_duplicates = [k for k, v in _counts(r.target_id for r in self._records).items() if v > 1]
        if id_duplicates:
            raise ValueError(f"duplicate target_id in registry: {id_duplicates[:5]}")
        chembl_duplicates = [
            k for k, v in _counts(
                str(r.chembl_target_id).strip().upper()
                for r in self._records if r.chembl_target_id
            ).items() if v > 1
        ]
        if chembl_duplicates:
            raise ValueError(
                f"duplicate chembl_target_id in registry: {chembl_duplicates[:5]}"
            )
        self._by_id = {r.target_id: r for r in self._records}
        self._by_gene = {r.gene_symbol.upper(): r for r in self._records}
        self._by_uniprot = {r.uniprot_id: r for r in self._records if r.uniprot_id}
        self._by_chembl = {
            str(r.chembl_target_id).strip().upper(): r
            for r in self._records if r.chembl_target_id
        }

    # -- construction ------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "TargetRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = [TargetRecord.from_dict(d) for d in payload["targets"]]
        return cls(records, version=payload.get("version", "unversioned"), source=str(path))

    def dump(self, path: str | Path) -> None:
        payload = {
            "version": self.version,
            "schema_version": 1,
            "target_count": len(self._records),
            "targets": [r.to_dict() for r in self._records],
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # -- access ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    @property
    def records(self) -> list[TargetRecord]:
        return list(self._records)

    def get(self, target_id: str) -> TargetRecord | None:
        return self._by_id.get(target_id)

    def by_gene(self, symbol: str) -> TargetRecord | None:
        return self._by_gene.get(symbol.upper())

    def by_uniprot(self, accession: str) -> TargetRecord | None:
        return self._by_uniprot.get(accession)

    def by_chembl_target(self, chembl_target_id: str) -> TargetRecord | None:
        return self._by_chembl.get(str(chembl_target_id).strip().upper())

    def resolve(self, key: str) -> TargetRecord | None:
        """Resolve any of: internal id, gene symbol, UniProt accession, ChEMBL target id."""
        key = key.strip()
        return (
            self._by_id.get(key)
            or self._by_gene.get(key.upper())
            or self._by_uniprot.get(key.upper())
            or self._by_chembl.get(key.upper())
        )

    def filter(
        self,
        *,
        family: TargetFamily | None = None,
        system: str | None = None,
        cns_role: CNSRole | None = None,
    ) -> list[TargetRecord]:
        out = []
        for r in self._records:
            if family and r.family != family:
                continue
            if system and system.lower() not in [s.lower() for s in r.systems]:
                continue
            if cns_role and r.cns_role != cns_role:
                continue
            out.append(r)
        return out

    def families(self) -> dict[str, int]:
        return dict(_counts(r.family for r in self._records))

    def systems(self) -> dict[str, int]:
        counter: dict[str, int] = {}
        for r in self._records:
            for s in r.systems:
                counter[s] = counter.get(s, 0) + 1
        return dict(sorted(counter.items(), key=lambda kv: -kv[1]))

    def coverage_report(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "n_targets": len(self._records),
            "families": self.families(),
            "systems": self.systems(),
            "with_uniprot": sum(1 for r in self._records if r.uniprot_id),
            "with_chembl_target": sum(1 for r in self._records if r.chembl_target_id),
            "with_pdb": sum(1 for r in self._records if r.pdb_structures),
        }


def _counts(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out

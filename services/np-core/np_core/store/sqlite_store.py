"""Persistence layer: SQLite for identity/evidence, Parquet for bulk matrices.

Rationale for the choice
------------------------
* The evidence graph is small, highly relational, and needs transactional upserts
  with deterministic ids → SQLite (stdlib, zero-server, single file, auditable).
* Training matrices are large, columnar and read whole → Parquet.
* No graph database: the mechanism graph is a few thousand edges with typed
  provenance; recursive CTEs in SQLite answer every traversal we need, and adding
  Neo4j would add an operational dependency for no scientific gain. This is
  recorded as an explicit decision, not an omission.

Provenance round-trip
---------------------
Every evidence row stores its full source attribution JSON and a `payload_hash`.
Re-reading a row returns a value that re-serialises to the same hash — asserted
by `tests/test_store_roundtrip.py`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from ..chem.standardize import StandardizedStructure
from ..evidence.model import (
    AssayContext,
    AssayTechnique,
    ComputationalEvidence,
    Endpoint,
    ExperimentalEvidence,
    Mechanism,
    Qualifier,
    SourceAttribution,
    compound_key,
    now_iso,
    stable_json,
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS compound (
    compound_key TEXT PRIMARY KEY,
    identity_kind TEXT NOT NULL,
    canonical_smiles TEXT NOT NULL,
    inchikey TEXT,
    inchikey_skeleton TEXT,
    inchi TEXT,
    molecular_formula TEXT,
    molecular_weight REAL,
    exact_mass REAL,
    heavy_atom_count INTEGER,
    formal_charge INTEGER,
    name TEXT,
    raw_input TEXT,
    input_format TEXT,
    created_at TEXT NOT NULL,
    -- full StandardizedStructure JSON, so the transform chain survives round-trip
    standardization_json TEXT NOT NULL,
    standardization_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS target (
    target_id TEXT PRIMARY KEY,
    gene_symbol TEXT NOT NULL,
    protein_name TEXT NOT NULL,
    family TEXT NOT NULL,
    subfamily TEXT NOT NULL,
    organism TEXT NOT NULL,
    taxid INTEGER NOT NULL,
    uniprot_id TEXT,
    chembl_target_id TEXT,
    cns_role TEXT NOT NULL,
    systems_json TEXT NOT NULL,
    registry_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experimental_evidence (
    evidence_id TEXT PRIMARY KEY,
    compound_key TEXT NOT NULL,
    target_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    qualifier TEXT NOT NULL,
    mechanism TEXT NOT NULL,
    technique TEXT NOT NULL,
    assay_json TEXT NOT NULL,
    source TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    attribution_json TEXT NOT NULL,
    replication_group TEXT,
    publication_doi TEXT,
    publication_pmid TEXT,
    data_validity_comment TEXT,
    activity_comment TEXT,
    transform_chain_json TEXT NOT NULL,
    source_action_type TEXT,
    target_family TEXT,
    assay_modality TEXT,
    functional_effect TEXT,
    semantic_schema_version INTEGER NOT NULL DEFAULT 1,
    payload_hash TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_ee_compound ON experimental_evidence(compound_key);
CREATE INDEX IF NOT EXISTS ix_ee_target ON experimental_evidence(target_id);
CREATE INDEX IF NOT EXISTS ix_ee_target_endpoint ON experimental_evidence(target_id, endpoint);

CREATE TABLE IF NOT EXISTS computational_evidence (
    evidence_id TEXT PRIMARY KEY,
    compound_key TEXT NOT NULL,
    target_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    task TEXT NOT NULL,
    score REAL NOT NULL,
    score_kind TEXT NOT NULL,
    uncertainty REAL,
    uncertainty_kind TEXT,
    in_domain INTEGER,
    domain_detail_json TEXT NOT NULL,
    feature_set_version TEXT,
    inputs_hash TEXT,
    created_at TEXT NOT NULL,
    notes TEXT,
    payload_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_ce_compound ON computational_evidence(compound_key);
CREATE INDEX IF NOT EXISTS ix_ce_model ON computational_evidence(model_id, model_version);

CREATE TABLE IF NOT EXISTS mechanism_edge (
    edge_id TEXT PRIMARY KEY,
    source_node TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    relation TEXT NOT NULL,
    target_node TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    epistemic_status TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    confidence_statement TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_me_source ON mechanism_edge(source_node);

CREATE TABLE IF NOT EXISTS dataset_version (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    n_targets INTEGER NOT NULL,
    n_compounds INTEGER NOT NULL,
    split_definition TEXT,
    created_at TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS model_version (
    model_id TEXT NOT NULL,
    version TEXT NOT NULL,
    task TEXT NOT NULL,
    family TEXT,
    artifact_path TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    training_dataset_id TEXT,
    metrics_json TEXT NOT NULL,
    calibration_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    notes TEXT,
    PRIMARY KEY (model_id, version)
);
"""


def _hash(payload: Any) -> str:
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()


@dataclass
class StoreStats:
    compounds: int
    targets: int
    experimental_evidence: int
    computational_evidence: int
    mechanism_edges: int
    datasets: int
    models: int

    def to_dict(self) -> dict[str, int]:
        return {
            "compounds": self.compounds,
            "targets": self.targets,
            "experimental_evidence": self.experimental_evidence,
            "computational_evidence": self.computational_evidence,
            "mechanism_edges": self.mechanism_edges,
            "datasets": self.datasets,
            "models": self.models,
        }


#: Legacy assay keys written by earlier code versions, mapped to their corrected names.
#:
#: `species` was the TARGET organism, not an assay-system species, so it becomes `target_organism`.
#: `cell_system` held a BAO assay-format label, so it becomes `bao_label`.
#: `source_flags` and `source_assay_confidence` were removed outright - the first duplicated
#: `activity_comment`, the second could never hold a value - so they are dropped on read rather
#: than resurrected under a new name.
_LEGACY_ASSAY_KEYS = {
    "species": "target_organism",
    "cell_system": "bao_label",
}
_REMOVED_ASSAY_KEYS = frozenset({"source_flags", "source_assay_confidence"})


def _translate_legacy_assay_keys(payload: dict) -> dict:
    """Translate an `assay_json` payload from any prior schema to the current one.

    A row written before the rename still carries the old keys. Without this, reading an existing
    database raises TypeError, which is a schema migration problem masquerading as a code bug.
    """
    out: dict = {}
    for key, value in payload.items():
        if key in _REMOVED_ASSAY_KEYS:
            continue
        out[_LEGACY_ASSAY_KEYS.get(key, key)] = value
    # `AssayContext(**payload)` performs no type coercion, so a value serialized as a plain string
    # came back as a string while a freshly constructed record held the enum. That is a real
    # round-trip defect: identity comparisons across a store cycle failed.
    if isinstance(out.get("technique"), str):
        try:
            out["technique"] = AssayTechnique(out["technique"])
        except ValueError:
            out["technique"] = AssayTechnique.UNKNOWN
    return out


def _row_optional(row: sqlite3.Row, column: str) -> Any:
    """Read a column that may be absent from a pre-migration row mapping."""
    return row[column] if column in row.keys() else None


class EvidenceStore:
    """SQLite-backed evidence repository with deterministic, idempotent upserts."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._migrate_experimental_semantic_columns()
        self._conn.commit()

    def _migrate_experimental_semantic_columns(self) -> None:
        """Add the Phase 3.9.1 semantic columns to an existing SQLite store in place.

        Additive only: existing rows are preserved; the new columns are NULL for legacy rows,
        and `semantic_schema_version` defaults to 1. A legacy row's four semantic fields are
        therefore absent (`None`), never fabricated as `unknown`. New rows written by this
        build carry `semantic_schema_version=2`. No existing column is rewritten or dropped.
        """
        cols = {
            str(row[1])
            for row in self._conn.execute("PRAGMA table_info(experimental_evidence)").fetchall()
        }
        additions = (
            ("source_action_type", "TEXT"),
            ("target_family", "TEXT"),
            ("assay_modality", "TEXT"),
            ("functional_effect", "TEXT"),
            ("semantic_schema_version", "INTEGER NOT NULL DEFAULT 1"),
        )
        missing = [(name, decl) for name, decl in additions if name not in cols]
        if not missing:
            return
        # SQLite DDL is transactional: either every missing column is added or none is. A failed
        # or interrupted migration therefore cannot leave a half-migrated store that looks
        # current to `semantic_schema_version`.
        with self.transaction() as c:
            for name, decl in missing:
                c.execute(f"ALTER TABLE experimental_evidence ADD COLUMN {name} {decl}")

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- meta --------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO meta(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    # -- compounds ---------------------------------------------------------
    def upsert_compound(
        self, structure: StandardizedStructure, *, name: str | None = None
    ) -> str:
        key = compound_key(structure.inchikey, structure.canonical_smiles)
        payload = structure.to_dict()
        with self.transaction() as c:
            c.execute(
                """
                INSERT INTO compound(
                    compound_key, identity_kind, canonical_smiles, inchikey, inchikey_skeleton,
                    inchi, molecular_formula, molecular_weight, exact_mass, heavy_atom_count,
                    formal_charge, name, raw_input, input_format, created_at,
                    standardization_json, standardization_hash
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(compound_key) DO UPDATE SET
                    name = COALESCE(excluded.name, compound.name),
                    standardization_json = excluded.standardization_json,
                    standardization_hash = excluded.standardization_hash
                """,
                (
                    key,
                    structure.identity_kind,
                    structure.canonical_smiles,
                    structure.inchikey,
                    structure.inchikey_skeleton,
                    structure.inchi,
                    structure.molecular_formula,
                    structure.molecular_weight,
                    structure.exact_mass,
                    structure.heavy_atom_count,
                    structure.formal_charge,
                    name,
                    structure.raw,
                    structure.input_format,
                    now_iso(),
                    json.dumps(payload, ensure_ascii=False),
                    _hash(payload),
                ),
            )
        return key

    def get_compound(self, compound_key_value: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM compound WHERE compound_key=?", (compound_key_value,)
        ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["standardization"] = json.loads(out.pop("standardization_json"))
        return out

    def find_compound_by_inchikey(self, inchikey: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT compound_key FROM compound WHERE inchikey=?", (inchikey,)
        ).fetchone()
        return self.get_compound(row["compound_key"]) if row else None

    def upsert_compounds_from_dataset(
        self, rows: Iterable[dict[str, Any]], *, dataset_id: str
    ) -> int:
        """Bulk-insert compound identity rows derived from a dataset build.

        These rows did **not** go through the standardization pipeline in this
        process — the SMILES was already canonicalised when the dataset was built. The
        stored `standardization_json` therefore records that fact explicitly
        (`"standardization": {"skipped": ...}`) rather than fabricating an empty
        transform chain, which would claim the pipeline ran and found nothing to do.

        Re-standardizing 51 k compounds to populate a lookup table would take minutes
        and add no information: the dataset build already recorded the canonical form.
        """
        n = 0
        with self.transaction() as c:
            for row in rows:
                key = row.get("compound_key")
                if not key or not row.get("canonical_smiles"):
                    continue
                payload = {
                    "dataset_id": dataset_id,
                    "canonical_smiles": row["canonical_smiles"],
                    "inchikey": row.get("inchikey"),
                    "source": "dataset compound table",
                    "standardization": {
                        "skipped": (
                            "restored from the dataset build, which canonicalised this "
                            "structure before this process started; the transform chain "
                            "lives in the dataset manifest, not here"
                        )
                    },
                }
                c.execute(
                    """
                    INSERT INTO compound(
                        compound_key, identity_kind, canonical_smiles, inchikey,
                        inchikey_skeleton, inchi, molecular_formula, molecular_weight,
                        exact_mass, heavy_atom_count, formal_charge, name, raw_input,
                        input_format, created_at, standardization_json,
                        standardization_hash
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(compound_key) DO NOTHING
                    """,
                    (
                        key,
                        "inchikey" if row.get("inchikey") else "canonical_smiles",
                        row["canonical_smiles"],
                        row.get("inchikey"),
                        (row["inchikey"].split("-")[0] if row.get("inchikey") else None),
                        None,
                        row.get("molecular_formula"),
                        row.get("mol_weight"),
                        None,
                        None,
                        row.get("formal_charge"),
                        None,
                        row["canonical_smiles"],
                        "smiles",
                        now_iso(),
                        json.dumps(payload, ensure_ascii=False),
                        _hash(payload),
                    ),
                )
                n += 1
        return n

    # -- targets -----------------------------------------------------------
    def upsert_targets(self, records: Iterable[Any], *, registry_version: str) -> int:
        n = 0
        with self.transaction() as c:
            for r in records:
                c.execute(
                    """
                    INSERT INTO target(target_id, gene_symbol, protein_name, family, subfamily,
                        organism, taxid, uniprot_id, chembl_target_id, cns_role, systems_json,
                        registry_version)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(target_id) DO UPDATE SET
                        gene_symbol=excluded.gene_symbol,
                        protein_name=excluded.protein_name,
                        family=excluded.family,
                        subfamily=excluded.subfamily,
                        organism=excluded.organism,
                        taxid=excluded.taxid,
                        uniprot_id=excluded.uniprot_id,
                        chembl_target_id=excluded.chembl_target_id,
                        cns_role=excluded.cns_role,
                        systems_json=excluded.systems_json,
                        registry_version=excluded.registry_version
                    """,
                    (
                        r.target_id, r.gene_symbol, r.protein_name, r.family, r.subfamily,
                        r.organism, r.taxid, r.uniprot_id, r.chembl_target_id, r.cns_role,
                        json.dumps(list(r.systems)), registry_version,
                    ),
                )
                n += 1
        return n

    def get_target(self, target_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM target WHERE target_id=?", (target_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["systems"] = json.loads(out.pop("systems_json"))
        return out

    def list_targets(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM target ORDER BY family, subfamily, gene_symbol").fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["systems"] = json.loads(d.pop("systems_json"))
            out.append(d)
        return out

    def resolve_target(self, key: str) -> dict[str, Any] | None:
        key = key.strip()
        row = self._conn.execute(
            "SELECT * FROM target WHERE target_id=? OR upper(gene_symbol)=upper(?) "
            "OR upper(uniprot_id)=upper(?) OR upper(chembl_target_id)=upper(?)",
            (key, key, key, key),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["systems"] = json.loads(d.pop("systems_json"))
        return d

    # -- experimental evidence --------------------------------------------
    def upsert_experimental(self, records: Iterable[ExperimentalEvidence]) -> int:
        """Idempotent by `evidence_id`; re-ingestion cannot duplicate a measurement."""
        n = 0
        with self.transaction() as c:
            for r in records:
                attribution = r.attribution.to_dict() if r.attribution else {}
                payload = r.to_dict()
                c.execute(
                    """
                    INSERT INTO experimental_evidence(
                        evidence_id, compound_key, target_id, endpoint, value, unit, qualifier,
                        mechanism, technique, assay_json, source, source_record_id,
                        attribution_json, replication_group, publication_doi, publication_pmid,
                        data_validity_comment, activity_comment, transform_chain_json,
                        source_action_type, target_family, assay_modality, functional_effect,
                        semantic_schema_version, payload_hash, ingested_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(evidence_id) DO UPDATE SET
                        value=excluded.value, unit=excluded.unit,
                        qualifier=excluded.qualifier, mechanism=excluded.mechanism,
                        assay_json=excluded.assay_json, attribution_json=excluded.attribution_json,
                        source_action_type=excluded.source_action_type,
                        target_family=excluded.target_family,
                        assay_modality=excluded.assay_modality,
                        functional_effect=excluded.functional_effect,
                        semantic_schema_version=excluded.semantic_schema_version,
                        payload_hash=excluded.payload_hash
                    """,
                    (
                        r.evidence_id, r.compound_id, r.target_id, r.endpoint.value, r.value,
                        r.unit, r.qualifier.value, r.mechanism.value, r.assay.technique.value,
                        json.dumps(r.assay.to_dict(), ensure_ascii=False),
                        r.attribution.source if r.attribution else "internal",
                        r.attribution.record_id if r.attribution else r.evidence_id,
                        json.dumps(attribution, ensure_ascii=False),
                        r.replication_group, r.publication_doi, r.publication_pmid,
                        r.data_validity_comment, r.activity_comment,
                        json.dumps(list(r.transform_chain)),
                        r.source_action_type, r.target_family, r.assay_modality,
                        r.functional_effect, 2, _hash(payload), now_iso(),
                    ),
                )
                n += 1
        return n

    def experimental_for_compound(
        self, compound_key_value: str, *, target_id: str | None = None
    ) -> list[ExperimentalEvidence]:
        sql = "SELECT * FROM experimental_evidence WHERE compound_key=?"
        args: list[Any] = [compound_key_value]
        if target_id:
            sql += " AND target_id=?"
            args.append(target_id)
        sql += " ORDER BY target_id, endpoint, value, evidence_id"
        rows = self._conn.execute(sql, args).fetchall()
        return [self._row_to_experimental(r) for r in rows]

    def experimental_for_target(
        self, target_id: str, *, limit: int | None = None
    ) -> list[ExperimentalEvidence]:
        sql = "SELECT * FROM experimental_evidence WHERE target_id=? ORDER BY compound_key"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = self._conn.execute(sql, (target_id,)).fetchall()
        return [self._row_to_experimental(r) for r in rows]

    def _row_to_experimental(self, row: sqlite3.Row) -> ExperimentalEvidence:
        assay_payload = json.loads(row["assay_json"])
        assay = AssayContext(**_translate_legacy_assay_keys(assay_payload))
        attribution_dict = json.loads(row["attribution_json"])
        attribution = SourceAttribution(**attribution_dict) if attribution_dict else None
        return ExperimentalEvidence(
            evidence_id=row["evidence_id"],
            compound_id=row["compound_key"],
            target_id=row["target_id"],
            endpoint=Endpoint(row["endpoint"]),
            value=row["value"],
            unit=row["unit"],
            qualifier=Qualifier(row["qualifier"]),
            mechanism=Mechanism(row["mechanism"]),
            assay=assay,
            attribution=attribution,
            replication_group=row["replication_group"],
            publication_doi=row["publication_doi"],
            publication_pmid=row["publication_pmid"],
            data_validity_comment=row["data_validity_comment"],
            activity_comment=row["activity_comment"],
            transform_chain=tuple(json.loads(row["transform_chain_json"])),
            source_action_type=_row_optional(row, "source_action_type"),
            target_family=_row_optional(row, "target_family"),
            assay_modality=_row_optional(row, "assay_modality"),
            functional_effect=_row_optional(row, "functional_effect"),
        )

    # -- computational evidence -------------------------------------------
    def upsert_computational(self, records: Iterable[ComputationalEvidence]) -> int:
        n = 0
        with self.transaction() as c:
            for r in records:
                payload = r.to_dict()
                c.execute(
                    """
                    INSERT INTO computational_evidence(
                        evidence_id, compound_key, target_id, model_id, model_version, task,
                        score, score_kind, uncertainty, uncertainty_kind, in_domain,
                        domain_detail_json, feature_set_version, inputs_hash, created_at,
                        notes, payload_hash)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(evidence_id) DO UPDATE SET
                        score=excluded.score, uncertainty=excluded.uncertainty,
                        in_domain=excluded.in_domain, payload_hash=excluded.payload_hash
                    """,
                    (
                        r.evidence_id, r.compound_id, r.target_id, r.model_id, r.model_version,
                        r.task, r.score, r.score_kind, r.uncertainty, r.uncertainty_kind,
                        None if r.in_domain is None else int(r.in_domain),
                        json.dumps(r.domain_detail, ensure_ascii=False),
                        r.feature_set_version, r.inputs_hash, r.created_at, r.notes,
                        _hash(payload),
                    ),
                )
                n += 1
        return n

    def computational_for_compound(
        self, compound_key_value: str, *, model_id: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM computational_evidence WHERE compound_key=?"
        args: list[Any] = [compound_key_value]
        if model_id:
            sql += " AND model_id=?"
            args.append(model_id)
        sql += " ORDER BY target_id, model_id"
        rows = self._conn.execute(sql, args).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["domain_detail"] = json.loads(d.pop("domain_detail_json"))
            out.append(d)
        return out

    # -- mechanism graph ---------------------------------------------------
    def add_mechanism_edge(
        self,
        *,
        edge_id: str,
        source_node: str,
        source_kind: str,
        relation: str,
        target_node: str,
        target_kind: str,
        epistemic_status: str,
        evidence: dict[str, Any],
        confidence_statement: str,
    ) -> None:
        with self.transaction() as c:
            c.execute(
                """
                INSERT INTO mechanism_edge(edge_id, source_node, source_kind, relation,
                    target_node, target_kind, epistemic_status, evidence_json,
                    confidence_statement, created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(edge_id) DO UPDATE SET
                    evidence_json=excluded.evidence_json,
                    confidence_statement=excluded.confidence_statement
                """,
                (
                    edge_id, source_node, source_kind, relation, target_node, target_kind,
                    epistemic_status, json.dumps(evidence, ensure_ascii=False),
                    confidence_statement, now_iso(),
                ),
            )

    def edges_from(self, node: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM mechanism_edge WHERE source_node=? OR target_node=?", (node, node)
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["evidence"] = json.loads(d.pop("evidence_json"))
            out.append(d)
        return out

    def mechanism_paths(self, start: str, max_depth: int = 5) -> list[dict[str, Any]]:
        """Traverse the mechanism graph through the one implementation that guards status.

        This method previously walked the adjacency itself and returned raw edge rows with
        no `weakest_status`, no `caveat` and no `supports_conclusion` field — a second,
        unguarded traversal of the same graph that silently dropped invariant I9. It now
        delegates to `np_core.mechanism.MechanismGraph`, so there is exactly one traversal
        implementation and its epistemic-status propagation cannot be bypassed.
        """
        from ..mechanism.graph import MechanismEdge, MechanismGraph

        graph = MechanismGraph()
        rows = self._conn.execute(
            "SELECT * FROM mechanism_edge WHERE source_node=? OR target_node=?", (start, start)
        ).fetchall()
        seen: set[str] = set()
        frontier = [start]
        while frontier:
            node = frontier.pop()
            if node in seen:
                continue
            seen.add(node)
            for row in self._conn.execute(
                "SELECT * FROM mechanism_edge WHERE source_node=? OR target_node=?", (node, node)
            ).fetchall():
                edge = MechanismEdge(
                    edge_id=row["edge_id"],
                    source_node=row["source_node"],
                    source_kind=row["source_kind"],
                    relation=row["relation"],
                    target_node=row["target_node"],
                    target_kind=row["target_kind"],
                    epistemic_status=row["epistemic_status"],
                    evidence=json.loads(row["evidence_json"]),
                    confidence_statement=row["confidence_statement"],
                )
                graph.add(edge)
                for nxt in (row["source_node"], row["target_node"]):
                    if nxt not in seen:
                        frontier.append(nxt)
        return [p.to_dict() for p in graph.paths_from(start, max_depth=max_depth)]

    # -- registries --------------------------------------------------------
    def register_dataset(
        self, *, dataset_id: str, name: str, version: str, path: str, sha256: str,
        n_rows: int, n_targets: int, n_compounds: int, split_definition: str | None = None,
        notes: str | None = None,
    ) -> None:
        with self.transaction() as c:
            c.execute(
                """
                INSERT INTO dataset_version(dataset_id, name, version, path, sha256, n_rows,
                    n_targets, n_compounds, split_definition, created_at, notes)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    path=excluded.path, sha256=excluded.sha256, n_rows=excluded.n_rows,
                    n_targets=excluded.n_targets, n_compounds=excluded.n_compounds,
                    split_definition=excluded.split_definition
                """,
                (dataset_id, name, version, path, sha256, n_rows, n_targets, n_compounds,
                 split_definition, now_iso(), notes),
            )

    def list_datasets(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM dataset_version ORDER BY created_at DESC").fetchall()]

    def register_model(
        self, *, model_id: str, version: str, task: str, family: str | None,
        artifact_path: str, artifact_sha256: str, training_dataset_id: str | None,
        metrics: dict[str, Any], calibration: dict[str, Any], notes: str | None = None,
    ) -> None:
        with self.transaction() as c:
            c.execute(
                """
                INSERT INTO model_version(model_id, version, task, family, artifact_path,
                    artifact_sha256, training_dataset_id, metrics_json, calibration_json,
                    created_at, notes)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(model_id, version) DO UPDATE SET
                    artifact_path=excluded.artifact_path,
                    artifact_sha256=excluded.artifact_sha256,
                    metrics_json=excluded.metrics_json,
                    calibration_json=excluded.calibration_json
                """,
                (model_id, version, task, family, artifact_path, artifact_sha256,
                 training_dataset_id, json.dumps(metrics, ensure_ascii=False),
                 json.dumps(calibration, ensure_ascii=False), now_iso(), notes),
            )

    def list_models(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM model_version ORDER BY model_id, version").fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["calibration"] = json.loads(d.pop("calibration_json"))
            out.append(d)
        return out

    # -- stats -------------------------------------------------------------
    def stats(self) -> StoreStats:
        def count(table: str) -> int:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return StoreStats(
            compounds=count("compound"),
            targets=count("target"),
            experimental_evidence=count("experimental_evidence"),
            computational_evidence=count("computational_evidence"),
            mechanism_edges=count("mechanism_edge"),
            datasets=count("dataset_version"),
            models=count("model_version"),
        )

    def semantic_version_counts(self) -> dict[int, int]:
        """Rows per semantic_schema_version; version 1 rows are legacy/unclassified."""
        rows = self._conn.execute(
            "SELECT semantic_schema_version, COUNT(*) AS n FROM experimental_evidence "
            "GROUP BY semantic_schema_version ORDER BY semantic_schema_version"
        ).fetchall()
        return {int(r[0]): int(r[1]) for r in rows}

    def evidence_summary_by_target(self, compound_key_value: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT target_id, endpoint, COUNT(*) AS n, MIN(value) AS min_value,
                   MAX(value) AS max_value, COUNT(DISTINCT replication_group) AS n_groups
            FROM experimental_evidence WHERE compound_key=?
            GROUP BY target_id, endpoint ORDER BY target_id, endpoint
            """,
            (compound_key_value,),
        ).fetchall()
        return [dict(r) for r in rows]

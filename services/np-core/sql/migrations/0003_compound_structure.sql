-- Migration 0003: relational compound structure provenance.
--
-- Stage E of Phase 3.4.1. Until now the dataset builder recovered standardised SMILES by reopening
-- a Phase 3.3.10 Parquet file after obtaining the cohort through SQL. That is not SQL-first: the
-- structure source was a mutable local artifact outside the database, and nothing recorded which
-- version of it produced a given dataset.
--
-- Design notes:
--   * `structure_sha256` is a hash of the ISOMERIC canonical SMILES, so it preserves stereochemistry.
--     It is NOT a hash of the raw source SMILES: two different source strings can describe the same
--     molecule, and the identity of record is the standardised form.
--   * `compound_key` is unique per snapshot: one key maps to exactly one structure. A key with two
--     structures is a conflict the import refuses, rather than silently taking the first row.
--   * `standardization_version` is stored per row so a future re-standardisation is a new set of
--     rows rather than an overwrite of the old ones.
--   * Failed structures are stored with an explicit status and reason, never dropped.

BEGIN;

CREATE TABLE npn.compound_structure (
    snapshot_id             text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    compound_key            text NOT NULL,
    standardization_version text NOT NULL,
    --: Isomeric canonical SMILES. Stereochemistry preserved; this is the identity of record.
    canonical_smiles        text,
    --: InChIKey where available; the second block encodes stereo and layer information.
    inchikey                text,
    --: sha256 of the isomeric canonical SMILES. The join key for exact-molecule grouping, because
    --: comparing long SMILES strings directly is slow and whitespace-fragile.
    structure_sha256        char(64),
    standardization_status  text NOT NULL,
    standardization_reason  text,
    source_artifact         text,
    source_artifact_sha256  char(64),
    imported_at             timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (snapshot_id, compound_key, standardization_version),
    CONSTRAINT structure_status_known CHECK (standardization_status IN (
        'ok','no_structure','unparseable','size_policy','standardization_failed'
    )),
    -- A row claiming 'ok' must actually carry a structure and its hash.
    CONSTRAINT ok_implies_structure CHECK (
        standardization_status <> 'ok'
        OR (canonical_smiles IS NOT NULL AND structure_sha256 IS NOT NULL)
    )
);

CREATE INDEX compound_structure_hash
    ON npn.compound_structure (snapshot_id, structure_sha256);
CREATE INDEX compound_structure_inchikey
    ON npn.compound_structure (snapshot_id, inchikey);

-- Records which structure set a benchmark dataset was built against, so a dataset can be traced to
-- the exact structures it used rather than to "whatever the Parquet file held at the time".
CREATE TABLE benchmark.dataset_structure_source (
    dataset_version_id      bigint NOT NULL
        REFERENCES benchmark.dataset_version(dataset_version_id) ON DELETE CASCADE,
    snapshot_id             text NOT NULL,
    standardization_version text NOT NULL,
    source_artifact         text NOT NULL,
    source_artifact_sha256  char(64) NOT NULL,
    row_count               bigint NOT NULL,
    PRIMARY KEY (dataset_version_id)
);

INSERT INTO npn.schema_version (version, description)
VALUES (3, 'compound_structure provenance and dataset structure-source binding');

COMMIT;

-- NPN curated evidence schema, migration 0001.
--
-- Design rules this schema enforces rather than assumes:
--   * The raw ChEMBL snapshot stays immutable on disk. This database is a derived, regenerable
--     index over it, never the only copy of anything.
--   * `(target, compound, endpoint)` is NOT a unique key. It is not a safe identity for independent
--     source measurements; repeated measurements are scientifically distinct and must stay separate.
--   * A source activity is unique per (snapshot, source_activity_id). Re-importing different content
--     under the same identity must fail rather than overwrite.
--   * Apparent endpoints are distinct values, not folded into Ki/Kd.
--
-- Typed columns are used for everything that is filtered, joined, grouped or interpreted. JSONB is
-- reserved for source payload fragments that are never queried structurally.

BEGIN;

CREATE SCHEMA IF NOT EXISTS npn;
CREATE SCHEMA IF NOT EXISTS benchmark;
CREATE SCHEMA IF NOT EXISTS audit;

-- ---------------------------------------------------------------------------
-- Provenance and versioning
-- ---------------------------------------------------------------------------

CREATE TABLE npn.schema_version (
    version          integer PRIMARY KEY,
    applied_at       timestamptz NOT NULL DEFAULT now(),
    description      text NOT NULL
);

CREATE TABLE npn.dataset_snapshot (
    snapshot_id              text PRIMARY KEY,
    chembl_release           text NOT NULL,
    declared_scope           jsonb NOT NULL,
    -- All three hashes are retained and must never be treated as substitutes for one another.
    pages_only_sha256        char(64) NOT NULL,
    claims_bound_sha256      char(64) NOT NULL,
    integrity_attestation    char(64) NOT NULL,
    attestation_version      text NOT NULL,
    completeness_status      text NOT NULL,
    created_at               timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE npn.build_run (
    build_run_id       bigserial PRIMARY KEY,
    snapshot_id        text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    code_commit_sha    char(40),
    builder_script     text NOT NULL,
    builder_version    text NOT NULL,
    disposition_policy text NOT NULL,
    label_policy       text NOT NULL,
    annotation_policy  text NOT NULL,
    dependencies       jsonb NOT NULL,
    gate_passed        boolean NOT NULL,
    gate_detail        jsonb NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now(),
    -- A run that failed its own gate must not be silently presentable as a source of data.
    CONSTRAINT build_run_gate_consistent CHECK (gate_passed OR gate_detail ? 'failed')
);

CREATE TABLE npn.artifact (
    artifact_id      bigserial PRIMARY KEY,
    build_run_id     bigint NOT NULL REFERENCES npn.build_run(build_run_id) ON DELETE CASCADE,
    name             text NOT NULL,
    sha256           char(64) NOT NULL,
    row_count        bigint NOT NULL CHECK (row_count >= 0),
    column_count     integer NOT NULL CHECK (column_count >= 0),
    UNIQUE (build_run_id, name)
);

-- ---------------------------------------------------------------------------
-- Source layer
-- ---------------------------------------------------------------------------

CREATE TABLE npn.source_document (
    snapshot_id        text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    document_chembl_id text NOT NULL,
    PRIMARY KEY (snapshot_id, document_chembl_id)
);

CREATE TABLE npn.source_assay (
    snapshot_id      text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    assay_chembl_id  text NOT NULL,
    assay_type       text,
    bao_label        text,
    description      text,
    PRIMARY KEY (snapshot_id, assay_chembl_id)
);

CREATE TABLE npn.source_target (
    snapshot_id    text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    target_id      text NOT NULL,
    gene_symbol    text,
    -- The organism declared for the TARGET. Uniformly Homo sapiens here. This is NOT an
    -- assay-system species and must not be used as one.
    target_organism text,
    PRIMARY KEY (snapshot_id, target_id)
);

CREATE TABLE npn.source_activity (
    snapshot_id           text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    source_activity_id    text NOT NULL,
    -- The measurement key. Distinct from record_id, which is a cross-document anchor and NOT unique.
    compound_key          text,
    target_id             text,
    assay_chembl_id       text,
    document_chembl_id    text,
    src_id                integer,
    standard_type         text,
    -- The source's own more specific type, e.g. 'pA2', 'Kd apparent'. Endpoint resolution reads it.
    source_type           text,
    endpoint              text NOT NULL,
    qualifier             text NOT NULL,
    value_nm              double precision,
    standard_value_raw    text,
    standard_units_raw    text,
    standard_relation_raw text,
    standard_text_value   text,
    text_value            text,
    activity_comment      text,
    data_validity_comment text,
    assay_variant_mutation   text,
    assay_variant_accession  text,
    potential_duplicate   integer,
    pchembl_value         double precision,
    PRIMARY KEY (snapshot_id, source_activity_id),
    -- A potency must be positive and finite where present. A zero or negative concentration is not
    -- a measurement and must not enter as one.
    CONSTRAINT activity_value_positive CHECK (value_nm IS NULL OR value_nm > 0),
    CONSTRAINT activity_endpoint_known CHECK (endpoint IN (
        'ki','kd','ic50','ec50','kd_apparent','ki_apparent','pa2','other'
    ))
);

CREATE INDEX source_activity_target_endpoint
    ON npn.source_activity (snapshot_id, target_id, endpoint);
CREATE INDEX source_activity_document ON npn.source_activity (snapshot_id, document_chembl_id);
CREATE INDEX source_activity_compound ON npn.source_activity (snapshot_id, compound_key);

-- Exactly one disposition per activity per snapshot.
CREATE TABLE npn.source_disposition (
    snapshot_id        text NOT NULL,
    source_activity_id text NOT NULL,
    disposition        text NOT NULL,
    reason             text NOT NULL,
    PRIMARY KEY (snapshot_id, source_activity_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id) ON DELETE CASCADE,
    CONSTRAINT disposition_known CHECK (disposition IN (
        'quantitative_observation',
        'qualitative_source_assertion',
        'annotation_only',
        'no_compound_identity',
        'structure_outside_size_policy',
        'rejected',
        'unresolved'
    ))
);

-- ---------------------------------------------------------------------------
-- Curated evidence
-- ---------------------------------------------------------------------------

-- A source-declared categorical outcome with no number. Never a numeric affinity.
CREATE TABLE npn.qualitative_assertion (
    snapshot_id          text NOT NULL,
    source_activity_id   text NOT NULL,
    compound_key         text,
    target_id            text,
    endpoint             text,
    standard_text_value  text NOT NULL,
    text_value           text,
    document_chembl_id   text,
    assay_chembl_id      text,
    src_id               integer,
    is_screen_level      boolean NOT NULL,
    PRIMARY KEY (snapshot_id, source_activity_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id) ON DELETE CASCADE,
    -- The whole point: a qualitative assertion carries text, never a number.
    CONSTRAINT qualitative_has_no_number CHECK (standard_text_value IS NOT NULL)
);

CREATE TABLE npn.atomic_label (
    snapshot_id       text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    label_id          char(32) NOT NULL,
    -- The measurement this label was derived from. One label per source measurement.
    source_activity_id text NOT NULL,
    compound_key      text,
    target_id         text,
    endpoint          text NOT NULL,
    potency_log10_nm  double precision NOT NULL,
    source_value_nm   double precision NOT NULL,
    source_qualifier  text NOT NULL,
    label_policy      text NOT NULL,
    assay_chembl_id   text,
    document_chembl_id text,
    assay_type        text,
    PRIMARY KEY (snapshot_id, label_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id),
    -- A point label may only be derived from an exact measurement. This is the constraint that
    -- stops a censored or approximate value becoming an exact potency at the storage layer.
    CONSTRAINT label_requires_exact CHECK (source_qualifier = '='),
    CONSTRAINT label_value_positive CHECK (source_value_nm > 0)
);

-- NOTE on apparent endpoints.
--
-- An earlier draft of this schema forbade apparent endpoints from appearing in atomic_label on the
-- reasoning that a conditional constant is not a clean affinity. That was wrong: ki_apparent and
-- kd_apparent ARE exact measurements, of an apparent constant. The "apparent" qualifier lives in the
-- ENDPOINT value, not in the measurement qualifier, so banning them here would discard real exact
-- measurements. What must never happen is an apparent endpoint being RELABELLED as ki or kd, and
-- that is what the separate enum values prevent. The benchmark cohort views exclude them explicitly.

CREATE INDEX atomic_label_target_endpoint
    ON npn.atomic_label (snapshot_id, target_id, endpoint);
CREATE INDEX atomic_label_compound ON npn.atomic_label (snapshot_id, compound_key);
CREATE INDEX atomic_label_document ON npn.atomic_label (snapshot_id, document_chembl_id);

CREATE TABLE npn.label_evidence_link (
    snapshot_id        text NOT NULL,
    label_id           char(32) NOT NULL,
    source_activity_id text NOT NULL,
    relation           text NOT NULL,
    PRIMARY KEY (snapshot_id, label_id, source_activity_id, relation),
    FOREIGN KEY (snapshot_id, label_id)
        REFERENCES npn.atomic_label (snapshot_id, label_id) ON DELETE CASCADE
);

CREATE TABLE npn.interval_evidence (
    snapshot_id        text NOT NULL,
    source_activity_id text NOT NULL,
    endpoint           text NOT NULL,
    qualifier          text NOT NULL,
    concentration_nm   double precision,
    potency_lower      double precision,
    potency_upper      double precision,
    PRIMARY KEY (snapshot_id, source_activity_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id) ON DELETE CASCADE,
    CONSTRAINT interval_not_exact CHECK (qualifier <> '='),
    -- A DIRECTIONAL qualifier must carry a bound; an UNSPECIFIED relation must carry NEITHER.
    --
    -- 2,732 records have qualifier 'unspecified': the source states a value but no relation. An
    -- earlier draft required every interval row to have a bound, which would have forced those
    -- records to either fail the import or be given an invented direction. Leaving both bounds null
    -- is the only representation that does not assert a direction the source never stated.
    CONSTRAINT interval_bound_matches_qualifier CHECK (
        (qualifier = 'unspecified' AND potency_lower IS NULL AND potency_upper IS NULL)
        OR (qualifier <> 'unspecified' AND (potency_lower IS NOT NULL OR potency_upper IS NOT NULL))
    )
);

CREATE TABLE npn.approximate_evidence (
    snapshot_id        text NOT NULL,
    source_activity_id text NOT NULL,
    endpoint           text NOT NULL,
    concentration_nm   double precision,
    potency_approx     double precision,
    potency_error      text NOT NULL,
    usable_as_point    boolean NOT NULL DEFAULT false,
    PRIMARY KEY (snapshot_id, source_activity_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id) ON DELETE CASCADE,
    CONSTRAINT approximate_never_a_point CHECK (usable_as_point = false)
);

CREATE TABLE npn.comment_annotation (
    snapshot_id        text NOT NULL,
    source_activity_id text NOT NULL,
    activity_comment   text NOT NULL,
    comment_normalised text NOT NULL,
    policy_version     text NOT NULL,
    PRIMARY KEY (snapshot_id, source_activity_id),
    FOREIGN KEY (snapshot_id, source_activity_id)
        REFERENCES npn.source_activity (snapshot_id, source_activity_id) ON DELETE CASCADE
);

-- ---------------------------------------------------------------------------
-- Benchmark metadata
-- ---------------------------------------------------------------------------

CREATE TABLE benchmark.dataset_version (
    dataset_version_id bigserial PRIMARY KEY,
    name               text NOT NULL,
    version            text NOT NULL,
    snapshot_id        text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    -- The scientific definition is a FILE with a hash, not a mutable view. A view alone cannot
    -- reproduce a historical dataset after it is edited.
    query_path         text NOT NULL,
    query_sha256       char(64) NOT NULL,
    query_parameters   jsonb NOT NULL,
    schema_version     integer NOT NULL,
    code_commit_sha    char(40),
    row_count          bigint NOT NULL CHECK (row_count >= 0),
    dataset_sha256     char(64) NOT NULL,
    manifest           jsonb NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now(),
    UNIQUE (name, version)
);

CREATE TABLE benchmark.split_run (
    split_run_id       bigserial PRIMARY KEY,
    dataset_version_id bigint NOT NULL REFERENCES benchmark.dataset_version(dataset_version_id)
        ON DELETE CASCADE,
    split_kind         text NOT NULL,
    seed               bigint NOT NULL,
    manifest_sha256    char(64) NOT NULL,
    manifest           jsonb NOT NULL,
    created_at         timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT split_kind_known CHECK (split_kind IN (
        'compound_identity','scaffold_disjoint','document_holdout'
    ))
);

CREATE TABLE benchmark.split_assignment (
    split_run_id    bigint NOT NULL REFERENCES benchmark.split_run(split_run_id) ON DELETE CASCADE,
    source_activity_id text NOT NULL,
    compound_key    text NOT NULL,
    scaffold        text,
    document_chembl_id text,
    partition       text NOT NULL,
    PRIMARY KEY (split_run_id, source_activity_id),
    CONSTRAINT partition_known CHECK (partition IN ('train','validation','test'))
);

CREATE TABLE benchmark.model_run (
    model_run_id    bigserial PRIMARY KEY,
    split_run_id    bigint NOT NULL REFERENCES benchmark.split_run(split_run_id) ON DELETE CASCADE,
    model_family    text NOT NULL,
    config          jsonb NOT NULL,
    seed            bigint NOT NULL,
    is_negative_control boolean NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE benchmark.metric (
    metric_id       bigserial PRIMARY KEY,
    model_run_id    bigint NOT NULL REFERENCES benchmark.model_run(model_run_id) ON DELETE CASCADE,
    partition       text NOT NULL,
    metric_name     text NOT NULL,
    value           double precision,
    n_observations  bigint NOT NULL,
    n_compounds     bigint NOT NULL,
    UNIQUE (model_run_id, partition, metric_name)
);

-- ---------------------------------------------------------------------------
-- Import bookkeeping: idempotency and refusal to silently overwrite
-- ---------------------------------------------------------------------------

CREATE TABLE audit.import_run (
    import_run_id    bigserial PRIMARY KEY,
    snapshot_id      text NOT NULL REFERENCES npn.dataset_snapshot(snapshot_id),
    build_run_id     bigint NOT NULL REFERENCES npn.build_run(build_run_id),
    artifact_sha256  char(64) NOT NULL,
    -- A fingerprint over the canonical content of what was imported. Re-importing the same
    -- identity with a different fingerprint must fail rather than overwrite.
    content_fingerprint char(64) NOT NULL,
    row_counts       jsonb NOT NULL,
    status           text NOT NULL,
    started_at       timestamptz NOT NULL DEFAULT now(),
    finished_at      timestamptz,
    CONSTRAINT import_status_known CHECK (status IN (
        'staged','validated','published','rolled_back','failed'
    ))
);

CREATE TABLE audit.reconciliation (
    reconciliation_id bigserial PRIMARY KEY,
    import_run_id     bigint NOT NULL REFERENCES audit.import_run(import_run_id) ON DELETE CASCADE,
    check_name        text NOT NULL,
    expected          text,
    actual            text,
    passed            boolean NOT NULL,
    detail            jsonb,
    UNIQUE (import_run_id, check_name)
);

INSERT INTO npn.schema_version (version, description)
VALUES (1, 'curated evidence schema: snapshots, source layer, typed evidence, labels, benchmark metadata');

COMMIT;

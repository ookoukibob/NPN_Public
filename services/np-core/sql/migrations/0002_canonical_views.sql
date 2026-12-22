-- Canonical scientific views, migration 0002.
--
-- These views are executable scientific definitions, not conveniences. Every consumer - export,
-- audit, split generation, training - reads the SAME view. If eligibility changes, a NEW versioned
-- view is created; an existing one is never silently redefined.

BEGIN;

-- ---------------------------------------------------------------------------
-- Disposition accounting
-- ---------------------------------------------------------------------------

CREATE VIEW npn.v_disposition_accounting AS
SELECT
    d.snapshot_id,
    d.disposition,
    count(*)::bigint AS n_activities
FROM npn.source_disposition d
GROUP BY d.snapshot_id, d.disposition;

-- ---------------------------------------------------------------------------
-- Measurement-level evidence, one row per source activity with its disposition
-- ---------------------------------------------------------------------------

CREATE VIEW npn.v_source_activity_full AS
SELECT
    a.snapshot_id,
    a.source_activity_id,
    a.compound_key,
    a.target_id,
    a.endpoint,
    a.qualifier,
    a.value_nm,
    a.assay_chembl_id,
    a.document_chembl_id,
    a.src_id,
    a.standard_type,
    a.source_type,
    t.target_organism,
    a.activity_comment,
    a.data_validity_comment,
    a.assay_variant_mutation,
    a.assay_variant_accession,
    a.potential_duplicate,
    d.disposition,
    d.reason AS disposition_reason
FROM npn.source_activity a
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
-- The target's organism lives on the target, not on the activity. Joining rather than denormalising
-- keeps it a single fact per target.
LEFT JOIN npn.source_target t
  ON t.snapshot_id = a.snapshot_id
 AND t.target_id = a.target_id;

-- Exact point measurements only. The qualifier test lives here and nowhere else.
CREATE VIEW npn.v_exact_measurement AS
SELECT *
FROM npn.v_source_activity_full
WHERE disposition = 'quantitative_observation'
  AND qualifier = '=';

CREATE VIEW npn.v_interval_measurement AS
SELECT *
FROM npn.v_source_activity_full
WHERE disposition = 'quantitative_observation'
  AND qualifier IN ('>','>=','<','<=','unspecified');

CREATE VIEW npn.v_approximate_measurement AS
SELECT *
FROM npn.v_source_activity_full
WHERE disposition = 'quantitative_observation'
  AND qualifier = '~';

-- ---------------------------------------------------------------------------
-- Label integrity
-- ---------------------------------------------------------------------------

CREATE VIEW audit.v_label_provenance AS
SELECT
    l.snapshot_id,
    l.label_id,
    l.source_activity_id,
    l.target_id,
    l.endpoint,
    l.potency_log10_nm,
    l.source_value_nm,
    (9.0 - (ln(l.source_value_nm) / ln(10.0::double precision))) AS recomputed_potency,
    abs(l.potency_log10_nm - (9.0 - (ln(l.source_value_nm) / ln(10.0::double precision)))) AS potency_error,
    a.endpoint AS activity_endpoint,
    a.qualifier AS activity_qualifier,
    (a.source_activity_id IS NOT NULL) AS resolves_to_activity,
    (a.endpoint = l.endpoint) AS endpoint_matches
FROM npn.atomic_label l
LEFT JOIN npn.source_activity a
  ON a.snapshot_id = l.snapshot_id
 AND a.source_activity_id = l.source_activity_id;

-- ---------------------------------------------------------------------------
-- NOTE: there is deliberately NO DRD2 cohort view here.
--
-- An earlier revision defined `benchmark.drd2_ki_eligible_v1` as a view. Independent review found it
-- had drifted from the canonical query file: the view omitted the disposition predicate that the .sql
-- file requires, and both were documented as "the single definition". Two definitions of one cohort
-- is exactly the failure this architecture exists to prevent.
--
-- The cohort definition now lives ONLY in `services/np-core/sql/queries/benchmarks/drd2_ki/`, as a
-- versioned file with a recorded sha256. A view can be edited in place and leaves no hash; a file
-- cannot change without producing a different hash, which the dataset manifest records.
--
-- Use np_core.db.query.run_query("benchmarks/drd2_ki/eligible_v2", {...}).

INSERT INTO npn.schema_version (version, description)
VALUES (2, 'canonical views: dispositions, measurement classes, label provenance; cohort definitions live in sql/queries as versioned files');

COMMIT;

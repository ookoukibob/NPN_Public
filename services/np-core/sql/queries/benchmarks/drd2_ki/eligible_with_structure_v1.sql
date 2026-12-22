-- @version: 1
-- @description: DRD2 Ki cohort WITH validated standardised structure, for benchmark construction.
-- @consumer: dataset builder, split generation, feature generation
--
-- Supersedes the pattern where the builder obtained the cohort via SQL and then reopened a
-- Phase 3.3.10 Parquet file for SMILES. Routine construction now reads structures from PostgreSQL
-- like every other field.
--
-- The eligibility predicate is IDENTICAL to eligible_v2; this query only adds the structure join.
-- A test asserts the two return the same activity ID set, so the two cannot drift.

SELECT
    l.snapshot_id,
    l.source_activity_id,
    l.compound_key,
    l.target_id,
    l.endpoint,
    l.source_value_nm              AS ki_nm,
    l.potency_log10_nm             AS pki,
    l.assay_chembl_id,
    l.document_chembl_id,
    l.assay_type,
    a.src_id,
    a.assay_variant_mutation,
    a.potential_duplicate,
    a.data_validity_comment,
    cs.canonical_smiles,
    cs.inchikey,
    cs.structure_sha256,
    cs.standardization_version
FROM npn.atomic_label l
JOIN npn.source_activity a
  ON a.snapshot_id = l.snapshot_id
 AND a.source_activity_id = l.source_activity_id
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
-- LEFT JOIN deliberately: a compound with no structure row must still appear so the builder can
-- record a structure failure rather than silently losing the measurement.
LEFT JOIN npn.compound_structure cs
  ON cs.snapshot_id = l.snapshot_id
 AND cs.compound_key = l.compound_key
WHERE l.snapshot_id = %(snapshot_id)s
  AND l.target_id = 'TGT_DRD2_HUMAN'
  AND l.endpoint = 'ki'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  AND l.assay_type = 'B'
  AND l.potency_log10_nm > 0
ORDER BY l.source_activity_id

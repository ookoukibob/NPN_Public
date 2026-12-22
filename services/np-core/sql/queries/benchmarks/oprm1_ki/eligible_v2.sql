-- @version: 2
-- @description: OPRM1 Ki canonical cohort — stratified, because assay_type does not track the estimand.
-- @consumer: dataset export, exclusions, splits, features, training, audit
--
-- v1 FILTERED ON assay_type = 'B' AND THAT WAS WRONG. Independent review produced a decisive pair:
--
--   CHEMBL4031999  assay_type = 'B'  "Displacement of [3H]-DAMGO from recombinant human MOR ...
--                                     after 60 mins by liquid scintillation counting"   (8 rows, ADMITTED)
--   CHEMBL5144870  assay_type = 'T'  "Displacement of [3H]-DAMGO from recombinant human MOR ...
--                                     measured after 2 hrs by microbeta scintillation counting" (10 rows, EXCLUDED)
--
-- Two assays measuring the same thing with the same radioligand, split by a curator code. 31 of the
-- 93 rows v1 excluded as `non_binding_assay` describe displacement explicitly.
--
-- So for OPRM1 too, assay_type does not identify the estimand. v2 uses the assay DESCRIPTION to
-- attach a stratum and requires the caller to choose:
--
--   'displacement'   description says displacement / radioligand / binding
--   'other'          no displacement wording; reported, not silently included
--
-- This is stricter than v1 in one sense (it does not admit a 'B' row merely for being coded 'B')
-- and more complete in another (it admits a displacement row coded 'T').
--
-- Patterns are bound parameters: psycopg parses a bare percent sign as a placeholder, and a query
-- taking parameters cannot contain one literally.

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
    sa.bao_label,
    a.src_id,
    a.assay_variant_mutation,
    a.potential_duplicate,
    a.data_validity_comment,
    cs.canonical_smiles,
    cs.inchikey,
    cs.structure_sha256,
    cs.standardization_version,
    ctx.assay_context
FROM npn.atomic_label l
JOIN npn.source_activity a
  ON a.snapshot_id = l.snapshot_id
 AND a.source_activity_id = l.source_activity_id
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
JOIN npn.source_assay sa
  ON sa.snapshot_id = l.snapshot_id
 AND sa.assay_chembl_id = l.assay_chembl_id
LEFT JOIN npn.compound_structure cs
  ON cs.snapshot_id = l.snapshot_id
 AND cs.compound_key = l.compound_key
CROSS JOIN LATERAL (
    SELECT
        CASE
            WHEN sa.description ILIKE %(pat_displacement_1)s
              OR sa.description ILIKE %(pat_displacement_2)s
              OR sa.description ILIKE %(pat_displacement_3)s THEN 'displacement'
            ELSE 'other'
        END AS assay_context
) ctx
WHERE l.snapshot_id = %(snapshot_id)s
  AND l.target_id = 'TGT_OPRM1_HUMAN'
  AND l.endpoint = 'ki'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  -- ADME is a disposition study, never an affinity
  AND l.assay_type <> 'A'
  AND l.potency_log10_nm > 0
  AND (%(assay_context)s::text IS NULL OR ctx.assay_context = %(assay_context)s::text)
ORDER BY l.source_activity_id

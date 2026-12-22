-- @version: 3
-- @description: KCNH2 IC50 canonical cohort — assay-context STRATA, no single mixed estimand.
-- @consumer: dataset export, exclusions, splits, features, training, audit
--
-- v1 WAS WRONG, refuted by independent review with records:
--
--   v1's contract said "binding-displacement surrogates are NOT the same estimand", then admitted
--   2,502 rows whose own descriptions say "Displacement of [3H]dofetilide from human ERG"
--   (CHEMBL1827362 n=217, CHEMBL1107671 n=104, CHEMBL948183 n=76, ...), plus 85 rows mentioning
--   CYP. The filter was an assay FORMAT (bao_label), and format does not separate channel block
--   from radioligand displacement: both appear as 'cell-based format' and 'single protein format'
--   in near-equal proportion. The mixture could not be filtered out; the estimand was
--   under-specified.
--
-- v3 stops pretending one filter yields one estimand. A derived, deterministic `assay_context`
-- stratum is attached:
--
--   'displacement'       description says displacement / radioligand / binding assay
--   'functional_block'   description says inhibit / block / patch clamp / current / flux
--   'unclassified'       neither matched; reported, never silently merged in
--
-- The classification reads the depositor's own assay description, because no structured field
-- carries it. That is a partition by what the depositor wrote the assay was, not a biological
-- inference from a substring. Unclassifiable records stay 'unclassified'.
--
-- IMPLEMENTATION NOTE: LIKE patterns are bound parameters, not literals. psycopg treats a bare  percent  as
-- a placeholder and only honours  percent  percent  when NO parameters are supplied - so with bound parameters any
-- literal percent breaks the query. Each pattern is therefore passed in as its own parameter, and
-- the alternatives are OR-ed predicates.
--
-- A consumer wanting ONE coherent task must select a stratum. Passing NULL returns all strata with
-- the label attached, so the mixture is visible rather than hidden.

SELECT
    l.snapshot_id,
    l.source_activity_id,
    l.compound_key,
    l.target_id,
    l.endpoint,
    l.source_value_nm              AS ic50_nm,
    l.potency_log10_nm             AS pic50,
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
              OR sa.description ILIKE %(pat_displacement_3)s  THEN 'displacement'
            WHEN sa.description ILIKE %(pat_functional_1)s
              OR sa.description ILIKE %(pat_functional_2)s
              OR sa.description ILIKE %(pat_functional_3)s
              OR sa.description ILIKE %(pat_functional_4)s
              OR sa.description ILIKE %(pat_functional_5)s    THEN 'functional_block'
            ELSE 'unclassified'
        END AS assay_context
) ctx
WHERE l.snapshot_id = %(snapshot_id)s
  AND l.target_id = 'TGT_KCNH2_HUMAN'
  AND l.endpoint = 'ic50'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  AND sa.bao_label IN ('single protein format', 'cell-based format', 'cell membrane format',
                       'assay format', 'organism-based format', 'tissue-based format')
  -- ADME is a disposition study, not a potency of any kind
  AND l.assay_type <> 'A'
  -- a description naming a different enzyme family is not a KCNH2 measurement
  AND (sa.description IS NULL
       OR (sa.description NOT ILIKE %(pat_cyp_1)s AND sa.description NOT ILIKE %(pat_cyp_2)s))
  AND l.potency_log10_nm > 0
  -- optional stratum selection: NULL returns every stratum with the label visible
  AND (%(assay_context)s::text IS NULL OR ctx.assay_context = %(assay_context)s::text)
ORDER BY l.source_activity_id

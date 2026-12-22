-- @version: 2
-- @description: KCNH2 IC50 canonical cohort v2 — assay-context STRATA, no single mixed estimand.
-- @consumer: dataset export, exclusions, splits, features, training, audit
--
-- v1 WAS WRONG, and an independent review refuted it with records:
--
--   v1's contract stated that "binding-displacement surrogates are NOT the same estimand", then
--   admitted 2,502 rows whose own assay descriptions say "Displacement of [3H]dofetilide from human
--   ERG" (CHEMBL1827362 n=217, CHEMBL1107671 n=104, CHEMBL948183 n=76, ...), plus 85 rows
--   mentioning CYP. The filter was an assay FORMAT (bao_label), and format does not separate a
--   channel-block measurement from a radioligand displacement: both appear as 'cell-based format'
--   and 'single protein format' in near-equal proportion.
--
--   The mixture could not be removed by choosing a better bao_label. The estimand itself was
--   under-specified: KCNH2 IC50 records cover at least two chemically distinct questions.
--
-- v2 stops pretending one filter yields one estimand. It adds a derived, deterministic
-- `assay_context` stratum:
--
--   'displacement'       description says displacement / radioligand / binding
--   'functional_block'   description says inhibit / block / patch clamp / current / flux
--   'unclassified'       neither pattern matched; reported, never silently merged in
--
-- The classification reads the depositor's own assay description, because no structured field
-- carries this information. It is a partition by what the depositor wrote the assay was - not an
-- inference about biology from a substring. Records it cannot classify stay 'unclassified'.
--
-- A consumer that wants one coherent task must select a stratum. Selecting none returns all strata
-- WITH the label attached, so the mixture is visible rather than hidden.
--
-- Pattern literals are passed as bind parameters (%(p_displacement)s etc.) because a bare '%' inside
-- a psycopg query is parsed as a placeholder.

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
    CASE
        WHEN sa.description ILIKE %(p_displacement)s THEN 'displacement'
        WHEN sa.description ILIKE %(p_functional)s   THEN 'functional_block'
        ELSE 'unclassified'
    END AS assay_context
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
  AND (sa.description IS NULL OR sa.description NOT ILIKE %(p_cyp)s)
  AND l.potency_log10_nm > 0
  -- optional stratum selection; NULL means all strata, with the label visible
  AND (%(assay_context)s IS NULL OR
       CASE
           WHEN sa.description ILIKE %(p_displacement)s THEN 'displacement'
           WHEN sa.description ILIKE %(p_functional)s   THEN 'functional_block'
           ELSE 'unclassified'
       END = %(assay_context)s)
ORDER BY l.source_activity_id

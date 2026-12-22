-- @version: 4
-- @description: DRD2 Ki eligibility, with the potency column named for what it actually is.
-- @consumer: dataset export, audits, splits, training
--
-- Why v4 exists (a naming defect, not a scientific change):
--
-- `atomic_label.potency_log10_nm` holds 9 - log10(Ki in nM), which is -log10(Ki in M), i.e. pKi.
-- The two expressions are algebraically identical, so every stored VALUE is correct - verified as
-- maximum absolute error 0.0 across 50,000 labels. But the column NAME reads as "-log10 of the
-- nanomolar value", which for Ki = 0.003 nM would be 2.52, not the stored 11.52. A consumer reading
-- the name rather than the definition would compute a number 9 units away from the truth.
--
-- v4 therefore exposes the same quantity under the honest name `pki`, and retains
-- `potency_log10_nm` as an alias so no existing consumer breaks silently. The eligibility predicate
-- is byte-for-byte the v2 rule; only the projection changes. `eligible_v2` remains authoritative for
-- cohort MEMBERSHIP and is unchanged.

SELECT
    l.snapshot_id,
    l.source_activity_id,
    l.compound_key,
    l.target_id,
    l.endpoint,
    l.source_value_nm                    AS ki_nm,
    l.potency_log10_nm                   AS pki,
    l.potency_log10_nm                   AS potency_log10_nm,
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

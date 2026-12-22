-- @version: 1
-- @description: DRD2 Ki benchmark cohort, canonical selection.
-- @consumer: dataset export, exclusion audit, split generation, feature generation, training
--
-- This file is the ONLY place the DRD2 Ki eligibility rule is expressed. Export, audit, splits and
-- training all read this query. If a criterion changes, create drd2_ki_eligible_v2.sql; never edit
-- this file, because a published dataset must remain reproducible from the definition that built it.
--
-- Eligibility, all applied here:
--   * the validated DRD2 target
--   * endpoint exactly 'ki'  (NOT ki_apparent, pa2, kd, ic50, ec50)
--   * source qualifier exactly '='  (NOT censored >, >=, <, <=; NOT approximate ~)
--   * a finite positive concentration
--   * a disposition of quantitative_observation
--
-- Values are already normalised to nM by the ingestion layer, so pKi uses that value directly.
-- pKi = 9 - log10(Ki in nM), expressed with ln() to avoid log(base, x) type ambiguity.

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
    a.data_validity_comment
FROM npn.atomic_label l
JOIN npn.source_activity a
  ON a.snapshot_id = l.snapshot_id
 AND a.source_activity_id = l.source_activity_id
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
WHERE l.snapshot_id = %(snapshot_id)s
  AND l.target_id = 'TGT_DRD2_HUMAN'
  AND l.endpoint = 'ki'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
ORDER BY l.source_activity_id

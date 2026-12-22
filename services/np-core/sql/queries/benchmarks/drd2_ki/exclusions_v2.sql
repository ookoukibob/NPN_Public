-- @version: 2
-- @description: Why each DRD2 record is excluded from the Ki benchmark (v2 rules).
-- @consumer: exclusion reporting, benchmark manifest

SELECT
    a.snapshot_id,
    a.source_activity_id,
    a.endpoint,
    a.qualifier,
    a.source_type,
    a.value_nm,
    a.assay_variant_mutation,
    l.assay_type,
    d.disposition,
    l.potency_log10_nm,
    CASE
        WHEN d.disposition <> 'quantitative_observation' THEN d.disposition
        WHEN a.endpoint = 'ki_apparent'   THEN 'apparent_ki'
        WHEN a.endpoint = 'kd_apparent'   THEN 'apparent_kd'
        WHEN a.endpoint = 'pa2'           THEN 'pa2_functional_potency'
        WHEN a.endpoint = 'kd'            THEN 'wrong_endpoint_kd'
        WHEN a.endpoint = 'ic50'          THEN 'wrong_endpoint_ic50'
        WHEN a.endpoint = 'ec50'          THEN 'wrong_endpoint_ec50'
        WHEN a.endpoint <> 'ki'           THEN 'other_endpoint'
        WHEN a.qualifier = '~'            THEN 'approximate_measurement'
        WHEN a.qualifier <> '='           THEN 'censored_measurement'
        WHEN a.value_nm IS NULL           THEN 'missing_concentration'
        WHEN a.value_nm <= 0              THEN 'invalid_concentration'
        WHEN a.assay_variant_mutation IS NOT NULL
             AND btrim(a.assay_variant_mutation) <> '' THEN 'mutant_receptor_not_wild_type'
        WHEN l.assay_type IS DISTINCT FROM 'B' THEN 'non_binding_assay'
        WHEN l.potency_log10_nm <= 0      THEN 'implausible_potency'
        ELSE 'other'
    END AS exclusion_reason
FROM npn.source_activity a
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
LEFT JOIN npn.atomic_label l
  ON l.snapshot_id = a.snapshot_id
 AND l.source_activity_id = a.source_activity_id
WHERE a.snapshot_id = %(snapshot_id)s
  AND a.target_id = 'TGT_DRD2_HUMAN'
  AND NOT EXISTS (
      SELECT 1 FROM npn.atomic_label e
      WHERE e.snapshot_id = a.snapshot_id
        AND e.source_activity_id = a.source_activity_id
        AND e.target_id = 'TGT_DRD2_HUMAN'
        AND e.endpoint = 'ki'
        AND e.assay_type = 'B'
  )
ORDER BY a.source_activity_id

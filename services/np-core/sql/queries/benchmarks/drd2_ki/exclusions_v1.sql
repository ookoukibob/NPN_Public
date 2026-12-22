-- @version: 1
-- @description: Why each DRD2 record is excluded from the Ki benchmark.
-- @consumer: exclusion reporting, benchmark manifest
--
-- Exclusion reasons are assigned in a fixed precedence so a record is never counted twice and the
-- first applicable reason is the one reported. Absence from the eligible cohort is not itself a
-- reason; this view names one.

SELECT
    a.snapshot_id,
    a.source_activity_id,
    a.endpoint,
    a.qualifier,
    a.source_type,
    a.value_nm,
    d.disposition,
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
        ELSE 'other'
    END AS exclusion_reason
FROM npn.source_activity a
JOIN npn.source_disposition d
  ON d.snapshot_id = a.snapshot_id
 AND d.source_activity_id = a.source_activity_id
WHERE a.snapshot_id = %(snapshot_id)s
  AND a.target_id = 'TGT_DRD2_HUMAN'
  AND NOT EXISTS (
      SELECT 1 FROM npn.atomic_label l
      WHERE l.snapshot_id = a.snapshot_id
        AND l.source_activity_id = a.source_activity_id
        AND l.target_id = 'TGT_DRD2_HUMAN'
        AND l.endpoint = 'ki'
  )
ORDER BY a.source_activity_id

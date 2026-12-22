-- @version: 3
-- @description: ache_ic50 exclusion ledger — the EXACT complement of eligible_v1.
-- @consumer: exclusion reporting, benchmark manifest, partition proof
--
-- v2 corrects the reason precedence. v1 tested endpoint before qualifier, so a censored record was
-- described by which endpoint it happened to carry; and an unlabelled activity was classified from
-- an aggregated label endpoint that did not exist for it.
--
-- The hierarchy is now, most fundamental first:
--   no disposition / no label -> the record is not evidence for this task at all
--   endpoint wrong            -> the measurement is of another quantity
--   qualifier not exact       -> the measurement is not a point value
--   concentration invalid     -> no usable number
--   mutant target             -> not the wild-type protein
--   assay context excluded    -> right quantity, wrong kind of experiment
--   potency implausible       -> a number that describes a detection limit
--
-- Every join is pre-aggregated to one row per source activity, so a record with several labels
-- cannot multiply into several exclusion rows.

WITH cand AS (
    SELECT a.snapshot_id, a.source_activity_id, a.endpoint, a.qualifier, a.value_nm,
           a.assay_variant_mutation
    FROM npn.source_activity a
    WHERE a.snapshot_id = %(snapshot_id)s
      AND a.target_id = 'TGT_ACHE_HUMAN'
),
ag AS (
    SELECT
        l.source_activity_id,
        count(*)::int               AS n_labels,
        min(l.assay_type)           AS assay_type,
        max(l.potency_log10_nm)     AS potency_log10_nm,
        bool_or(l.assay_type = 'A') AS any_adme,
        bool_or(l.assay_type = 'B') AS any_binding,
        min(sa.bao_label)           AS bao_label
    FROM npn.atomic_label l
    LEFT JOIN npn.source_assay sa
      ON sa.snapshot_id = l.snapshot_id
     AND sa.assay_chembl_id = l.assay_chembl_id
    WHERE l.snapshot_id = %(snapshot_id)s
      AND l.endpoint = 'ic50'
    GROUP BY l.source_activity_id
),
disp AS (
    SELECT snapshot_id, source_activity_id, disposition
    FROM npn.source_disposition
    WHERE snapshot_id = %(snapshot_id)s
),
elig AS (
    SELECT l.source_activity_id
    FROM npn.atomic_label l
    JOIN npn.source_activity a
      ON a.snapshot_id = l.snapshot_id AND a.source_activity_id = l.source_activity_id
    JOIN npn.source_disposition d
      ON d.snapshot_id = a.snapshot_id AND d.source_activity_id = a.source_activity_id
    JOIN npn.source_assay sa
      ON sa.snapshot_id = l.snapshot_id AND sa.assay_chembl_id = l.assay_chembl_id
    WHERE l.snapshot_id = %(snapshot_id)s
      AND l.target_id = 'TGT_ACHE_HUMAN'
      AND l.endpoint = 'ic50'
      AND a.qualifier = '='
      AND d.disposition = 'quantitative_observation'
      AND a.value_nm IS NOT NULL AND a.value_nm > 0
      AND l.potency_log10_nm IS NOT NULL
      AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
      AND sa.bao_label IN ('single protein format', 'cell-free format', 'subcellular format',
                           'cell-based format', 'assay format', 'tissue-based format')
      AND l.assay_type <> 'A'
      AND l.potency_log10_nm > 0
)
SELECT
    c.snapshot_id,
    c.source_activity_id,
    c.endpoint,
    c.qualifier,
    c.value_nm,
    c.assay_variant_mutation,
    ag.assay_type,
    ag.bao_label,
    ag.potency_log10_nm,
    COALESCE(ag.n_labels, 0) AS n_labels,
    d.disposition,
    CASE
        WHEN d.disposition IS NULL                        THEN 'no_disposition'
        WHEN d.disposition <> 'quantitative_observation'   THEN d.disposition
        -- 'no_atomic_label' must mean the activity has NO label whatever its endpoint.
        -- `ag` is filtered to this cohort's endpoint, so a row in `ag` implies a label
        -- exists here; `any_label` is aggregated over every endpoint. 2,064 / 1,059 /
        -- 4,317 rows were previously mislabelled because the distinction was not made.
        WHEN ag.source_activity_id IS NULL AND anylab.source_activity_id IS NOT NULL
                                    THEN 'no_label_for_endpoint'
        WHEN ag.source_activity_id IS NULL THEN 'no_atomic_label'
        WHEN c.endpoint <> 'ic50'                          THEN 'wrong_endpoint_' || c.endpoint
        WHEN c.qualifier = '~'                             THEN 'approximate_measurement'
        WHEN c.qualifier <> '='                            THEN 'censored_measurement'
        WHEN c.value_nm IS NULL                            THEN 'missing_concentration'
        WHEN c.value_nm <= 0                               THEN 'invalid_concentration'
        WHEN c.assay_variant_mutation IS NOT NULL
             AND btrim(c.assay_variant_mutation) <> ''      THEN 'mutant_target_not_wild_type'
        WHEN ag.any_adme THEN 'adme_not_potency'
        WHEN ag.bao_label IS NOT NULL AND ag.bao_label NOT IN ('single protein format', 'cell-free format', 'subcellular format', 'cell-based format', 'assay format', 'tissue-based format') THEN 'excluded_assay_format'
        WHEN ag.potency_log10_nm IS NULL                    THEN 'no_potency_value'
        WHEN ag.potency_log10_nm <= 0                       THEN 'implausible_potency'
        ELSE 'UNRESOLVED'
    END AS exclusion_reason
FROM cand c
LEFT JOIN ag
  ON ag.source_activity_id = c.source_activity_id
-- Any-label set joined at TOP level: `ag` is endpoint-filtered, so it has no row at all for an
-- activity whose labels belong to another endpoint. Computing any_label inside it made the
-- distinction invisible for exactly those rows.
LEFT JOIN (
    SELECT DISTINCT snapshot_id, source_activity_id FROM npn.atomic_label
) anylab
  ON anylab.snapshot_id = c.snapshot_id
 AND anylab.source_activity_id = c.source_activity_id
LEFT JOIN disp d
  ON d.snapshot_id = c.snapshot_id AND d.source_activity_id = c.source_activity_id
WHERE c.source_activity_id NOT IN (SELECT source_activity_id FROM elig)
ORDER BY c.source_activity_id

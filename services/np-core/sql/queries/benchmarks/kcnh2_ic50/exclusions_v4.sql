-- @version: 4
-- @description: kcnh2_ic50 exclusion ledger — the EXACT complement of the stratified eligible query.
-- @consumer: exclusion reporting, benchmark manifest, partition proof
--
-- v2 matched eligible_v1. When eligibility moved to a stratified contract (eligible_v3), the v1
-- predicate here no longer described the same set and the partition broke: 1 activity
-- A test asserting set equality caught it. v3 mirrors the stratified predicate exactly.
--
-- The assay_context stratum a consumer selected is part of eligibility, so it is part of the
-- complement: a record excluded only because it sits in another stratum is reported as
-- 'other_assay_context', not silently dropped.
--
-- Reason hierarchy, most fundamental first:
--   no disposition / no label -> not evidence for this task
--   wrong endpoint            -> measurement of another quantity
--   non-exact qualifier       -> not a point value
--   invalid concentration     -> no usable number
--   mutant target             -> not the wild-type protein
--   excluded assay format     -> right quantity, wrong kind of experiment
--   other assay context       -> right experiment family, different stratum
--   implausible potency       -> a number describing a detection limit
--
-- Every join is pre-aggregated to one row per source activity.

WITH cand AS (
    SELECT a.snapshot_id, a.source_activity_id, a.endpoint, a.qualifier, a.value_nm,
           a.assay_variant_mutation
    FROM npn.source_activity a
    WHERE a.snapshot_id = %(snapshot_id)s
      AND a.target_id = 'TGT_KCNH2_HUMAN'
),
ag AS (
    SELECT
        l.source_activity_id,
        count(*)::int               AS n_labels,
        min(l.assay_type)           AS assay_type,
        max(l.potency_log10_nm)     AS potency_log10_nm,
        bool_or(l.assay_type = 'A') AS any_adme,
        min(sa.bao_label)           AS bao_label,
        min(ctx.assay_context)      AS assay_context,
        bool_or(sa.description ILIKE %(pat_cyp_1)s
             OR sa.description ILIKE %(pat_cyp_2)s)          AS description_mentions_cyp
    FROM npn.atomic_label l
    LEFT JOIN npn.source_assay sa
      ON sa.snapshot_id = l.snapshot_id
     AND sa.assay_chembl_id = l.assay_chembl_id
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN sa.description ILIKE %(pat_displacement_1)s
              OR sa.description ILIKE %(pat_displacement_2)s
              OR sa.description ILIKE %(pat_displacement_3)s  THEN 'displacement'
            WHEN sa.description ILIKE %(pat_functional_1)s
              OR sa.description ILIKE %(pat_functional_2)s
              OR sa.description ILIKE %(pat_functional_3)s
              OR sa.description ILIKE %(pat_functional_4)s
              OR sa.description ILIKE %(pat_functional_5)s    THEN 'functional_block'
               ELSE 'unclassified' END AS assay_context
    ) ctx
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
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN sa.description ILIKE %(pat_displacement_1)s
              OR sa.description ILIKE %(pat_displacement_2)s
              OR sa.description ILIKE %(pat_displacement_3)s  THEN 'displacement'
            WHEN sa.description ILIKE %(pat_functional_1)s
              OR sa.description ILIKE %(pat_functional_2)s
              OR sa.description ILIKE %(pat_functional_3)s
              OR sa.description ILIKE %(pat_functional_4)s
              OR sa.description ILIKE %(pat_functional_5)s    THEN 'functional_block'
               ELSE 'unclassified' END AS assay_context
    ) ctx
    WHERE l.snapshot_id = %(snapshot_id)s
      AND l.target_id = 'TGT_KCNH2_HUMAN'
      AND l.endpoint = 'ic50'
      AND a.qualifier = '='
      AND d.disposition = 'quantitative_observation'
      AND a.value_nm IS NOT NULL AND a.value_nm > 0
      AND l.potency_log10_nm IS NOT NULL
      AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
      AND sa.bao_label IN ('single protein format', 'cell-based format', 'cell membrane format',
                           'assay format', 'organism-based format', 'tissue-based format')
      AND l.assay_type <> 'A'
      AND (sa.description IS NULL
           OR (sa.description NOT ILIKE %(pat_cyp_1)s AND sa.description NOT ILIKE %(pat_cyp_2)s))
      AND l.potency_log10_nm > 0
      AND ctx.assay_context = %(assay_context)s::text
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
    ag.assay_context,
    ag.potency_log10_nm,
    COALESCE(ag.n_labels, 0) AS n_labels,
    d.disposition,
    CASE
        WHEN d.disposition IS NULL                        THEN 'no_disposition'
        WHEN d.disposition <> 'quantitative_observation'   THEN d.disposition
        -- A row reporting 'no_atomic_label' must actually have no label AT ALL. Rows that carry
        -- labels for a different endpoint were previously mislabelled here: 2,064 / 1,059 / 4,317
        -- across the three cohorts. `ag` is aggregated per activity with an endpoint filter, so
        -- ag.any_label distinguishes the two situations.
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
        WHEN ag.any_adme                                    THEN 'adme_not_potency'
        WHEN ag.bao_label IS NOT NULL
             AND ag.bao_label NOT IN ('single protein format', 'cell-based format',
                                      'cell membrane format', 'assay format',
                                      'organism-based format', 'tissue-based format')
                                                          THEN 'excluded_assay_format'
        WHEN ag.assay_context IS DISTINCT FROM %(assay_context)s
                                                          THEN 'other_assay_context'
        -- A description naming CYP/cytochrome is an assay of a different enzyme that ChEMBL filed
        -- under this target. It is excluded by eligibility and named here rather than grouped.
        WHEN ag.description_mentions_cyp                       THEN 'assay_names_cyp_not_kcnh2'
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

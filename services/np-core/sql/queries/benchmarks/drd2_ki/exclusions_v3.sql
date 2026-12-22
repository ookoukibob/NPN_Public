-- @version: 3
-- @description: DRD2 Ki exclusion ledger — the EXACT complement of eligible_v2.
-- @consumer: exclusion reporting, benchmark manifest, Stage A partition proof
--
-- Why v3 exists:
--
-- exclusions_v2 anti-joined on "has a DRD2 Ki binding label" rather than "is in the eligible set".
-- A record carrying such a label that then failed ANOTHER v2 condition (mutant receptor,
-- implausible potency) disappeared from both the eligible cohort and the exclusion ledger. Measured
-- impact: 11 source activities (10 mutants E181V,I183S / S193T,S197T and one Ki = 1e9 nM) were in
-- neither set, so the accounting closed at 17,342 against a candidate universe of 17,353.
--
-- v3 constructs the partition the only way that cannot drift: the candidate universe is every DRD2
-- source activity, the eligible set is exactly what eligible_v2 returns, and the exclusion ledger is
-- the set difference. The anti-join is on source_activity_id against the eligible definition, never
-- on a proxy such as "has a label".
--
-- One row per source activity, guaranteed: the reason is computed with a single CASE over a single
-- LEFT JOIN, and the label join is pre-aggregated so multiple labels cannot multiply rows.

WITH cand AS (
    SELECT a.snapshot_id, a.source_activity_id, a.endpoint, a.qualifier, a.value_nm,
           a.assay_variant_mutation, a.target_id
    FROM npn.source_activity a
    WHERE a.snapshot_id = %(snapshot_id)s
      AND a.target_id = 'TGT_DRD2_HUMAN'
),
-- One label row per activity. Aggregating first is what prevents row multiplication; a plain join
-- to atomic_label would emit one exclusion row per label for any activity with several.
lab AS (
    SELECT snapshot_id, source_activity_id,
           min(assay_type)      AS assay_type,
           max(potency_log10_nm) AS potency_log10_nm,
           count(*)             AS n_labels
    FROM npn.atomic_label
    WHERE snapshot_id = %(snapshot_id)s
    GROUP BY snapshot_id, source_activity_id
),
disp AS (
    SELECT snapshot_id, source_activity_id, disposition
    FROM npn.source_disposition
    WHERE snapshot_id = %(snapshot_id)s
),
-- The eligible set, expressed by re-running the SAME predicate as eligible_v2. Kept inline rather
-- than referencing the file because SQL cannot include another file; a test asserts the two agree.
elig AS (
    SELECT l.source_activity_id
    FROM npn.atomic_label l
    JOIN npn.source_activity a
      ON a.snapshot_id = l.snapshot_id AND a.source_activity_id = l.source_activity_id
    JOIN npn.source_disposition d
      ON d.snapshot_id = a.snapshot_id AND d.source_activity_id = a.source_activity_id
    WHERE l.snapshot_id = %(snapshot_id)s
      AND l.target_id = 'TGT_DRD2_HUMAN'
      AND l.endpoint = 'ki'
      AND a.qualifier = '='
      AND d.disposition = 'quantitative_observation'
      AND a.value_nm IS NOT NULL AND a.value_nm > 0
      AND l.potency_log10_nm IS NOT NULL
      AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
      AND l.assay_type = 'B'
      AND l.potency_log10_nm > 0
)
SELECT
    c.snapshot_id,
    c.source_activity_id,
    c.endpoint,
    c.qualifier,
    c.value_nm,
    c.assay_variant_mutation,
    l.assay_type,
    l.potency_log10_nm,
    l.n_labels,
    d.disposition,
    CASE
        -- Precedence: the most fundamental reason first. A record that is not a quantitative
        -- observation cannot also be "the wrong endpoint" in any meaningful sense.
        WHEN d.disposition IS NULL                     THEN 'no_disposition'
        WHEN d.disposition <> 'quantitative_observation' THEN d.disposition
        WHEN l.source_activity_id IS NULL              THEN 'no_atomic_label'
        WHEN c.endpoint <> 'ki' AND c.endpoint = 'ki_apparent' THEN 'apparent_ki'
        WHEN c.endpoint = 'kd_apparent'                THEN 'apparent_kd'
        WHEN c.endpoint = 'pa2'                        THEN 'pa2_functional_potency'
        WHEN c.endpoint = 'kd'                         THEN 'wrong_endpoint_kd'
        WHEN c.endpoint = 'ic50'                       THEN 'wrong_endpoint_ic50'
        WHEN c.endpoint = 'ec50'                       THEN 'wrong_endpoint_ec50'
        WHEN c.endpoint <> 'ki'                        THEN 'other_endpoint'
        WHEN c.qualifier = '~'                         THEN 'approximate_measurement'
        WHEN c.qualifier <> '='                        THEN 'censored_measurement'
        WHEN c.value_nm IS NULL                        THEN 'missing_concentration'
        WHEN c.value_nm <= 0                           THEN 'invalid_concentration'
        WHEN c.assay_variant_mutation IS NOT NULL
             AND btrim(c.assay_variant_mutation) <> '' THEN 'mutant_receptor_not_wild_type'
        WHEN l.assay_type IS DISTINCT FROM 'B'         THEN 'non_binding_assay'
        WHEN l.potency_log10_nm <= 0                   THEN 'implausible_potency'
        ELSE 'UNRESOLVED'
    END AS exclusion_reason
FROM cand c
LEFT JOIN lab l
  ON l.snapshot_id = c.snapshot_id AND l.source_activity_id = c.source_activity_id
LEFT JOIN disp d
  ON d.snapshot_id = c.snapshot_id AND d.source_activity_id = c.source_activity_id
WHERE c.source_activity_id NOT IN (SELECT source_activity_id FROM elig)
ORDER BY c.source_activity_id

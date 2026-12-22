-- @version: 2
-- @description: DRD2 Ki benchmark cohort, v2. Adds variant and assay-type exclusions.
-- @consumer: dataset export, exclusion audit, split generation, feature generation, training
--
-- Why v2 exists (never an edit to v1):
--
-- Independent review found three things v1 selected but did not constrain:
--
--   1. 10 rows carry a MUTANT receptor (`E181V,I183S`, `S193T,S197T`). A Ki measured on a mutant
--      is not the same quantity as a Ki on the wild type. The column was selected and never
--      filtered, so mutant-DRD2 measurements were entering a wild-type affinity benchmark.
--
--   2. 386 rows are functional assays (`assay_type='F'`) and 171 are ADME (`'A'`). This benchmark
--      is a BINDING affinity task. A functional potency value labelled `Ki` is not a binding
--      constant, and an ADME measurement is a different kind of experiment entirely.
--
--   3. Nothing constrained potency plausibility. 23 rows flagged `Outside typical range` entered,
--      including a Ki of 1e9 nM (pKi = 0.000), which is a solubility limit rather than an affinity.
--
-- v1 remains in the repository unchanged, because a dataset already frozen against v1 must stay
-- reproducible from the definition that built it. The dataset built from THIS version records v2 and
-- its own hash.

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
  -- (1) wild type only: no mutation stated. A mutant Ki is a different estimand.
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  -- (2) binding assays only: 'B' is ChEMBL's binding code. Functional and ADME assays are excluded.
  AND l.assay_type = 'B'
  -- (3) potency plausibility floor. pKi > 0 means Ki < 1 M; below that the number describes a
  --     solubility or assay limit, not an affinity.
  AND l.potency_log10_nm > 0
ORDER BY l.source_activity_id

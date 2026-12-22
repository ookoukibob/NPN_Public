-- @version: 1
-- @description: OPRM1 Ki benchmark cohort — human mu-opioid receptor binding affinity.
-- @consumer: dataset export, exclusions, splits, features, training, audit
-- @estimand: >
--   Equilibrium dissociation constant for a ligand at the human mu-opioid receptor, measured by
--   radioligand displacement.
--
--   Unlike the two IC50 cohorts, this contract DOES filter on assay_type = 'B', and the reason is
--   measured rather than inherited:
--
--     assay_type composition of OPRM1 Ki labels = {B: 6674, F: 68, T: 22, A: 3}
--
--   A Ki is an equilibrium dissociation constant, which requires a displacement measurement. The
--   'B' code genuinely denotes that here (6,674 of 7,767 rows), so it is doing real work rather than
--   mislabelling a functional assay. The DRD2 Ki policy transfers because the estimand is identical,
--   differing only in receptor and radioligand; it is not inherited without verification.
--
--   Potency: pKi = 9 - log10(Ki in nM). Never reported as pIC50.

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
    sa.bao_label,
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
JOIN npn.source_assay sa
  ON sa.snapshot_id = l.snapshot_id
 AND sa.assay_chembl_id = l.assay_chembl_id
LEFT JOIN npn.compound_structure cs
  ON cs.snapshot_id = l.snapshot_id
 AND cs.compound_key = l.compound_key
WHERE l.snapshot_id = %(snapshot_id)s
  AND l.target_id = 'TGT_OPRM1_HUMAN'
  -- exactly Ki: apparent Ki and pA2 are different quantities and are separate endpoints in the
  -- label table, so this predicate excludes them by value rather than by a later filter
  AND l.endpoint = 'ki'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  -- wild-type receptor only
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  -- a Ki requires a binding measurement
  AND l.assay_type = 'B'
  -- plausibility floor, same reasoning as DRD2 Ki: Ki = 1e9 nM is a detection limit, not an affinity
  AND l.potency_log10_nm > 0
ORDER BY l.source_activity_id

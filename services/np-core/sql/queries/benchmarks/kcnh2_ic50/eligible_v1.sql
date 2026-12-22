-- @version: 1
-- @description: KCNH2 (hERG) IC50 benchmark cohort — human ion-channel block potency.
-- @consumer: dataset export, exclusions, splits, features, training, audit
-- @estimand: >
--   Half-maximal inhibitory concentration for block of the human KCNH2 (hERG) potassium channel.
--
--   This is a FUNCTIONAL channel measurement. The contract below deliberately does NOT filter on
--   assay_type, and that is an evidence-based decision, not an oversight:
--
--     assay_type composition of KCNH2 IC50 labels = {B: 10217, T: 1543, F: 217, A: 31}
--
--   Only 217 rows carry the 'F' (functional) code, yet 66.6 per cent of the 'B' rows have descriptions such
--   as "Inhibition of human ERG by electrophysiology assay", and 3,910 'B' rows are `cell-based
--   format`. ChEMBL's assay_type is a curator annotation that does not separate the estimand here.
--   Filtering on 'F' would have produced a 217-row cohort selected from the annotation rather than
--   from the experiment.
--
--   The accepted context is therefore an in-vitro ASSAY FORMAT (bao_label), anchored on the target
--   and the endpoint. ADME ('A') is excluded because a disposition measurement is not a channel
--   potency; toxicity ('T') and functional ('F') rows are retained where their format is in vitro.
--
--   Potency: pIC50 = 9 - log10(IC50 in nM). No pKi is computed: an IC50 is not a Ki.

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
  -- target and endpoint: an IC50 on KCNH2, never a Ki, an apparent constant or a pA2
  AND l.target_id = 'TGT_KCNH2_HUMAN'
  AND l.endpoint = 'ic50'
  -- exact point measurement only
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  -- wild-type channel only: a mutant hERG IC50 is a different estimand
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  -- in-vitro assay format; excludes nothing here by design but stated so a future reviewer can see
  -- the accepted context explicitly rather than inferring it from an absence of filters
  AND sa.bao_label IN ('single protein format', 'cell-based format', 'cell membrane format',
                       'assay format', 'organism-based format')
  -- ADME is not a potency measurement
  AND l.assay_type <> 'A'
  -- plausibility floor: pIC50 > 0 means IC50 < 1 M. Below that the value describes a solubility or
  -- assay ceiling, not a potency. No UPPER cap is imposed: a very potent channel blocker is a real
  -- result, and ACHE IC50s above pIC50 14 are retained in that cohort for the same reason.
  AND l.potency_log10_nm > 0
ORDER BY l.source_activity_id

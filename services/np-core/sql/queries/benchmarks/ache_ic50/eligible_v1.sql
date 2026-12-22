-- @version: 1
-- @description: ACHE IC50 benchmark cohort — human acetylcholinesterase inhibition.
-- @consumer: dataset export, exclusions, splits, features, training, audit
-- @estimand: >
--   Half-maximal inhibitory concentration for inhibition of human acetylcholinesterase.
--
--   An enzyme-inhibition task. Like KCNH2 the contract does NOT filter on assay_type, and the
--   evidence is even more emphatic:
--
--     assay_type composition of ACHE IC50 labels = {B: 7644, A: 132, T: 30, F: 19}
--     7,554 of the 7,644 'B' rows (98.8 per cent) have descriptions saying "inhibit"; ZERO say "displace".
--
--   These are enzyme-activity assays that ChEMBL coded 'B'. Filtering on 'F' would have yielded a
--   19-row cohort. The 'B' code carries no displacement meaning for this target.
--
--   Potency: pIC50 = 9 - log10(IC50 in nM). Never reported as pKi.
--
--   NOTE ON HIGH POTENCY: this cohort contains 23 measurements above pIC50 14 (IC50 < 40 pM). They
--   are RETAINED. Acetylcholinesterase inhibitors include covalent and tight-binding compounds for
--   which sub-picomolar apparent IC50s are chemically plausible, and the source does not flag them
--   as invalid. They carry `data_validity_comment` where the depositor flagged 'Outside typical
--   range', so a consumer can exclude them in a sensitivity analysis. No arbitrary upper cutoff is
--   imposed, and none should be added without source-backed evidence.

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
  AND l.target_id = 'TGT_ACHE_HUMAN'
  AND l.endpoint = 'ic50'
  AND a.qualifier = '='
  AND d.disposition = 'quantitative_observation'
  AND a.value_nm IS NOT NULL
  AND a.value_nm > 0
  AND l.potency_log10_nm IS NOT NULL
  AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation) = '')
  AND sa.bao_label IN ('single protein format', 'cell-free format', 'subcellular format',
                       'cell-based format', 'assay format', 'tissue-based format')
  AND l.assay_type <> 'A'
  AND l.potency_log10_nm > 0
ORDER BY l.source_activity_id

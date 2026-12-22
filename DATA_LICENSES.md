# Data licenses and attribution

The repository-level Apache-2.0 license applies to original NPN software only.
It does not apply to the data assets below. File-level manifests and attribution
records remain authoritative for the specific contents and versions they cover.

## ChEMBL

**Source:** ChEMBL database, European Bioinformatics Institute (EMBL-EBI)  
**License:** Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)  
**License text:** https://creativecommons.org/licenses/by-sa/3.0/  
**Source:** https://www.ebi.ac.uk/chembl/

This public copy contains selected and adapted ChEMBL-derived data in:

- `data/candidates/**` — three frozen candidate populations, each containing
  548,827 activity rows; none is qualified for model training.
- `data/datasets/cns_chembl_v1.activities.parquet` and
  `data/datasets/cns_chembl_v1.compounds.parquet` — the filtered v1 dataset.
- `services/np-core/tests/fixtures/layer_a/candidate_subset.parquet` —
  a test-only subset derived from the 20261215 candidate.
- ChEMBL-derived benchmark and evaluation assets identified in
  `data/benchmarks/attribution.json`.

Attribution: “Contains data from the ChEMBL database (EMBL-EBI).” The data has
been selected, filtered, converted, normalized, or annotated by NPN as
described by the accompanying manifests and attribution records.

Redistribution or adaptation of these ChEMBL-derived data assets must comply
with CC BY-SA 3.0, including applicable attribution, license-link, modification
notice, and ShareAlike requirements. This data license does not apply to NPN
software merely because the software reads or processes ChEMBL data.

## UniProt

**Source:** UniProt Knowledgebase (UniProt Consortium)  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)  
**License text:** https://creativecommons.org/licenses/by/4.0/  
**Source:** https://www.uniprot.org/

UniProt-derived fields are present in `data/targets/cns_targets.provenance.json`
and `data/targets/cns_targets.json`, including protein accessions, entry and
protein names, amino-acid sequences, sequence lengths, reviewed-entry status,
and UniProt-sourced cross-references. The registry also contains NPN-authored
editorial curation; those fields are identified separately in the provenance
records and are not represented as UniProt annotations.

Attribution: “Contains data from UniProt, available under CC BY 4.0.”
Redistribution or adaptation of UniProt-derived database material must comply
with CC BY 4.0, including appropriate attribution, a license link, and
indication of changes.

## Scope and interpretation

- The ChEMBL and UniProt licenses above apply only to the corresponding
  third-party data material and adaptations, not automatically to the entire
  repository.
- Synthetic test cases and NPN-authored editorial annotations retain their
  own provenance and are not reclassified as third-party database material.
- Other data sources, if added later, must receive their own source, version,
  license, and attribution entry before redistribution.

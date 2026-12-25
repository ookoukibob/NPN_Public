# Data semantics and qualification

This document is the public governance contract for candidate data built by the
NPN pipeline. It states what a candidate row means, what it does **not** claim,
which fields must survive conversion, and how versions and artifacts are
qualified. It is scientific documentation, not a claim of independent expert
review.

Core principle:

> A Candidate dataset must never claim more experimental specificity, source
> coverage, target identity certainty or provenance completeness than its
> underlying evidence actually supports.

---

## 1. Layers that must never be conflated

| layer | what it is | example |
| --- | --- | --- |
| **directly observed source data** | a value the depositor recorded, with its relation and unit | `IC50 = 62.6 nM` |
| **source annotation** | a conclusion the depositor drew, possibly from other data | `activity_comment = "Not Active"` |
| **normalised observation** | what this pipeline computed from the source text | `endpoint = "ic50"`, `unit = "nM"` |
| **rule-based classification** | what a keyword or rule assigned | `assay_modality = "functional"` |
| **computational prediction** | what a fitted model output | a model score or probability |
| **mechanistic hypothesis** | a mechanistic reading that must be labelled as hypothesis | `source_action_annotation_only` |
| **human expert adjudication** | a conclusion a named expert reviewed and signed | **absent from a Candidate** |
| **unresolved uncertainty** | what the source or current pipeline cannot settle | `disposition = QUARANTINED_UNRESOLVED_SEMANTICS` |

A Candidate dataset is curated source evidence with explicit rule-based fields.
It contains no `label` column and no human expert adjudication. No rule-based
field is thereby ground truth.

## 2. ChEMBL measurement versus annotation

ChEMBL `activity_comment` is a depositor conclusion and may consider counter
screens. A potent measured IC50 and a depositor annotation `Not Active` are not
contradictory: one is a measurement in an assay, the other is a conclusion
about a different question. The pipeline preserves both and does **not** turn
either into a binary model label.

Consequences enforced in the schema:

- `activity_comment` and `data_validity_comment` are preserved with their raw
  text (`activity_comment_raw`, `data_validity_comment_raw`) beside normalised
  fields;
- an asserted activity direction is quarantined, not labelled;
- a missing annotation is unknown, not negative;
- direction is never inferred from magnitude alone.

## 3. Field preservation and raw/normalized separation

A field may be parsed, transformed, or classified, but it must remain
auditable. Every emitted candidate column is declared in
`np_core.evidence.field_provenance`. Raw source values are stored separately
from normalised values and the entire raw activity object is retained in
`raw_activity_json`.

Required pairs include:

- `endpoint` (normalised endpoint) beside `endpoint_raw` (`standard_type`) and
  `type_raw`;
- `unit` (normalised, e.g. `nM` or `%`) beside `units_raw` (`standard_units`)
  and `source_units_raw` (`units`);
- `value` (converted nM or percent) beside `value_raw` (`standard_value`) and
  `source_value_raw` (`value`);
- `text_value` and `standard_text_value` verbatim beside their
  `*_normalized` columns;
- record identifiers `activity_id`, `source_record_id`,
  `source_record_id_secondary` (ChEMBL `record_id`), and document/assay ids;
- qc and context fields `bao_endpoint`, `bao_format`, `bao_label`, `src_id`,
  `potential_duplicate`, `assay_description(_raw)`, `target_organism`,
  `target_chembl_id`, molecule ids, journal/year, ligand efficiency,
  activity properties, and upper/relation/unit fields.

Text normalisation is field-aware and deterministic (`np_core.evidence.textnorm`):
a literal such as `"nan"` is treated as serialisation debris only in the fields
audited to contain it, never globally. Raw text is never overwritten.

## 4. Assay technique semantics

`assay_type` is a ChEMBL **modality annotation** (`B` binding, `F` functional,
`A` ADME, `T` toxicity, `P` physicochemical, `U` unknown). It is not an
experimental technique. "Binding" does not mean filtration; "functional" does
not mean phenotypic.

A technique is assigned **only** when the assay description contains an
explicit method phrase (for example "radioligand", "filter binding",
"scintillation proximity", "FRET", "cAMP", "calcium", "GCaMP", "arrestin",
"GTP", "electrophysiology", "uptake", "release", "enzyme activity").
Matching is word-boundary aware, negation-aware and conflict-aware: a negated
cue does not fire, and two different explicit technique cues in one description
produce `UNKNOWN` rather than the first rule winning. `FUNCTIONAL_GCAMP` and
`ENZYME_ACTIVITY` have explicit rules. `PHENOTYPIC` has no trusted explicit
method phrase in this corpus and is declared unsupported rather than guessed
from modality or the word "phenotype". Otherwise `technique = UNKNOWN` and
`technique_basis` records why.

A prior classifier that defaulted every `B` assay to `FILTER_BINDING` and
every unrecognised `F` assay to `PHENOTYPIC` was an over-inference and is not
part of the semantic contract. `TECHNIQUE_SUPPORTS[UNKNOWN]` is
`{Mechanism.UNKNOWN}` only: an unnamed technique never directly supports a
mechanism. In `scoring.directness`, a binding-only claim may count an
`assay_type=B` modality as **indirect modality-level** support when the named
technique is UNKNOWN; this is reported separately in `inputs`
(`technique_supporting`, `modality_only_supporting`, per-record flags) and is
never relabelled as a named technique. Method-quality weights are unchanged
from `evidence-weights-v1`; no evidence-based reweighting was performed.

`technique` is descriptive evidence, not a mechanism claim; mechanism mapping
remains separate and conservative.

## 5. Endpoint acquisition versus conversion capability

Three scopes are declared separately in the manifest (`endpoint_contract`):

1. `source_acquisition_filter` — what was requested from the source. The
   default and historical cache acquisition remains `Ki, Kd, IC50, EC50` via
   `standard_type__in`. This phase does not silently widen it.
2. `candidate_stage_endpoint_filter` — no additional filter (`mode: none`).
   The candidate keeps every parser-accepted row in the verified cache,
   including quarantined rows.
3. `parser_supported_endpoints` — the labels the conversion map
   (`STANDARD_TYPE_MAP`) can map (including endpoints that were never fetched
   in this snapshot). This is a parser capability, not acquisition coverage.
4. `source_coverage_limitations` — the observed cached endpoint labels and
   counts, and the parser-supported endpoints not acquired in this snapshot.
   Missing coverage is a source limitation, not evidence of absence.

The manifest is the authoritative declaration; verification checks that the
artifact's `endpoint_raw` values fall inside the declared acquisition filter and
match the declared observed coverage.

## 6. Canonical target identity namespace

`target_id` and `target_chembl_id` are different namespaces and are never
interchangeable:

| column | meaning |
| --- | --- |
| `target_id` | NPN internal registry id (`TGT_*`), or null when unresolved |
| `target_chembl_id` | source ChEMBL target id (`CHEMBL*`), preserved |
| `target_identity_status` | `RESOLVED`, `UNRESOLVED`, `AMBIGUOUS`, or `REJECTED` |
| `target_identity_rule` | deterministic resolution rule that produced the status |

Resolution is fail-closed (`np_core.targets.identity.resolve_target_identity`):
a ChEMBL id is `RESOLVED` only when it matches exactly one registry record.
No match is `UNRESOLVED`; multiple matches are `AMBIGUOUS`; missing or malformed
is `REJECTED`. An unresolved row keeps `target_chembl_id` and has `target_id`
null; a ChEMBL identifier is never written into `target_id` in schema 2.0.0.

Identity policy is policy-based and deterministic. It is **not** independent
chemical/identity verification.

### Historical compatibility

Candidate schemas 1.0.0 and 1.1.0 placed a ChEMBL id in `target_id`. Those
frozen artifacts stay byte-unchanged. Consumers must use
`np_core.bench.compatibility.adapt_candidate_frame` with the declared schema
version; the adapter preserves the legacy id as `target_chembl_id` and fills
canonical `target_id` only from unique registry matches. Schema 2.0.0+ is
already canonical and passes through unchanged. A version-aware consumer never
infers the namespace from string shape alone.

## 7. Unresolved scientific questions

These questions require pharmacological review and are deliberately left open
for a Candidate:

| id | question |
| --- | --- |
| U-1 | What does a depositor's inactive/active annotation mean for a label? |
| U-2 | Is a censored bound usable as a point estimate, and under what rule? |
| U-3 | Which assay-technique/context differences make two records incomparable? |
| U-4 | Should multi-endpoint observations be modelled per endpoint, pooled, or not at all? |
| U-5 | At what potency does an exact measurement become "active"? |
| U-6 | Can an approximate (`~`) relation be used as a point estimate? |
| U-7 | Is a stereo-unspecified InChIKey a distinct compound or the same one? |
| U-8 | Should `potential_duplicate` rows be excluded, flagged, or kept? |
| U-9 | Does a species mismatch (e.g. rat vs human) always disqualify a measurement? |
| U-10 | How should `unspecified` relation and text-only assertions be treated? |

None of these questions is answered by a disposition or by a model without
separate review and qualification.

## 8. Quarantine is classification, not discard

A record whose measurement cannot be converted is emitted with
`measurement_present = False`, `disposition = QUARANTINED_UNRESOLVED_SEMANTICS`,
and the same schema as an accepted row. Raw source values, identifiers,
annotations, assay context, endpoint/unit text, and `raw_activity_json` are
retained; only the normalised measurement fields are null (with an explicit
`drop_reason`). The pipeline measures field preservation on the quarantine
population and records the audit under `data/audit/candidate_vnext/`.

Quarantine does not assert that a record is negative, inactive, or unusable; it
asserts that the current conversion path cannot make a bounded measurement
claim from it.

## 9. Qualification boundaries

The following statuses are deliberate and must not be strengthened by a
candidate or by downstream prose:

- **pA2 semantics:** `NOT_EXPERT_REVIEWED`. pA2 is a functional antagonist
  potency, not a binding Kd, but its exact review status in this pipeline is
  not expert-adjudicated.
- **Assay extraction / technique evidence:** `INSUFFICIENT_VALIDATION_DATA`.
  Keyword-based method extraction and `UNKNOWN` fallbacks are rule-based, not
  validated against an adjudicated gold set.
- **Comparability:** `RULE_BASED_PROVISIONAL`. Pairwise admissibility and
  compatibility rules are explicit and testable but provisional, not a
  validated pharmacology judgement.
- **Target/compound identity:** policy-based and deterministic, not
  independently chemistry-verified.
- **Training qualification:** `NOT_QUALIFIED`. A Candidate is
  `CANDIDATE_NOT_QUALIFIED_FOR_TRAINING`; no model training is performed by or
  implied by candidate generation. No `label` column may exist.

Where a biological or pharmacological question is unresolved, the record says
so rather than manufacturing certainty.

## 10. Version axes and change rules

Five identity axes are separate:

1. `schema_version` — structural layout (columns, types, nullability).
2. `semantic_contract_version` — meaning of values, vocabularies, target
   namespace, technique and endpoint semantics.
3. `transformation_version` — implementation of normalisation/transform rules.
4. `dataset_id` — immutable identity of one generated dataset.
5. `source_snapshot_id` — identity of the frozen source population.

A column add/remove/rename/retype increments schema. A meaning change
increments semantics. An implementation change may increment transformation
alone only when output semantics are identical. Any emission change uses a new
`dataset_id`; an old id is never overwritten. Historical candidates
`cns_chembl_candidate_20261215`, `...20261218`, and `...20261219` remain
byte-immutable.

Schema 2.0.0 / semantics 2.0.0 / transform 2.0.0 introduced the canonical target
namespace, evidence-first technique semantics, endpoint contract, and full raw
provenance. The R1 semantic closure keeps the same 2.0.0 column layout while
tightening semantics and transform: **semantics 2.1.0 / transform 2.1.0**
record the word-boundary/negation/conflict-aware technique classifier
(`npn-technique-evidence-2.0.0`), the UNKNOWN/modality directness split, strict
duplicate `chembl_target_id` registry rejection, and manifest identity-count
and endpoint wording corrections. Schema stays 2.0.0 because no column was
added, removed or retyped. The supported-version sets retain historical
declarations so old artifacts remain readable through declared compatibility
adapters.

Registry duplicate policy: constructing a `TargetRegistry` fails when two
records share a normalized `chembl_target_id`. A resolver also treats multiple
matching records as `AMBIGUOUS`; no display-name, gene-symbol or fuzzy fallback
is used for a ChEMBL identifier.

## 11. Artifact verification contract

`python scripts/verify_candidate_artifact.py --dataset-id <dataset_id>` requires
an explicit dataset id and delegates to the shared verifier
`np_core.bench.candidate_reconstruction.verify_candidate`. The chain is
fail-closed:

**Parquet artifact → pointer → manifest → version declaration → schema/semantic
compatibility**.

The verifier checks: dataset id, artifact path/bytes/SHA-256, row and column
counts, exact column set, forbidden `label` column, manifest content digest,
builder commit/verification state, version-axis agreement across pointer,
manifest, and sidecar declaration, supported-version compatibility, canonical
target identity invariants (including `TGT_*` format, closed status domain,
RESOLVED ↔ id/ChEMBL-id consistency, and no id on unresolved/ambiguous/rejected
rows), endpoint contract, and (when the tracked manifest is present) source
snapshot digest agreement. Pointer `manifest_sha256` is mandatory for current
schema 2.0.0; the only historical exception is an explicit legacy 1.0.0/1.1.0
adapter that uses the version-declaration manifest digest while still checking
it against the manifest bytes. Pointer artifact paths are rejected on absolute
paths, `..` traversal, or a suffix naming another dataset. Missing links or
mismatches fail; there is no fallback to another artifact or mutable download.

`technique_classifier_version` staleness is enforced for current semantic 2.1.0
manifests; the historical semantic 2.0.0 contract is accepted only through the
explicit legacy adapter and is reported in `legacy_adapters`. The manifest
records target identity status counts separately by candidate row and by
distinct observed ChEMBL target, plus the registry's unmapped target ids; one
number is never presented as the other's unit.

## 12. Change control and review requirements

- Changes to semantic vocabularies, target resolution, endpoint scope, or
  quarantine schema require version increments and new dataset ids.
- A public candidate never claims independent expert review; expert review is
  a separate, named, documented activity.
- Manifest/source/CLI/README references to this document and other governance
  files are checked by a doc-link integrity test.
- Review packages and audit artifacts live in the project's review process;
  this public document contains no restricted third-party data or credentials.
- Historical artifacts and prior review findings stay immutable; corrections
  create new versions and record what changed.

See the candidate manifests under
[`data/candidates/`](../../data/candidates/) and the public artifact verifier
[`scripts/verify_candidate_artifact.py`](../../scripts/verify_candidate_artifact.py).

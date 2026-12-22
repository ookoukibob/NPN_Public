/**
 * Typed client for the np-core API.
 *
 * Every type here mirrors a response the backend actually produces. `score_kind` is
 * a union rather than `string` on purpose: the UI must branch on it, and a union
 * makes it impossible to render a z-score as a probability by accident.
 */

export type ScoreKind = 'probability' | 'regression' | 'rank' | 'z_score' | 'p_value' | 'raw'

export interface TransformEvent {
  step: string
  rule: string
  fired: boolean
  before_smiles: string | null
  after_smiles: string | null
  rationale: string
  severity: 'info' | 'warning'
  detail: Record<string, unknown>
}

export interface StandardizedStructure {
  raw: string
  input_format: string
  canonical_smiles: string
  inchi: string | null
  inchikey: string | null
  inchikey_skeleton: string | null
  molecular_formula: string
  molecular_weight: number
  exact_mass: number
  heavy_atom_count: number
  formal_charge: number
  fragments: string[]
  removed_fragments: string[]
  undefined_stereo_centres: number
  defined_stereo_centres: number
  tautomer_canonical_smiles: string | null
  tautomer_differs: boolean
  transforms: TransformEvent[]
  warnings: string[]
  identity_key: string
  identity_kind: string
}

export interface DomainCheck {
  name: string
  value: number | null
  threshold: number | null
  verdict: 'pass' | 'borderline' | 'fail' | 'unavailable'
  rationale: string
}

export interface Applicability {
  checks: DomainCheck[]
  in_domain: boolean | null
  failed_checks: string[]
  summary: string
}

export type AbstentionReason =
  | 'unsupported_target'
  | 'insufficient_training_data'
  | 'out_of_domain'
  | 'uncalibrated_output'
  | 'unsupported_endpoint'
  | 'model_incompatible'
  | 'execution_failure'
  | 'invalid_input'

export interface Abstention {
  abstained: boolean
  reason: AbstentionReason | null
  message: string
  rule: string | null
  detail: AbstentionDetail
  policy_version: string
}

/**
 * The domain facts a decision always carries.
 *
 * `domain_warning` is set when the applicability domain judged the compound out of domain but
 * the thresholds behind that judgement were never validated. The score is then presented — an
 * unvalidated rule is not grounds to withhold it — and this field says why the verdict should
 * not be read as a limit. It must be shown wherever the score is shown, or the UI would imply
 * a validation that does not exist.
 */
export interface AbstentionDetail {
  domain_tier?: DomainTier | null
  domain_validation_status?: 'validated' | 'provisional' | 'unvalidated' | null
  domain_warning?: string | null
  [key: string]: unknown
}

export type DomainTier = 'in_domain' | 'marginal' | 'out_of_domain' | 'unknown'

export interface Prediction {
  model_id: string
  model_version: string
  target_id: string
  /** `null` when `available` is false: a model with no coverage has no score. */
  score: number | null
  /** `null` when `available` is false. */
  score_kind: ScoreKind | null
  uncertainty: number | null
  uncertainty_kind: string | null
  in_domain: boolean | null
  domain_detail: Record<string, unknown>
  notes: string | null
  /** False when the model was not fitted for this target. Never render this as 0.0. */
  available: boolean
  diagnostics: Record<string, unknown>
  /** Phase 3: present on every prediction from every route that exposes one. */
  abstention?: Abstention
}

/**
 * Which of four distinct states a prediction is in.
 *
 * These must not be collapsed into one "no value" branch. A coverage gap, a deliberate
 * abstention, a computation failure and a score call for different words in the UI, and
 * rendering them identically is how a bug comes to look like a limitation.
 *
 *   unsupported — the model was never fitted for this target; there is no number at all
 *   failed      — the computation raised or the artifact is unusable; this is a defect
 *   abstained   — a number exists but the policy will not present it as a prediction
 *   scored      — a number is presented, with its score kind
 */
export type PredictionState =
  | 'scored'
  | 'abstained'
  | 'unsupported'
  | 'failed'

export function predictionState(p: Prediction): PredictionState {
  const reason = p.abstention?.reason ?? null
  if (reason === 'execution_failure' || reason === 'model_incompatible' ||
      reason === 'invalid_input') {
    return 'failed'
  }
  // A coverage gap is not an abstention. The policy reports it with an abstention block so
  // that every prediction carries a decision, but the model never had a number to withhold —
  // saying "abstained" here would describe a deliberate refusal that did not happen.
  if (reason === 'unsupported_target') return 'unsupported'
  if (p.abstention?.abstained) return 'abstained'
  if (p.score === null || !p.available) return 'unsupported'
  return 'scored'
}

/** The domain warning attached to a decision, or null. Never invent one. */
export function domainWarning(p: Prediction): string | null {
  const warning = p.abstention?.detail?.domain_warning
  return typeof warning === 'string' && warning.length > 0 ? warning : null
}

/** The withheld value, if the policy withheld one. Read only from diagnostics. */
export function withheldScore(p: Prediction): number | null {
  const raw = p.diagnostics?.withheld_score
  return typeof raw === 'number' ? raw : null
}

export interface EnsembleContribution {
  model_id: string
  model_version: string
  raw_score: number | null
  raw_kind: string | null
  calibrated_score: number | null
  calibrated: boolean
  in_domain: boolean | null
  weight: number | null
  note: string | null
}

export interface EnsembleResult {
  target_id: string
  ensemble_score: number | null
  score_kind: string
  uncertainty: number | null
  contributions: EnsembleContribution[]
  context: Record<string, unknown>
  abstain: boolean
  abstain_reason: string | null
  meta_model_id: string
  meta_model_version: string
  feature_names: string[]
  feature_values: Record<string, number>
}

/**
 * Evidential scope of `mechanism` (Phase 3.9.1.1). A closed union plus `string` because a
 * frontend may be served by an older API revision that predates the field; callers must treat an
 * unknown or missing value conservatively, never as a functional effect.
 */
export type MechanismScope =
  | 'functional_effect_supported'
  | 'functional_effect_unknown'
  | 'binding_observation'
  | 'source_action_annotation_only'
  | 'unclassified'

export interface ExperimentalEvidence {
  evidence_id: string
  kind: 'experimental'
  compound_id: string
  target_id: string
  endpoint: string
  value: number
  unit: string
  qualifier: string
  mechanism: string
  source_action_type: string | null
  target_family: string | null
  assay_modality: string | null
  functional_effect: string | null
  /** Optional for compatibility with pre-3.9.1.1 API responses; absent means unclassified. */
  mechanism_scope?: MechanismScope | string | null
  assay: {
    technique: string
    assay_type_raw: string | null
    assay_description: string | null
    /** ChEMBL target organism; the historical field name `species` was never the assay system. */
    target_organism: string | null
    target_variant: string | null
    target_variant_accession: string | null
    bao_label: string | null
    radiologand: string | null
    temperature_c: number | null
    ph: number | null
  }
  attribution: {
    source: string
    source_name: string
    record_id: string
    record_url: string | null
    retrieved_at: string
    source_version: string | null
    license_notice: string | null
    license_url: string | null
    citation: string | null
  } | null
  replication_group: string | null
  publication_doi: string | null
  publication_pmid: string | null
  data_validity_comment: string | null
  activity_comment: string | null
  transform_chain: string[]
}

export interface DimensionScore {
  name: string
  score: number
  rationale: string
  inputs: Record<string, unknown>
}

export interface EvidenceAssessment {
  compound_id: string | null
  target_id: string | null
  mechanism: string | null
  n_records: number
  n_independent: number
  dimensions: DimensionScore[]
  evidence_strength: number
  is_probability: boolean
  supports: number
  contradicts: number
  inconclusive: number
  abstain: boolean
  abstain_reason: string | null
  weights_version: string
  notes: string[]
}

export interface ConflictGroup {
  endpoint: string
  n: number
  fold_range: number
  note: string
}

export interface TargetProfile {
  target_id: string
  gene_symbol: string
  protein_name: string
  family: string
  subfamily: string
  systems: string[]
  predictions: Prediction[]
  ensemble: EnsembleResult | null
  experimental: ExperimentalEvidence[]
  assessment: EvidenceAssessment | null
  conflicts: ConflictGroup[]
  applicability: Applicability | null
  claim: string
}

export interface MechanismEdge {
  edge_id: string
  source_node: string
  source_kind: string
  relation: string
  target_node: string
  target_kind: string
  epistemic_status: 'experimental' | 'curated' | 'computational' | 'hypothesis'
  evidence: Record<string, unknown>
  confidence_statement: string
}

export interface MechanismPath {
  nodes: string[]
  edges: MechanismEdge[]
  weakest_status: string
  supports_conclusion: boolean
  caveat: string
}

export interface CNSProfile {
  compound: {
    compound_id: string
    canonical_smiles: string
    inchikey: string | null
    molecular_formula: string
    molecular_weight: number
    formal_charge: number
    undefined_stereo_centres: number
    input_format: string
    standardization_transforms: TransformEvent[]
    standardization_warnings: string[]
  }
  cns_descriptors: {
    score: number
    components: Record<string, { value: number; score: number; surrogate_for?: string; note?: string }>
    interpretation: string
  }
  targets: TargetProfile[]
  mechanisms: MechanismPath[]
  abstentions: { target_id: string; gene_symbol: string; reason: string | null; kind: string }[]
  provenance: Record<string, unknown>
  limitations: string[]
}

export interface ProfileResponse {
  summary: {
    compound: CNSProfile['compound']
    cns_descriptors: CNSProfile['cns_descriptors']
    top_targets: {
      target_id: string
      gene_symbol: string
      protein_name: string
      family: string
      has_experimental_evidence: boolean
      experimental_record_count: number
      ensemble_score: number | null
      ensemble_abstained: boolean | null
      abstain_reason: string | null
      evidence_strength: number | null
      in_domain: boolean | null
    }[]
    abstention_count: number
    limitations: string[]
  }
  profile: CNSProfile
  provenance: Record<string, unknown>
}

export interface HealthResponse {
  status: string
  version: string
  registry_loaded: boolean
  registry_targets: number
  store_loaded: boolean
  store_stats: Record<string, number> | null
  models: Record<string, { loaded: boolean; reason?: string }>
  dataset: { dataset_id: string; n_rows: number; n_targets: number; n_compounds: number } | null
}

export interface TargetRecord {
  target_id: string
  gene_symbol: string
  protein_name: string
  family: string
  subfamily: string
  organism: string
  taxid: number
  uniprot_id: string | null
  chembl_target_id: string | null
  target_class: string | null
  cns_role: string
  systems: string[]
  reference_ligands: string[]
  sequence_length: number | null
  pdb_structures: string[]
  notes: string | null
  provenance: Record<string, string>
}

export interface ApiError {
  error: { code: string; message: string; detail: Record<string, unknown> }
}

export class ApiRequestError extends Error {
  readonly code: string
  readonly detail: Record<string, unknown>
  readonly status: number

  constructor(status: number, payload: ApiError['error']) {
    super(payload.message)
    this.name = 'ApiRequestError'
    this.status = status
    this.code = payload.code
    this.detail = payload.detail
  }
}

const BASE = ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  const text = await res.text()
  if (!res.ok) {
    try {
      const parsed = JSON.parse(text) as ApiError
      if (parsed.error) throw new ApiRequestError(res.status, parsed.error)
    } catch (err) {
      if (err instanceof ApiRequestError) throw err
    }
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 400)}`)
  }
  return JSON.parse(text) as T
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),

  models: () =>
    request<{
      models: { model_id: string; available: boolean; unavailable_reason?: string; card: Record<string, unknown> | null }[]
      ensemble: Record<string, unknown>
      provenance: Record<string, unknown>
    }>('/api/models'),

  targets: (params?: { family?: string; system?: string; search?: string }) => {
    const qs = new URLSearchParams()
    if (params?.family) qs.set('family', params.family)
    if (params?.system) qs.set('system', params.system)
    if (params?.search) qs.set('search', params.search)
    const suffix = qs.toString() ? `?${qs}` : ''
    return request<{ count: number; coverage: Record<string, unknown>; targets: TargetRecord[] }>(
      `/api/targets${suffix}`,
    )
  },

  standardize: (structure: string, format = 'auto') =>
    request<{
      structure: StandardizedStructure
      identity_key: string
      identity_kind: string
      descriptors: Record<string, number> | null
      cns_descriptors: { score: number; components: Record<string, { value: number; score: number }>; interpretation: string } | null
      descriptor_set_version: string
      descriptor_names: string[]
      provenance: Record<string, unknown>
    }>('/api/standardize', {
      method: 'POST',
      body: JSON.stringify({ structure, format, compute_tautomer: true }),
    }),

  profile: (structure: string, targets?: string[], maxTargets = 60) =>
    request<ProfileResponse>('/api/profile', {
      method: 'POST',
      body: JSON.stringify({ structure, targets, max_targets: maxTargets }),
    }),

  mechanism: (structure: string) =>
    request<{
      compound_id: string
      graph_size: number
      status_counts: Record<string, number>
      n_paths: number
      paths: MechanismPath[]
      note: string
    }>('/api/mechanism', {
      method: 'POST',
      body: JSON.stringify({ structure }),
    }),

  report: async (structure: string, targets?: string[]): Promise<string> => {
    const res = await fetch(`${BASE}/api/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ structure, targets }),
    })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    return res.text()
  },
}

/** Describe how a score must be read. Never invent a probability from a z-score. */
export function scoreKindLabel(kind: ScoreKind): { short: string; explanation: string; isProbability: boolean } {
  switch (kind) {
    case 'probability':
      return {
        short: 'probability',
        explanation: 'Calibrated on held-out data; its calibration error is reported with the model.',
        isProbability: true,
      }
    case 'z_score':
      return {
        short: 'z-score',
        explanation:
          'Standardised against a fitted null distribution. Larger means more surprising, not more probable. Not a probability.',
        isProbability: false,
      }
    case 'p_value':
      return {
        short: 'p-value',
        explanation: 'Tail probability under the null model — P(data | null), never P(active).',
        isProbability: false,
      }
    case 'regression':
      return {
        short: 'regression',
        explanation: 'A predicted continuous value in the units stated by the model.',
        isProbability: false,
      }
    case 'rank':
      return { short: 'rank', explanation: 'An ordinal position, not a magnitude.', isProbability: false }
    case 'raw':
      return {
        short: 'raw score',
        explanation: 'Uncalibrated model output. Comparable only within this model.',
        isProbability: false,
      }
  }
}

import type { Prediction, TargetProfile } from '../api'
import { domainWarning, predictionState, scoreKindLabel, withheldScore } from '../api'

interface Props {
  target: TargetProfile
  onClose: () => void
}

function DimensionBar({ name, score, rationale }: { name: string; score: number; rationale: string }) {
  const cls = score > 0.66 ? '' : score > 0.33 ? 'warn' : 'bad'
  return (
    <div style={{ marginBottom: 6 }} title={rationale}>
      <div className="row small" style={{ justifyContent: 'space-between' }}>
        <span className="muted">{name.replace(/_/g, ' ')}</span>
        <span className="mono-sm">{score.toFixed(2)}</span>
      </div>
      <div className={`bar ${cls}`}>
        <span style={{ width: `${Math.round(score * 100)}%` }} />
      </div>
    </div>
  )
}

/**
 * A warning attached to a decision, shown next to the score it qualifies.
 *
 * This exists because an out-of-domain verdict reached with unvalidated thresholds is a
 * warning, not a limit: the score is presented and the UI has to say why the domain verdict
 * should not be read as a validation. Without it the page would imply a validation that
 * nobody performed.
 */
function DomainWarning({ text }: { text: string }) {
  return (
    <div className="note warn small" style={{ marginTop: 6 }}>
      <strong>Domain warning.</strong> {text}
    </div>
  )
}

function PredictionRow({ p }: { p: Prediction }) {
  const state = predictionState(p)
  const warning = domainWarning(p)

  // `failed` — a defect, not a limitation. Say so in those words.
  if (state === 'failed') {
    return (
      <tr>
        <td className="small">
          {p.model_id}
          <div className="muted small">v{p.model_version}</div>
        </td>
        <td className="small">
          <span className="badge bad">error</span>
        </td>
        <td className="muted small" colSpan={3}>
          the model raised while computing this prediction, so no score exists — this is a
          defect, not a limitation of the model.{' '}
          {p.abstention?.message ?? p.notes ?? ''}
        </td>
      </tr>
    )
  }

  // `unsupported` — the model was never fitted for this target. There is no number at all,
  // which is a different fact from a number that was withheld.
  if (state === 'unsupported') {
    return (
      <tr>
        <td className="small">
          {p.model_id}
          <div className="muted small">v{p.model_version}</div>
        </td>
        <td className="small">
          <span className="badge dim">no coverage</span>
        </td>
        <td className="muted small" colSpan={3}>
          this model was not fitted for this target. That is a coverage gap, not a prediction
          of inactivity — and never a score of zero.
        </td>
      </tr>
    )
  }

  // `abstained` — a number exists; the policy will not present it as a prediction.
  if (state === 'abstained') {
    const raw = withheldScore(p)
    return (
      <tr>
        <td className="small">
          {p.model_id}
          <div className="muted small">v{p.model_version}</div>
        </td>
        <td className="small">
          <span className="badge warn">{p.abstention?.reason ?? 'abstained'}</span>
        </td>
        <td className="muted small" colSpan={3}>
          {p.abstention?.message ?? 'the model declined to present a score'}
          {raw !== null && (
            <div className="muted small" style={{ marginTop: 4 }}>
              The model computed <span className="mono-sm">{raw.toFixed(3)}</span>; it is
              withheld and must not be read as a result.
            </div>
          )}
        </td>
      </tr>
    )
  }

  // `scored` — a presented number, with its kind and any domain warning.
  // TypeScript cannot narrow through `predictionState`, so the guard is restated rather than
  // cast away. A null score here would be a bug in the helper, not a value to render as 0.
  if (p.score === null || p.score_kind === null) {
    return (
      <tr>
        <td className="small">{p.model_id}</td>
        <td className="small">
          <span className="badge dim">unavailable</span>
        </td>
        <td className="muted small" colSpan={3}>
          no score and no score kind were returned for this prediction.
        </td>
      </tr>
    )
  }

  const kind = scoreKindLabel(p.score_kind)
  const tier = (p.domain_detail?.tier as string | undefined) ?? null
  return (
    <tr>
      <td className="small">
        {p.model_id}
        <div className="muted small">v{p.model_version}</div>
      </td>
      <td className="mono-sm">{p.score.toFixed(3)}</td>
      <td className="small">
        <span className={kind.isProbability ? 'badge pred' : 'badge dim'}>{kind.short}</span>
        <div className="muted small">{kind.explanation}</div>
        {warning && <DomainWarning text={warning} />}
      </td>
      <td className="small">
        {p.uncertainty === null ? (
          <span className="muted">not provided</span>
        ) : (
          <span className="mono-sm">
            {p.uncertainty.toFixed(3)} <span className="muted">{p.uncertainty_kind ?? ''}</span>
          </span>
        )}
      </td>
      <td className="small">
        {p.in_domain === null ? (
          <span className="muted" title="no applicability signal could be computed">
            unknown
          </span>
        ) : (
          <span className={tier === 'in_domain' ? '' : tier === 'marginal' ? 'warn' : 'bad'}>
            {tier ?? (p.in_domain ? 'in' : 'out')}
          </span>
        )}
      </td>
    </tr>
  )
}

/**
 * Describe how a stored `mechanism` value may be read. A missing or unrecognised scope is
 * treated as unclassified (legacy / pre-3.9.1.1 API): never as a demonstrated functional effect.
 */
function scopeDescription(scope: string | null | undefined): string {
  switch (scope) {
    case 'functional_effect_supported':
      return 'functional effect supported by this assay'
    case 'functional_effect_unknown':
      return 'functional assay — effect unknown'
    case 'binding_observation':
      return 'binding observation — not a functional effect'
    case 'source_action_annotation_only':
      return 'source annotation only — not a functional effect of this assay'
    case 'unclassified':
    case null:
    case undefined:
      return 'unclassified — no functional interpretation'
    default:
      return `${scope.replace(/_/g, ' ')} (unrecognised scope — no functional interpretation)`
  }
}

export function TargetDetail({ target, onClose }: Props) {
  const assessment = target.assessment
  const ens = target.ensemble

  return (
    <div className="panel">
      <div className="row">
        <div>
          <h2 style={{ margin: 0 }}>{target.gene_symbol}</h2>
          <div className="muted small">{target.protein_name}</div>
          <div className="muted small">
            {target.family} · {target.subfamily} ·{' '}
            {target.systems.length ? target.systems.join(', ') : 'no system assigned'}
          </div>
        </div>
        <span className="spacer" />
        <button onClick={onClose} className="small">
          close
        </button>
      </div>

      <div className="note info" style={{ marginTop: 12 }}>
        {target.claim}
      </div>

      {/* ---------------- experimental evidence ---------------- */}
      <h3>
        Experimental evidence{' '}
        {target.experimental.length > 0 ? (
          <span className="badge exp">{target.experimental.length} records</span>
        ) : (
          <span className="badge dim">none held</span>
        )}
      </h3>

      {target.experimental.length === 0 && (
        <p className="muted small">
          No stored measurement exists for this compound at this target. That is not evidence
          of inactivity — it means nothing is known here.
        </p>
      )}

      {target.experimental.length > 0 && (
        <>
          <div className="table-scroll" style={{ maxHeight: 240, overflowY: 'auto', marginBottom: 10 }}>
            <table>
              <thead>
                <tr>
                  <th>Endpoint</th>
                  <th>Value</th>
                  <th>Assay modality</th>
                  <th>Source action</th>
                  <th>Functional effect</th>
                  <th>Mechanism / scope</th>
                  <th>Assay</th>
                  <th>Target organism</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {target.experimental.map((e) => (
                  <tr key={e.evidence_id}>
                    <td className="mono-sm">{e.endpoint}</td>
                    <td className="mono-sm">
                      {e.qualifier !== '=' ? e.qualifier : ''}
                      {e.value.toLocaleString()} {e.unit}
                    </td>
                    <td className="small">{e.assay_modality ?? 'not recorded'}</td>
                    <td className="small">{e.source_action_type ?? '—'}</td>
                    <td className="small">
                      {e.functional_effect === null || e.functional_effect === undefined
                        ? 'NULL (not applicable)'
                        : e.functional_effect}
                    </td>
                    <td className="small">
                      {e.mechanism.replace(/_/g, ' ')}
                      <div className="muted small">{scopeDescription(e.mechanism_scope)}</div>
                    </td>
                    <td className="small" title={e.assay.assay_description ?? ''}>
                      {e.assay.technique.replace(/_/g, ' ')}
                    </td>
                    <td className="small">{e.assay.target_organism ?? '—'}</td>
                    <td className="small">
                      {e.attribution?.record_url ? (
                        <a href={e.attribution.record_url} target="_blank" rel="noreferrer">
                          {e.attribution.source_name} {e.attribution.record_id}
                        </a>
                      ) : (
                        <span>{e.attribution?.source_name ?? 'internal'}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {assessment && (
            <div className="grid2" style={{ marginTop: 12 }}>
              <div>
                <h4>Evidence assessment</h4>
                <div className="row" style={{ marginBottom: 6 }}>
                  <div className="bar" style={{ flex: 1 }}>
                    <span style={{ width: `${Math.round(assessment.evidence_strength * 100)}%` }} />
                  </div>
                  <strong className="mono-sm">{assessment.evidence_strength.toFixed(2)}</strong>
                </div>
                <p className="muted small" style={{ marginTop: 0 }}>
                  A bounded descriptive index over seven named dimensions.{' '}
                  <strong>Not a probability</strong> ({assessment.weights_version}).
                </p>
                {assessment.abstain && (
                  <div className="note warn small">
                    <strong>Abstains.</strong> {assessment.abstain_reason}
                  </div>
                )}
                <div className="muted small">
                  {assessment.n_records} record(s) from {assessment.n_independent} independent
                  publication group(s)
                  {assessment.n_records > assessment.n_independent
                    ? ` — ${(assessment.n_records / Math.max(1, assessment.n_independent)).toFixed(1)}×
                       row inflation, counted once`
                    : ''}
                </div>
              </div>
              <div>
                <h4>Dimensions</h4>
                {assessment.dimensions.map((d) => (
                  <DimensionBar key={d.name} name={d.name} score={d.score} rationale={d.rationale} />
                ))}
              </div>
            </div>
          )}

          {target.conflicts.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <h4>Conflicting measurements ({target.conflicts.length})</h4>
              {target.conflicts.map((c, i) => (
                <div key={i} className="note warn small">
                  <strong>{c.endpoint}</strong> — {c.fold_range.toFixed(1)}-fold spread across{' '}
                  {c.n} reports. {c.note}
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {/* ---------------- predictions ---------------- */}
      <h3>Model predictions</h3>
      {target.predictions.length === 0 ? (
        <p className="muted small">No model artifact covers this target.</p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Score</th>
                <th>How to read it</th>
                <th>Uncertainty</th>
                <th>In domain</th>
              </tr>
            </thead>
            <tbody>
              {target.predictions.map((p) => (
                <PredictionRow key={`${p.model_id}-${p.target_id}`} p={p} />
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* ---------------- ensemble ---------------- */}
      {ens && (
        <>
          <h3>
            Ensemble{' '}
            {ens.abstain ? (
              <span className="badge abstain">abstained</span>
            ) : (
              <span className="badge pred">
                {ens.ensemble_score?.toFixed(3)} {ens.score_kind}
              </span>
            )}
          </h3>
          {ens.abstain && <div className="note bad small">{ens.abstain_reason}</div>}
          <table>
            <thead>
              <tr>
                <th>Base model</th>
                <th>Raw</th>
                <th>Calibrated</th>
                <th>In domain</th>
                <th>Note</th>
              </tr>
            </thead>
            <tbody>
              {ens.contributions.map((c) => (
                <tr key={c.model_id}>
                  <td className="small">{c.model_id}</td>
                  <td className="mono-sm">
                    {c.raw_score === null ? '—' : c.raw_score.toFixed(3)}{' '}
                    <span className="muted small">{c.raw_kind ?? ''}</span>
                  </td>
                  <td className="mono-sm">
                    {c.calibrated_score === null ? '—' : c.calibrated_score.toFixed(3)}
                  </td>
                  <td className="small">
                    {c.in_domain === null ? '—' : c.in_domain ? 'in' : 'out'}
                  </td>
                  <td className="muted small">{c.note ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <details style={{ marginTop: 8 }}>
            <summary className="muted small" style={{ cursor: 'pointer' }}>
              Stacker inputs ({ens.feature_names.length} features) — reproducible by hand
            </summary>
            <pre className="mono-block" style={{ marginTop: 6 }}>
              {JSON.stringify(ens.feature_values, null, 2)}
            </pre>
          </details>
        </>
      )}

      {/* ---------------- applicability ---------------- */}
      {target.applicability && (
        <>
          <h3>Applicability domain</h3>
          <div
            className={`note ${
              target.applicability.in_domain === false
                ? 'bad'
                : target.applicability.in_domain === true
                  ? 'good'
                  : 'info'
            } small`}
          >
            {target.applicability.summary}
          </div>
          <table>
            <thead>
              <tr>
                <th>Check</th>
                <th>Value</th>
                <th>Threshold</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {target.applicability.checks.map((c) => (
                <tr key={c.name}>
                  <td className="small" title={c.rationale}>
                    {c.name.replace(/_/g, ' ')}
                  </td>
                  <td className="mono-sm">{c.value === null ? '—' : c.value.toFixed(3)}</td>
                  <td className="mono-sm">{c.threshold ?? '—'}</td>
                  <td className="small">{c.verdict}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}

import type { TargetProfile } from '../api'
import { scoreKindLabel } from '../api'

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
                  <th>Mechanism</th>
                  <th>Assay</th>
                  <th>Species</th>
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
                    <td className="small">{e.mechanism.replace(/_/g, ' ')}</td>
                    <td className="small" title={e.assay.assay_description ?? ''}>
                      {e.assay.technique.replace(/_/g, ' ')}
                    </td>
                    <td className="small">{e.assay.species ?? '—'}</td>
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
              {target.predictions.map((p) => {
                if (!p.available || p.score_kind === null || p.score === null) {
                  return (
                    <tr key={`${p.model_id}-${p.target_id}`}>
                      <td className="small">
                        {p.model_id}
                        <div className="muted small">v{p.model_version}</div>
                      </td>
                      <td className="small">
                        <span className="badge dim">no coverage</span>
                      </td>
                      <td className="muted small" colSpan={3}>
                        {p.notes ?? 'this model was not fitted for this target'}
                      </td>
                    </tr>
                  )
                }
                const kind = scoreKindLabel(p.score_kind)
                return (
                  <tr key={`${p.model_id}-${p.target_id}`}>
                    <td className="small">
                      {p.model_id}
                      <div className="muted small">v{p.model_version}</div>
                    </td>
                    <td className="mono-sm">{p.score.toFixed(3)}</td>
                    <td className="small">
                      <span className={kind.isProbability ? 'badge pred' : 'badge dim'}>
                        {kind.short}
                      </span>
                      <div className="muted small">{kind.explanation}</div>
                    </td>
                    <td className="small">
                      {p.uncertainty === null ? (
                        <span className="muted">not provided</span>
                      ) : (
                        <span className="mono-sm">
                          {p.uncertainty.toFixed(3)} {p.uncertainty_kind ?? ''}
                        </span>
                      )}
                    </td>
                    <td className="small">
                      {p.in_domain === null ? '—' : p.in_domain ? 'in' : 'out'}
                    </td>
                  </tr>
                )
              })}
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

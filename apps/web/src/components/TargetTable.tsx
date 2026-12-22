import type { TargetProfile } from '../api'
import { domainWarning, predictionState, scoreKindLabel } from '../api'

interface Props {
  targets: TargetProfile[]
  selected: string | null
  onSelect: (id: string) => void
  abstentions: { target_id: string; gene_symbol: string; reason: string | null }[]
}

function evidenceBadge(t: TargetProfile) {
  if (t.experimental.length > 0) {
    return <span className="badge exp">measured</span>
  }
  const usable = t.predictions.some((p) => p.available)
  if (!usable && !t.ensemble) {
    return <span className="badge dim">unassessed</span>
  }
  if (t.ensemble && !t.ensemble.abstain && t.ensemble.ensemble_score !== null) {
    return <span className="badge pred">predicted</span>
  }
  if (usable) {
    return <span className="badge dim">abstained</span>
  }
  return <span className="badge dim">no coverage</span>
}

/** The ensemble score cell never renders a probability when the score is not one. */
function EnsembleCell({ target }: { target: TargetProfile }) {
  const ens = target.ensemble
  if (!ens) return <span className="muted small">no ensemble</span>
  if (ens.abstain) {
    return (
      <span className="small" title={ens.abstain_reason ?? ''}>
        <span className="badge abstain">abstain</span>
      </span>
    )
  }
  if (ens.ensemble_score === null) return <span className="muted small">—</span>
  const isProb = ens.score_kind === 'probability'
  return (
    <div className="row" style={{ gap: 6 }}>
      <div className={`bar ${isProb ? 'pred' : 'warn'}`} style={{ width: 54 }}>
        <span style={{ width: `${Math.round(ens.ensemble_score * 100)}%` }} />
      </div>
      <span className="mono-sm">{ens.ensemble_score.toFixed(3)}</span>
    </div>
  )
}

/**
 * Model score cell. An unavailable prediction is shown as "no coverage" — never as 0.00,
 * which would read as a confident prediction of inactivity.
 *
 * Withheld predictions are excluded from `usable`: a score the policy abstained on is not a
 * score this table may rank by. Before the policy layer existed, `/api/profile` returned those
 * numbers and this cell would have shown one as an ordinary value.
 */
function ScoreCell({ target }: { target: TargetProfile }) {
  const scored = target.predictions.filter((p) => predictionState(p) === 'scored')
  const usable = scored.filter((p) => p.available && p.score !== null && p.score_kind !== null)
  const unavailable = target.predictions.length - usable.length
  const first = usable[0]
  if (!first || first.score === null || first.score_kind === null) {
    const abstained = target.predictions.some((p) => predictionState(p) === 'abstained')
    const failed = target.predictions.some((p) => predictionState(p) === 'failed')
    const title = failed
      ? 'The model raised while computing this prediction'
      : abstained
        ? 'The policy withheld the score for this target'
        : 'No model has been fitted for this target'
    return (
      <span className="muted small" title={title}>
        {failed ? 'error' : abstained ? 'withheld' : 'no coverage'}
        {unavailable > 0 ? ` (${unavailable})` : ''}
      </span>
    )
  }
  const kind = scoreKindLabel(first.score_kind)
  const warning = domainWarning(first)
  return (
    <div title={warning ?? kind.explanation}>
      <span className="mono-sm">{first.score.toFixed(2)}</span>{' '}
      <span className="muted small">{kind.short}</span>
      {!kind.isProbability && <span className="muted small"> · not a probability</span>}
      {warning && (
        <div className="warn small" title={warning}>
          domain not validated
        </div>
      )}
    </div>
  )
}

export function TargetTable({ targets, selected, onSelect, abstentions }: Props) {
  const ranked = [...targets].sort((a, b) => {
    const aExp = a.experimental.length > 0 ? 1 : 0
    const bExp = b.experimental.length > 0 ? 1 : 0
    if (aExp !== bExp) return bExp - aExp
    const aScore = a.ensemble && !a.ensemble.abstain ? (a.ensemble.ensemble_score ?? -1) : -1
    const bScore = b.ensemble && !b.ensemble.abstain ? (b.ensemble.ensemble_score ?? -1) : -1
    return bScore - aScore
  })

  const measured = ranked.filter((t) => t.experimental.length > 0)
  const predicted = ranked.filter((t) => t.experimental.length === 0)

  return (
    <div className="panel" style={{ padding: 0, overflow: 'hidden' }}>
      <div style={{ padding: '12px 16px 6px' }}>
        <div className="row">
          <h2 style={{ margin: 0 }}>CNS target profile</h2>
          <span className="spacer" />
          <span className="muted small">
            {measured.length} with experimental evidence · {predicted.length} predicted
          </span>
        </div>
        <p className="muted small" style={{ margin: '6px 0 10px' }}>
          Targets with measurements are listed first and are never ranked against modelled
          scores. Click a row for the full evidence and prediction record.
        </p>
      </div>
      <div style={{ maxHeight: 'calc(100vh - 260px)', overflowY: 'auto' }}>
        <table>
          <thead>
            <tr>
              <th>Target</th>
              <th>Family</th>
              <th>Evidence</th>
              <th>Ensemble</th>
              <th>Model score</th>
              <th>In domain</th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((t) => (
              <tr
                key={t.target_id}
                className={`clickable ${selected === t.target_id ? 'selected' : ''}`}
                onClick={() => onSelect(t.target_id)}
              >
                <td>
                  <div>
                    <strong>{t.gene_symbol}</strong>
                  </div>
                  <div className="muted small" style={{ maxWidth: 240 }}>
                    {t.protein_name}
                  </div>
                </td>
                <td className="small">
                  {t.family}
                  <div className="muted small">{t.subfamily}</div>
                </td>
                <td>
                  {evidenceBadge(t)}
                  {t.experimental.length > 0 && (
                    <div className="muted small">{t.experimental.length} records</div>
                  )}
                </td>
                <td>
                  <EnsembleCell target={t} />
                </td>
                <td>
                  <ScoreCell target={t} />
                </td>
                <td className="small">
                  {t.applicability ? (
                    t.applicability.in_domain === true ? (
                      <span className="badge ok">in</span>
                    ) : t.applicability.in_domain === false ? (
                      <span className="badge abstain">out</span>
                    ) : (
                      <span className="badge dim">n/a</span>
                    )
                  ) : (
                    <span className="muted">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {abstentions.length > 0 && (
        <div style={{ padding: '10px 16px', borderTop: '1px solid var(--border)' }}>
          <h4>Abstentions ({abstentions.length})</h4>
          <p className="muted small" style={{ marginTop: 0 }}>
            The system declined to combine model outputs for these targets, and says why.
          </p>
          <div style={{ maxHeight: 150, overflowY: 'auto' }}>
            {abstentions.slice(0, 12).map((a) => (
              <div key={a.target_id} className="small" style={{ marginBottom: 4 }}>
                <strong>{a.gene_symbol}</strong>{' '}
                <span className="muted">{a.reason}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

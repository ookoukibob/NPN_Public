import { useState } from 'react'
import type { CNSProfile } from '../api'

interface Props {
  value: string
  onChange: (v: string) => void
  onRun: () => void
  loading: boolean
  examples: { label: string; smiles: string }[]
  structure: CNSProfile['compound'] | null
  cns: CNSProfile['cns_descriptors'] | null
  onDownloadReport: (() => void) | null
}

export function StructurePanel({
  value,
  onChange,
  onRun,
  loading,
  examples,
  structure,
  cns,
  onDownloadReport,
}: Props) {
  const [showRaw, setShowRaw] = useState(false)

  return (
    <div className="col">
      <div>
        <h2>Structure</h2>
        <label htmlFor="smiles">SMILES, InChI, SDF block, or InChIKey</label>
        <textarea
          id="smiles"
          rows={5}
          value={value}
          spellCheck={false}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) onRun()
          }}
        />
        <div className="row" style={{ marginTop: 8 }}>
          <button className="primary" onClick={onRun} disabled={loading || !value.trim()}>
            {loading ? <span className="spinner" /> : 'Analyse'}
          </button>
          {onDownloadReport && (
            <button onClick={onDownloadReport} title="Markdown research report with full provenance">
              Report
            </button>
          )}
        </div>
      </div>

      <div>
        <h4>Examples</h4>
        <div className="row">
          {examples.map((ex) => (
            <button
              key={ex.label}
              className="small"
              style={{ padding: '3px 9px' }}
              onClick={() => onChange(ex.smiles)}
            >
              {ex.label}
            </button>
          ))}
        </div>
      </div>

      {structure && (
        <>
          <div>
            <h4>Standardized structure</h4>
            <dl className="kv">
              <dt>formula</dt>
              <dd>{structure.molecular_formula}</dd>
              <dt>MW</dt>
              <dd>{structure.molecular_weight.toFixed(2)}</dd>
              <dt>charge</dt>
              <dd>{structure.formal_charge > 0 ? `+${structure.formal_charge}` : structure.formal_charge}</dd>
              <dt>InChIKey</dt>
              <dd className="mono-sm" style={{ wordBreak: 'break-all' }}>
                {structure.inchikey ?? '—'}
              </dd>
              <dt>input</dt>
              <dd>{structure.input_format}</dd>
              <dt>stereo</dt>
              <dd>
                {structure.undefined_stereo_centres > 0 ? (
                  <span className="badge abstain">{structure.undefined_stereo_centres} undefined</span>
                ) : (
                  <span className="badge ok">specified</span>
                )}
              </dd>
            </dl>
          </div>

          <div>
            <div className="row">
              <h4 style={{ margin: 0 }}>Transforms</h4>
              <span className="spacer" />
              <button
                className="small"
                style={{ padding: '2px 8px' }}
                onClick={() => setShowRaw((s) => !s)}
              >
                {showRaw ? 'hide' : 'show'} detail
              </button>
            </div>
            <div className="timeline" style={{ marginTop: 8 }}>
              {structure.standardization_transforms.map((t, i) => (
                <div
                  key={`${t.step}-${i}`}
                  className={`step ${t.fired ? 'fired' : ''} ${t.severity === 'warning' ? 'warning' : ''}`}
                  title={t.rationale}
                >
                  <span className="dot" />
                  <span>
                    <strong>{t.step}</strong>{' '}
                    <span className="muted small">
                      {t.fired ? 'changed the molecule' : 'no change'}
                    </span>
                    {showRaw && (
                      <div className="muted small" style={{ marginTop: 2 }}>
                        {t.rationale}
                      </div>
                    )}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {structure.standardization_warnings.length > 0 && (
            <div>
              {structure.standardization_warnings.map((w, i) => (
                <div key={i} className="note warn small">
                  {w}
                </div>
              ))}
            </div>
          )}

          {cns && (
            <div>
              <h4>CNS descriptor panel</h4>
              <div className="row" style={{ marginBottom: 6 }}>
                <div className="bar" style={{ flex: 1 }}>
                  <span style={{ width: `${Math.round(cns.score * 100)}%` }} />
                </div>
                <strong>{cns.score.toFixed(2)}</strong>
              </div>
              {Object.entries(cns.components).map(([name, comp]) => (
                <div key={name} className="row small" style={{ justifyContent: 'space-between' }}>
                  <span className="muted">
                    {name}
                    {comp.surrogate_for ? ` (surrogate for ${comp.surrogate_for})` : ''}
                  </span>
                  <span className="mono-sm">
                    {comp.value.toFixed(1)} → {comp.score.toFixed(2)}
                  </span>
                </div>
              ))}
              <div className="note info small" style={{ marginTop: 8 }}>
                {cns.interpretation}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

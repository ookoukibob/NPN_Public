import type { MechanismPath } from '../api'

const STATUS_CLASS: Record<string, string> = {
  experimental: 'exp',
  curated: 'cur',
  computational: 'pred',
  hypothesis: 'hyp',
}

interface Props {
  mechanisms: MechanismPath[]
  limitations: string[]
}

export function MechanismPanel({ mechanisms, limitations }: Props) {
  if (mechanisms.length === 0) {
    return (
      <div className="panel">
        <h2>Mechanistic relationships</h2>
        <p className="muted">
          No mechanism path could be built. A path starts from a compound–target relationship
          that this platform actually holds evidence for; with no measurements and no
          in-domain predictions there is nothing to trace.
        </p>
        <div className="note info">
          This is the correct behaviour, not a failure. Inventing a plausible pathway from a
          structure alone is exactly what a mechanistic claim must not do.
        </div>
      </div>
    )
  }

  return (
    <div className="panel">
      <h2>Mechanistic relationships ({mechanisms.length} paths)</h2>
      <p className="muted small">
        Every edge carries its epistemic status, and a path is only as strong as its weakest
        edge. <strong>No path here is reported as a causal finding.</strong>
      </p>

      <div className="row" style={{ marginBottom: 12 }}>
        {Object.entries(STATUS_CLASS).map(([status, cls]) => (
          <span key={status} className={`badge ${cls}`}>
            {status}
          </span>
        ))}
      </div>

      <div style={{ maxHeight: 'calc(100vh - 300px)', overflowY: 'auto' }}>
        {mechanisms.slice(0, 40).map((path, i) => (
          <div
            key={i}
            style={{
              borderLeft: `3px solid var(--${path.weakest_status === 'hypothesis' ? 'hyp' : path.weakest_status === 'computational' ? 'pred' : path.weakest_status === 'curated' ? 'warn' : 'exp'})`,
              paddingLeft: 12,
              marginBottom: 14,
            }}
          >
            <div className="row small" style={{ marginBottom: 4 }}>
              {path.nodes.map((n, j) => (
                <span key={`${n}-${j}`} className="row" style={{ gap: 4 }}>
                  <span className="mono-sm">{n.replace(/^TGT_/, '').replace(/_HUMAN$/, '')}</span>
                  {j < path.nodes.length - 1 && <span className="muted">→</span>}
                </span>
              ))}
            </div>
            <div className="row small" style={{ marginBottom: 4 }}>
              <span className={`badge ${STATUS_CLASS[path.weakest_status] ?? 'dim'}`}>
                weakest: {path.weakest_status}
              </span>
              <span className="muted">{path.caveat}</span>
            </div>
            <details>
              <summary className="muted small" style={{ cursor: 'pointer' }}>
                {path.edges.length} edge(s) with provenance
              </summary>
              <div style={{ marginTop: 6 }}>
                {path.edges.map((e) => (
                  <div key={e.edge_id} className="small" style={{ marginBottom: 6 }}>
                    <span className={`badge ${STATUS_CLASS[e.epistemic_status] ?? 'dim'}`}>
                      {e.epistemic_status}
                    </span>{' '}
                    <span className="mono-sm">
                      {e.source_node} —{e.relation}→ {e.target_node}
                    </span>
                    <div className="muted small">{e.confidence_statement}</div>
                  </div>
                ))}
              </div>
            </details>
          </div>
        ))}
      </div>

      <h3>Standing limitations</h3>
      <ul className="muted small">
        {limitations.map((l, i) => (
          <li key={i}>{l}</li>
        ))}
      </ul>
    </div>
  )
}

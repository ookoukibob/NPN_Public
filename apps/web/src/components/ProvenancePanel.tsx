import type { CNSProfile } from '../api'

interface Props {
  provenance: Record<string, unknown>
  modelProvenance: Record<string, unknown>
  structure: CNSProfile['compound']
}

export function ProvenancePanel({ provenance, modelProvenance, structure }: Props) {
  const models = (modelProvenance.models as { model_id: string; version?: string; task?: string; computes?: string; does_not_compute?: string }[] | undefined) ?? []
  const dataset = provenance.dataset as Record<string, unknown> | null

  return (
    <div className="grid2">
      <div className="panel">
        <h2>Reproducibility block</h2>
        <p className="muted small">
          Everything needed to reproduce this result. The same block appears in the exported
          Markdown report.
        </p>
        <pre className="mono-block">{JSON.stringify(provenance, null, 2)}</pre>

        {dataset && (
          <>
            <h3>Dataset</h3>
            <dl className="kv">
              <dt>id</dt>
              <dd className="mono-sm">{String(dataset.dataset_id)}</dd>
              <dt>rows</dt>
              <dd>{String(dataset.n_rows)}</dd>
              <dt>source</dt>
              <dd>{String(dataset.source)}</dd>
              <dt>licence</dt>
              <dd>{String(dataset.source_license)}</dd>
              <dt>sha256</dt>
              <dd className="mono-sm" style={{ wordBreak: 'break-all' }}>
                {String(dataset.activity_sha256)}
              </dd>
            </dl>
          </>
        )}
      </div>

      <div className="panel">
        <h2>Models that produced these numbers</h2>
        {models.length === 0 ? (
          <p className="muted small">
            No model artifact was loaded for this request, so every target entry above rests on
            stored experimental evidence only.
          </p>
        ) : (
          models.map((m) => (
            <div key={m.model_id} style={{ marginBottom: 12 }}>
              <div className="row">
                <strong>{m.model_id}</strong>
                <span className="badge dim">v{m.version ?? '?'}</span>
                <span className="muted small">{m.task}</span>
              </div>
              {m.computes && <div className="small" style={{ marginTop: 4 }}>{m.computes}</div>}
              {m.does_not_compute && (
                <div className="note warn small" style={{ marginTop: 4 }}>
                  <strong>Does not compute:</strong> {m.does_not_compute}
                </div>
              )}
            </div>
          ))
        )}

        <h3>Structure provenance</h3>
        <dl className="kv">
          <dt>input format</dt>
          <dd>{structure.input_format}</dd>
          <dt>identity</dt>
          <dd className="mono-sm" style={{ wordBreak: 'break-all' }}>
            {structure.inchikey ?? structure.compound_id}
          </dd>
          <dt>transforms</dt>
          <dd>{structure.standardization_transforms.length} recorded</dd>
        </dl>
        <div className="note info small" style={{ marginTop: 8 }}>
          The input text is retained verbatim beside every derived representation, so a reader
          can always tell what was supplied versus what was computed.
        </div>
      </div>
    </div>
  )
}

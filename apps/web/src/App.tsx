import { useCallback, useEffect, useState } from 'react'
import { api, ApiRequestError, type HealthResponse, type ProfileResponse } from './api'
import { StructurePanel } from './components/StructurePanel'
import { TargetTable } from './components/TargetTable'
import { TargetDetail } from './components/TargetDetail'
import { MechanismPanel } from './components/MechanismPanel'
import { ProvenancePanel } from './components/ProvenancePanel'

type Tab = 'profile' | 'mechanism' | 'provenance'

const EXAMPLES: { label: string; smiles: string }[] = [
  { label: 'Caffeine', smiles: 'Cn1c(=O)c2c(ncn2C)n(C)c1=O' },
  { label: 'Psilocin', smiles: 'CN(C)CCc1c[nH]c2ccc(O)cc12' },
  { label: 'Haloperidol', smiles: 'O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1' },
  { label: 'Fluoxetine', smiles: 'CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1' },
  { label: 'MDMA', smiles: 'CC(NC)Cc1ccc2c(c1)OCO2' },
]

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [structure, setStructure] = useState(EXAMPLES[0]!.smiles)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<{ code: string; message: string; detail?: unknown } | null>(null)
  const [profile, setProfile] = useState<ProfileResponse | null>(null)
  const [selectedTarget, setSelectedTarget] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('profile')

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h)
        // Clear a stale failure: React StrictMode mounts effects twice in development, and
        // the first (aborted) probe used to leave `healthError` set for the whole session —
        // so a working API was reported as unreachable next to a registry count read from
        // that same API.
        setHealthError(null)
      })
      .catch((e: unknown) => setHealthError(e instanceof Error ? e.message : String(e)))
  }, [])

  const run = useCallback(
    async (smiles: string) => {
      setLoading(true)
      setError(null)
      try {
        const result = await api.profile(smiles, undefined, 60)
        setProfile(result)
        setSelectedTarget(null)
        setTab('profile')
      } catch (e) {
        if (e instanceof ApiRequestError) {
          setError({ code: e.code, message: e.message, detail: e.detail })
        } else {
          setError({ code: 'NETWORK', message: e instanceof Error ? e.message : String(e) })
        }
        setProfile(null)
      } finally {
        setLoading(false)
      }
    },
    [],
  )

  const downloadReport = useCallback(async () => {
    try {
      const markdown = await api.report(structure)
      const blob = new Blob([markdown], { type: 'text/markdown' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `cns-report-${profile?.profile.compound.inchikey ?? 'compound'}.md`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) {
      setError({ code: 'REPORT_FAILED', message: e instanceof Error ? e.message : String(e) })
    }
  }, [structure, profile])

  const selected = profile?.profile.targets.find((t) => t.target_id === selectedTarget) ?? null

  return (
    <div className="app">
      <header className="topbar">
        <h1>np-console</h1>
        <span className="muted small">CNS pharmacology intelligence</span>
        <div className="statusline">
          {health ? (
            <>
              <span>
                registry <strong>{health.registry_targets}</strong> targets
              </span>
              <span>
                dataset{' '}
                <strong>{health.dataset ? `${health.dataset.n_rows.toLocaleString()} rows` : 'none'}</strong>
              </span>
              <span>
                models{' '}
                <strong>
                  {Object.entries(health.models).filter(([, v]) => v.loaded).length}/
                  {Object.keys(health.models).length}
                </strong>
              </span>
            </>
          ) : healthError ? (
            <span className="badge abstain">API unreachable</span>
          ) : (
            <span className="muted">
              <span className="spinner" /> connecting
            </span>
          )}
        </div>
      </header>

      <aside className="left">
        <StructurePanel
          value={structure}
          onChange={setStructure}
          onRun={() => void run(structure)}
          loading={loading}
          examples={EXAMPLES}
          structure={profile?.profile.compound ?? null}
          cns={profile?.profile.cns_descriptors ?? null}
          onDownloadReport={profile ? downloadReport : null}
        />
      </aside>

      <main className="content">
        {error && (
          <div className="panel" style={{ borderColor: 'var(--bad)' }}>
            <div className="row">
              <span className="badge abstain">{error.code}</span>
              <strong>{error.message}</strong>
            </div>
            {error.detail ? (
              <pre className="mono-block" style={{ marginTop: 10 }}>
                {JSON.stringify(error.detail, null, 2)}
              </pre>
            ) : null}
          </div>
        )}

        {!profile && !error && !loading && (
          <div className="emptystate">
            <h2>Enter a structure</h2>
            <p>
              Predictions, experimental evidence and mechanistic hypotheses are reported
              separately and are never merged into a single number.
            </p>
            {healthError && !health && (
              <p className="badge abstain">
                The API is not reachable — start it with <code>uvicorn np_core.api.main:app</code>.
              </p>
            )}
          </div>
        )}

        {loading && !profile && (
          <div className="emptystate">
            <h2>
              <span className="spinner" /> Analysing
            </h2>
            <p>Standardizing the structure, scoring the target space and assembling evidence…</p>
          </div>
        )}

        {profile && (
          <>
            <div className="tabs">
              <button className={tab === 'profile' ? 'active' : ''} onClick={() => setTab('profile')}>
                Target profile ({profile.profile.targets.length})
              </button>
              <button
                className={tab === 'mechanism' ? 'active' : ''}
                onClick={() => setTab('mechanism')}
              >
                Mechanisms ({profile.profile.mechanisms.length})
              </button>
              <button
                className={tab === 'provenance' ? 'active' : ''}
                onClick={() => setTab('provenance')}
              >
                Provenance
              </button>
            </div>

            {tab === 'profile' && (
              <div className={selected ? 'split-layout' : ''}>
                <div>
                  <TargetTable
                    targets={profile.profile.targets}
                    selected={selectedTarget}
                    onSelect={setSelectedTarget}
                    abstentions={profile.profile.abstentions}
                  />
                </div>
                {selected && (
                  <div>
                    <TargetDetail target={selected} onClose={() => setSelectedTarget(null)} />
                  </div>
                )}
              </div>
            )}

            {tab === 'mechanism' && (
              <MechanismPanel
                mechanisms={profile.profile.mechanisms}
                limitations={profile.profile.limitations}
              />
            )}

            {tab === 'provenance' && (
              <ProvenancePanel
                provenance={profile.provenance}
                modelProvenance={profile.profile.provenance}
                structure={profile.profile.compound}
              />
            )}
          </>
        )}
      </main>
    </div>
  )
}

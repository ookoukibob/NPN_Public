/**
 * Minimal library view (phase 3): list, simple name filter, selection via
 * navigation, quarantine report, and a create entry point. Deliberately
 * minimal — no charts, no dashboards, no advanced search, no AI.
 */
import { AlertTriangle, Plus } from 'lucide-react'
import { NavLink, useNavigate } from 'react-router-dom'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useLibraryStore } from '@/app/libraryStore'
import type { Drug } from '@/domain/drug/drug'
import { OriginBadge } from './components/OriginBadge'

/**
 * Source-origin indicator for the list (phase 36): which external source
 * systems a record carries imported data from, plus the identifiers that
 * make it recognizable. The detail page holds the complete view — the list
 * deliberately stays scannable and never repeats every chemical property.
 */
function SourceOriginLine({ drug }: { readonly drug: Drug }) {
  const records = drug.sourceRecords
  if (records === undefined || records.length === 0) return null
  return (
    <span className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      {records.map((record) => {
        const identifiers = [
          record.identifiers.pubchemCid !== undefined ? `CID ${record.identifiers.pubchemCid}` : null,
          record.identifiers.chemblId ?? null,
          record.identifiers.casNumber !== undefined ? `CAS ${record.identifiers.casNumber}` : null,
        ].filter((part): part is string => part !== null)
        const measurementCount = record.observations.length
        return (
          <span
            key={record.source}
            className="flex flex-wrap items-center gap-2"
            data-testid="list-source-origin"
          >
            <Badge variant="outline">
              {record.provenance.sourceName} {record.sourceId}
            </Badge>
            {identifiers.length > 0 && <span>{identifiers.join(' · ')}</span>}
            <span>
              {measurementCount} measurement{measurementCount === 1 ? '' : 's'}
            </span>
          </span>
        )
      })}
    </span>
  )
}

export function DrugLibraryView() {
  const navigate = useNavigate()
  const status = useLibraryStore((s) => s.status)
  const drugs = useLibraryStore((s) => s.drugs)
  const quarantine = useLibraryStore((s) => s.quarantine)
  const filter = useLibraryStore((s) => s.filter)
  const error = useLibraryStore((s) => s.error)
  const setFilter = useLibraryStore((s) => s.setFilter)

  const needle = filter.trim().toLowerCase()
  const visible = needle.length === 0
    ? drugs
    : drugs.filter(
        (drug) =>
          drug.identifiers.name.toLowerCase().includes(needle) ||
          drug.identifiers.synonyms.some((s) => s.toLowerCase().includes(needle)),
      )

  if (status === 'error') {
    return (
      <p role="alert" className="text-sm text-destructive">
        Library failed to load: {error ?? 'unknown error'}
      </p>
    )
  }

  if (status !== 'ready') {
    return (
      <p role="status" className="text-sm text-muted-foreground">
        Loading library…
      </p>
    )
  }

  return (
    <div className="space-y-4">
      {quarantine.length > 0 && (
        <Alert variant="destructive" data-testid="quarantine-banner">
          <AlertTriangle aria-hidden="true" className="size-4" />
          <AlertTitle>Unreadable records kept in storage</AlertTitle>
          <AlertDescription>
            {quarantine.length} stored record{quarantine.length === 1 ? '' : 's'} failed validation
            and {quarantine.length === 1 ? 'was' : 'were'} left untouched (never deleted). Ids:{' '}
            {quarantine.map((q) => q.id).join(', ')}
          </AlertDescription>
        </Alert>
      )}

      {error !== null && status === 'ready' && (
        <Alert variant="destructive" data-testid="library-error">
          <AlertTitle>Last operation failed</AlertTitle>
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="grid w-full max-w-sm gap-2">
          <Label htmlFor="library-filter">Filter by name or synonym</Label>
          <Input
            id="library-filter"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="e.g. Compound"
            data-testid="library-filter"
          />
        </div>
        <Button onClick={() => navigate('/library/new')} data-testid="new-drug">
          <Plus aria-hidden="true" className="size-4" />
          New drug
        </Button>
      </div>

      <p className="text-sm text-muted-foreground" data-testid="library-count">
        {visible.length} of {drugs.length} record{drugs.length === 1 ? '' : 's'}
      </p>

      {drugs.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          The library is empty. Records you create are stored locally in your browser.
        </p>
      ) : (
        <ul className="grid gap-2" data-testid="drug-list">
          {visible.map((drug) => (
            <li key={drug.id}>
              <NavLink to={`/library/${drug.id}`} className="block">
                <Card>
                  <CardContent className="flex flex-wrap items-center gap-2 py-3">
                    <span className="font-medium">{drug.identifiers.name}</span>
                    <OriginBadge origin={drug.origin} />
                    {drug.tags.map((tag) => (
                      <span key={tag} className="text-xs text-muted-foreground">
                        #{tag}
                      </span>
                    ))}
                    <SourceOriginLine drug={drug} />
                  </CardContent>
                </Card>
              </NavLink>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

/**
 * Minimal UI tests: list rendering/filtering/quarantine banner, detail
 * provenance + storage-origin display, edit/create safeguard behavior
 * (explicit units, validated numbers, provenance preservation on edit,
 * target-metadata preservation on edit, identifier-metadata preservation
 * on edit, no provenance editing).
 *
 * The singleton store is seeded directly with synthetic fixture state — no
 * database access happens in these tests, and form submissions that fail
 * local validation never reach the repository.
 */
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Drug } from '@/domain/drug/drug'
import type { DrugInput } from '@/data/repositories/repository'
import {
  FIXTURE_NOTE,
  FIXTURE_TIMESTAMP,
  syntheticDrug,
  syntheticDrugB,
} from '../../tests/fixtures'
import { useLibraryStore } from '@/app/libraryStore'
import { DrugDetailView } from './DrugDetailView'
import { DrugForm } from './DrugForm'
import { DrugLibraryView } from './DrugLibraryView'
import type { LibraryState } from './store'

function seedState(partial: Partial<LibraryState>): void {
  useLibraryStore.setState(partial)
}

/** Original action, restored after tests that swap it for a spy. */
const originalDeleteDrug = useLibraryStore.getState().deleteDrug
const originalHydrate = useLibraryStore.getState().hydrate

afterEach(() => {
  useLibraryStore.setState({
    status: 'idle',
    drugs: [],
    metadata: undefined,
    quarantine: [],
    selectedDrugId: null,
    error: null,
    filter: '',
    deleteDrug: originalDeleteDrug,
    hydrate: originalHydrate,
  })
})

function renderList() {
  return render(
    <MemoryRouter initialEntries={['/library']}>
      <Routes>
        <Route path="/library" element={<DrugLibraryView />} />
        <Route path="/library/new" element={<p>new page</p>} />
        <Route path="/library/:drugId" element={<p>detail page</p>} />
      </Routes>
    </MemoryRouter>,
  )
}

function renderDetail(drugId: string) {
  return render(
    <MemoryRouter initialEntries={[`/library/${drugId}`]}>
      <Routes>
        <Route path="/library/:drugId" element={<DrugDetailView drugId={drugId} />} />
      </Routes>
    </MemoryRouter>,
  )
}

describe('DrugLibraryView', () => {
  it('lists records with storage-origin badges and a count', () => {
    seedState({
      status: 'ready',
      drugs: [syntheticDrug(), syntheticDrugB()],
      metadata: undefined,
    })
    renderList()

    expect(screen.getByText('Fixture Compound A')).toBeInTheDocument()
    expect(screen.getByText('Fixture Compound B')).toBeInTheDocument()
    expect(screen.getAllByTestId('origin-badge')[0]).toHaveTextContent('Entered by you')
    expect(screen.getByTestId('library-count')).toHaveTextContent('2 of 2 records')
  })

  it('filters by name and synonym without touching storage', () => {
    seedState({
      status: 'ready',
      drugs: [syntheticDrug(), syntheticDrugB()],
      metadata: undefined,
    })
    renderList()

    fireEvent.change(screen.getByTestId('library-filter'), {
      target: { value: 'compound b' },
    })
    expect(screen.getByText('Fixture Compound B')).toBeInTheDocument()
    expect(screen.queryByText('Fixture Compound A')).not.toBeInTheDocument()
    expect(screen.getByTestId('library-count')).toHaveTextContent('1 of 2 records')
  })

  it('reports quarantined records in a banner instead of hiding them', () => {
    seedState({
      status: 'ready',
      drugs: [syntheticDrug()],
      metadata: undefined,
      quarantine: [{ id: 'bad-1', errors: ['origin: invalid'], record: { id: 'bad-1' } }],
    })
    renderList()

    const banner = screen.getByTestId('quarantine-banner')
    expect(banner).toHaveTextContent('bad-1')
    expect(banner).toHaveTextContent('never deleted')
    // The valid record still renders.
    expect(screen.getByText('Fixture Compound A')).toBeInTheDocument()
  })

  it('shows the first-run empty state', () => {
    seedState({ status: 'ready', drugs: [], metadata: undefined })
    renderList()
    expect(screen.getByText(/The library is empty/)).toBeInTheDocument()
  })

  it('surfaces the loading and failure states', () => {
    seedState({ status: 'loading', drugs: [], metadata: undefined })
    const { unmount } = renderList()
    // Announced as a status, so assistive technology hears the wait state.
    expect(screen.getByRole('status')).toHaveTextContent('Loading library…')
    unmount()

    seedState({ status: 'error', drugs: [], metadata: undefined, error: 'storage unavailable' })
    renderList()
    // Blocking failure is announced as an alert, not rendered as plain text.
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Library failed to load: storage unavailable',
    )
  })
})

describe('DrugDetailView', () => {
  it('shows parameters with units and whole provenance badges (user record)', () => {
    seedState({ status: 'ready', drugs: [syntheticDrug()], metadata: undefined })
    renderDetail('fixture-drug-1')

    expect(screen.getByTestId('drug-detail')).toBeInTheDocument()
    expect(screen.getByTestId('param-Kd')).toHaveTextContent('12.4 nM')
    const badges = screen.getAllByTestId('provenance-badge')
    expect(badges[0]).toHaveTextContent('Literature')
    expect(badges[0]?.getAttribute('title')).toContain('Synthetic fixture source')
    expect(badges[1]).toHaveTextContent('User-entered')

    // User-entered records are editable.
    expect(screen.getByTestId('edit-drug')).toBeInTheDocument()
    expect(screen.getByTestId('delete-drug')).toBeInTheDocument()
  })

  it('keeps imported records read-only in the UI', () => {
    seedState({
      status: 'ready',
      drugs: [syntheticDrug({ origin: 'imported' })],
      metadata: undefined,
    })
    renderDetail('fixture-drug-1')

    expect(screen.queryByTestId('edit-drug')).not.toBeInTheDocument()
    expect(screen.getByTestId('readonly-note')).toHaveTextContent('read-only')
    expect(screen.getByTestId('origin-badge')).toHaveTextContent('Imported')
  })

  it('reports unknown ids instead of rendering an empty shell', () => {
    seedState({ status: 'ready', drugs: [], metadata: undefined })
    renderDetail('no-such-id')
    expect(screen.getByTestId('drug-not-found')).toBeInTheDocument()
  })

  it('opens a prefilled form on Edit; local validation blocks an empty name', () => {
    seedState({ status: 'ready', drugs: [syntheticDrug()], metadata: undefined })
    renderDetail('fixture-drug-1')

    fireEvent.click(screen.getByTestId('edit-drug'))
    const nameInput = screen.getByTestId('drug-name') as HTMLInputElement
    expect(nameInput.value).toBe('Fixture Compound A')

    fireEvent.change(nameInput, { target: { value: '   ' } })
    fireEvent.submit(screen.getByTestId('drug-form'))

    expect(screen.getByTestId('form-errors')).toHaveTextContent('Name is required.')
    // Still on the form — nothing was sent to the repository.
    expect(screen.getByTestId('drug-form')).toBeInTheDocument()
  })

  it('requires an explicit acknowledgement before deleting', () => {
    seedState({ status: 'ready', drugs: [syntheticDrug()], metadata: undefined })
    renderDetail('fixture-drug-1')

    fireEvent.click(screen.getByTestId('delete-drug'))

    // The destructive button is replaced by a named confirmation step that
    // names the record and carries focus.
    const confirm = screen.getByTestId('delete-drug-confirm')
    expect(screen.getByTestId('delete-confirm-text')).toHaveTextContent('Fixture Compound A')
    expect(screen.queryByTestId('delete-drug')).not.toBeInTheDocument()
    expect(document.activeElement).toBe(confirm)
    // Nothing was deleted yet.
    expect(useLibraryStore.getState().drugs).toHaveLength(1)

    // Escape cancels and returns focus to the Delete button.
    fireEvent.keyDown(confirm, { key: 'Escape' })
    expect(screen.queryByTestId('delete-drug-confirm')).not.toBeInTheDocument()
    expect(screen.getByTestId('delete-drug')).toBeInTheDocument()
    expect(document.activeElement).toBe(screen.getByTestId('delete-drug'))
    expect(useLibraryStore.getState().drugs).toHaveLength(1)
  })

  it('deletes only after the explicit confirmation is activated', async () => {
    const deleteDrug = vi.fn(async () => ({ status: 'ok' as const }))
    useLibraryStore.setState({ deleteDrug })
    seedState({ status: 'ready', drugs: [syntheticDrug()], metadata: undefined })
    renderDetail('fixture-drug-1')

    fireEvent.click(screen.getByTestId('delete-drug'))
    fireEvent.click(screen.getByTestId('delete-drug-confirm'))

    // The confirm action carries the revision token the page was based
    // on (phase 20 review fix); the fixture has none → 0.
    await vi.waitFor(() =>
      expect(deleteDrug).toHaveBeenCalledWith('fixture-drug-1', 0),
    )
    // The record leaves the detail view once the repository confirmed it.
    await vi.waitFor(() =>
      expect(screen.queryByTestId('drug-detail')).not.toBeInTheDocument(),
    )
  })

  it('a stale delete conflicts (phase 20 review fix): nothing deleted, conflict named, delete locked until reload', async () => {
    const deleteDrug = vi.fn(async () => ({
      status: 'conflict' as const,
      message: 'record "fixture-drug-1" changed elsewhere: nothing was deleted',
    }))
    const hydrate = vi.fn(async () => {})
    useLibraryStore.setState({ deleteDrug, hydrate })
    seedState({ status: 'ready', drugs: [syntheticDrug()], metadata: undefined })
    renderDetail('fixture-drug-1')

    fireEvent.click(screen.getByTestId('delete-drug'))
    fireEvent.click(screen.getByTestId('delete-drug-confirm'))

    // The conflict is named distinctly from ordinary failures, states
    // that the deletion did not happen, and the record's detail view is
    // still there.
    const conflict = await screen.findByTestId('delete-conflict')
    expect(conflict).toHaveTextContent('Deletion did not happen')
    expect(conflict).toHaveTextContent('changed elsewhere')
    expect(screen.getByTestId('drug-detail')).toBeInTheDocument()
    expect(screen.queryByTestId('delete-drug-confirm')).not.toBeInTheDocument()
    // The confirm action carried the page's revision token; exactly one
    // attempt — never an automatic retry.
    expect(deleteDrug).toHaveBeenCalledWith('fixture-drug-1', 0)
    expect(deleteDrug).toHaveBeenCalledTimes(1)
    // No session-wide error banner: the conflict belongs to this flow.
    expect(screen.queryByTestId('detail-error')).not.toBeInTheDocument()

    // The delete action is locked until the user reloads/reviews.
    expect(screen.getByTestId('delete-drug')).toBeDisabled()

    // The recovery action re-hydrates the session explicitly and clears
    // the conflict.
    fireEvent.click(screen.getByTestId('delete-conflict-reload'))
    await vi.waitFor(() => expect(hydrate).toHaveBeenCalledTimes(1))
    expect(screen.queryByTestId('delete-conflict')).not.toBeInTheDocument()
  })
})

describe('DrugForm — scientific editing safeguards', () => {
  function renderForm() {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  function addTargetWithName(name: string): void {
    fireEvent.click(screen.getByTestId('add-target'))
    const nameInputs = screen.getAllByLabelText(/Target name/)
    fireEvent.change(nameInputs[nameInputs.length - 1] as HTMLInputElement, {
      target: { value: name },
    })
  }

  function fillParam(kind: string, value: string, unit: string): void {
    fireEvent.click(screen.getByTestId('add-param'))
    fireEvent.change(screen.getByLabelText('Parameter *'), { target: { value: kind } })
    fireEvent.change(screen.getByLabelText('Value *'), { target: { value } })
    fireEvent.change(screen.getByLabelText('Unit *'), { target: { value: unit } })
  }

  it('offers only catalog molar-concentration units, with no default', () => {
    renderForm()
    addTargetWithName('TEST-R')
    fireEvent.click(screen.getByTestId('add-param'))
    const unitSelect = screen.getByLabelText('Unit *') as HTMLSelectElement
    expect([...unitSelect.options].map((o) => o.value)).toEqual([
      '',
      'M',
      'mM',
      'µM',
      'nM',
      'pM',
      'fM',
    ])
    expect(unitSelect.value).toBe('') // explicit choice required
    const kindSelect = screen.getByLabelText('Parameter *') as HTMLSelectElement
    expect(kindSelect.value).toBe('')
  })

  it('rejects a non-finite value', () => {
    const { onSave } = renderForm()
    addTargetWithName('TEST-R')
    fillParam('kd', 'not-a-number', 'nM')
    fireEvent.submit(screen.getByTestId('drug-form'))
    expect(screen.getByTestId('form-errors')).toHaveTextContent('is not a finite number')
    expect(onSave).not.toHaveBeenCalled()
  })

  it('rejects a negative concentration', () => {
    const { onSave } = renderForm()
    addTargetWithName('TEST-R')
    fillParam('kd', '-3', 'nM')
    fireEvent.submit(screen.getByTestId('drug-form'))
    expect(screen.getByTestId('form-errors')).toHaveTextContent('cannot be negative')
    expect(onSave).not.toHaveBeenCalled()
  })

  it('announces a failed submit as an alert and focuses the first invalid control', () => {
    renderForm()
    fireEvent.submit(screen.getByTestId('drug-form'))

    expect(screen.getByTestId('form-errors')).toHaveAttribute('role', 'alert')

    const nameInput = screen.getByTestId('drug-name')
    expect(nameInput).toHaveAttribute('aria-invalid', 'true')
    expect(nameInput).toHaveAttribute('aria-describedby', 'drug-form-error-0')
    expect(document.getElementById('drug-form-error-0')).toHaveTextContent('Name is required.')
    expect(document.activeElement).toBe(nameInput)
  })

  it('points a parameter error at exactly that parameter control', async () => {
    const { onSave } = renderForm()
    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Fixture Compound N' },
    })
    addTargetWithName('TEST-R')
    fillParam('kd', '-3', 'nM')
    fireEvent.submit(screen.getByTestId('drug-form'))

    const valueInput = document.getElementById('param-value-1-0')
    expect(valueInput).toHaveAttribute('aria-invalid', 'true')
    expect(valueInput).toHaveAttribute('aria-describedby', 'drug-form-error-0')
    expect(document.getElementById('drug-form-error-0')).toHaveTextContent('cannot be negative')
    expect(document.activeElement).toBe(valueInput)
    expect(onSave).not.toHaveBeenCalled()

    // Correcting the value clears the association on the next submit.
    fireEvent.change(valueInput as HTMLInputElement, { target: { value: '3' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(screen.queryByTestId('form-errors')).not.toBeInTheDocument()
    expect(screen.getByTestId('drug-name')).toHaveAttribute('aria-invalid', 'false')
  })

  it('requires kind, value and unit together', () => {
    const { onSave } = renderForm()
    addTargetWithName('TEST-R')
    fireEvent.click(screen.getByTestId('add-param'))
    fireEvent.change(screen.getByLabelText('Value *'), { target: { value: '5' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    expect(screen.getByTestId('form-errors')).toHaveTextContent(
      'each parameter needs a kind, a value and a unit',
    )
    expect(onSave).not.toHaveBeenCalled()
  })

  it('rejects duplicate target names', () => {
    const { onSave } = renderForm()
    addTargetWithName('TEST-R')
    addTargetWithName('test-r')
    fireEvent.submit(screen.getByTestId('drug-form'))
    expect(screen.getByTestId('form-errors')).toHaveTextContent('duplicate target name')
    expect(onSave).not.toHaveBeenCalled()
  })

  it('saves a valid record with user-entry provenance stamped per parameter', async () => {
    const { onSave } = renderForm()
    addTargetWithName('TEST-R')
    fillParam('kd', '12.4', 'nM')
    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Fixture Compound N' },
    })
    fireEvent.change(screen.getByLabelText(/^Synonyms/), {
      target: { value: 'FCN, other' },
    })
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'fixture, demo' } })
    fireEvent.change(screen.getByLabelText(/^Notes/), { target: { value: '  ' } })

    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    expect(input.identifiers.name).toBe('Fixture Compound N')
    expect(input.identifiers.synonyms).toEqual(['FCN', 'other'])
    expect(input.tags).toEqual(['fixture', 'demo'])
    expect(input.notes).toBeUndefined() // blank notes are stored as absent
    expect(input.targets).toHaveLength(1)
    const target = input.targets?.[0]
    expect(target?.name).toBe('TEST-R')
    expect(target?.kd?.value).toBe(12.4)
    expect(target?.kd?.unit).toBe('nM')
    // Provenance: exactly user-entry, stamped now — never anything else.
    expect(target?.kd?.provenance).toMatchObject({ type: 'user' })
    expect(target?.kd?.provenance).toHaveProperty('recordedAt')
    expect(Object.keys(target?.kd?.provenance ?? {})).toEqual(['type', 'recordedAt'])
  })

  it('prefills an edit from the stored record, keeping its provenance out of reach', () => {
    render(<DrugForm drug={syntheticDrug()} onSave={vi.fn()} onCancel={vi.fn()} />)
    expect((screen.getByTestId('drug-name') as HTMLInputElement).value).toBe('Fixture Compound A')
    // Two targets, each with its stored parameter preselected.
    expect(screen.getAllByTestId('target-row')).toHaveLength(2)
    expect((screen.getAllByLabelText('Parameter *')[0] as HTMLSelectElement).value).toBe('kd')
    expect((screen.getAllByLabelText('Value *')[0] as HTMLInputElement).value).toBe('12.4')
    expect((screen.getAllByLabelText('Unit *')[0] as HTMLSelectElement).value).toBe('nM')
    expect(screen.getByLabelText('Notes')).toHaveTextContent(FIXTURE_NOTE)
    // No provenance controls exist anywhere in the form.
    expect(screen.queryByText(/provenance/i)).not.toBeInTheDocument()
  })
})

describe('DrugForm — provenance preservation on edit', () => {
  /**
   * Complete synthetic literature provenance: every optional field plus an
   * unknown extension key — exactly the whole object an unchanged parameter
   * must keep through an unrelated edit. Invented fixture data, never
   * pharmacological information.
   */
  const LITERATURE = {
    type: 'literature' as const,
    source: 'Synthetic fixture source',
    citation: 'Invented for tests, 2026',
    doi: '10.5555/synthetic-fixture',
    url: 'https://example.invalid/synthetic-fixture',
    accessedAt: FIXTURE_TIMESTAMP,
    notes: FIXTURE_NOTE,
    syntheticExtension: 'synthetic-extension-value',
  }
  const USER_PROVENANCE = { type: 'user' as const, recordedAt: FIXTURE_TIMESTAMP }

  /**
   * Two targets whose Kd parameters share the same value and unit but carry
   * different provenance — any name-based, position-based or order-based
   * identity mistake therefore surfaces as the wrong provenance object on
   * the wrong target.
   */
  function editableFixture(): Drug {
    return syntheticDrug({
      targets: [
        {
          id: 'fixture-target-1',
          name: 'TEST-R',
          kd: { value: 12.4, unit: 'nM', provenance: LITERATURE },
        },
        {
          id: 'fixture-target-2',
          name: 'TEST-S',
          kd: { value: 12.4, unit: 'nM', provenance: USER_PROVENANCE },
          ic50: { value: 88, unit: 'nM', provenance: USER_PROVENANCE },
        },
      ],
    })
  }

  function renderEdit(drug: Drug) {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm drug={drug} onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  function targetRows(): HTMLElement[] {
    return screen.getAllByTestId('target-row')
  }

  /** A fresh user entry: exactly `{ type, recordedAt }` with a current ISO time. */
  function expectFreshUserStamp(provenance: unknown): void {
    expect(provenance).toMatchObject({ type: 'user' })
    expect(Object.keys(provenance ?? {})).toEqual(['type', 'recordedAt'])
    const recordedAt = (provenance as { recordedAt?: unknown }).recordedAt
    expect(recordedAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/)
    expect(recordedAt).not.toBe(FIXTURE_TIMESTAMP)
  }

  it('preserves the complete provenance of unchanged parameters when name, tags and notes change', async () => {
    const drug = editableFixture()
    const { onSave } = renderEdit(drug)

    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Fixture Compound A Renamed' },
    })
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'fixture, edited' } })
    fireEvent.change(screen.getByLabelText(/^Notes/), {
      target: { value: 'Synthetic note after edit' },
    })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    expect(input.identifiers.name).toBe('Fixture Compound A Renamed')
    expect(input.tags).toEqual(['fixture', 'edited'])
    expect(input.notes).toBe('Synthetic note after edit')

    // Rows keep their stable stored identity through the edit.
    expect(input.targets?.[0]?.id).toBe('fixture-target-1')
    expect(input.targets?.[1]?.id).toBe('fixture-target-2')

    // The literature provenance is written back as the very same whole
    // object — citation, DOI, URL, accessedAt, notes, unknown extension key.
    const kd = input.targets?.[0]?.kd
    expect(kd?.value).toBe(12.4)
    expect(kd?.unit).toBe('nM')
    expect(kd?.provenance).toEqual(LITERATURE)
    expect(kd?.provenance).toBe(LITERATURE) // same object — never rebuilt or mutated
    expect(kd?.provenance).toHaveProperty('syntheticExtension', 'synthetic-extension-value')

    // Sibling parameters keep their original provenance objects too, and the
    // source drug object itself was not mutated along the way.
    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
    expect(drug.targets[0]?.kd?.provenance).toEqual(LITERATURE)
  })

  it("restamps only the parameter whose value changed; others retain their provenance", async () => {
    const { onSave } = renderEdit(editableFixture())
    const rowA = targetRows()[0] as HTMLElement
    fireEvent.change(within(rowA).getByLabelText('Value *'), { target: { value: '50' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    const kd = input.targets?.[0]?.kd
    expect(kd?.value).toBe(50)
    expectFreshUserStamp(kd?.provenance)

    // Every unaffected parameter keeps its original provenance object.
    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
  })

  it("restamps only the parameter whose unit changed; others retain their provenance", async () => {
    const { onSave } = renderEdit(editableFixture())
    const rowA = targetRows()[0] as HTMLElement
    fireEvent.change(within(rowA).getByLabelText('Unit *'), { target: { value: 'µM' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    const kd = input.targets?.[0]?.kd
    expect(kd?.value).toBe(12.4)
    expect(kd?.unit).toBe('µM')
    expectFreshUserStamp(kd?.provenance)

    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
  })

  it('keeps provenance when an equivalent textual number parses to the same value (12.4 → 12.40)', async () => {
    const { onSave } = renderEdit(editableFixture())
    const rowA = targetRows()[0] as HTMLElement
    fireEvent.change(within(rowA).getByLabelText('Value *'), { target: { value: '12.40' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    const kd = input.targets?.[0]?.kd
    expect(kd?.value).toBe(12.4) // Object.is-equal to the stored number
    expect(kd?.provenance).toBe(LITERATURE)
  })

  it("never carries the previous kind's provenance over to a changed kind", async () => {
    const { onSave } = renderEdit(editableFixture())
    const rowA = targetRows()[0] as HTMLElement
    fireEvent.change(within(rowA).getByLabelText('Parameter *'), { target: { value: 'ki' } })
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    const target = input.targets?.[0]
    expect(target?.kd).toBeUndefined() // the old kind is gone, not merged
    expect(target?.ki?.value).toBe(12.4)
    expect(target?.ki?.unit).toBe('nM')
    expectFreshUserStamp(target?.ki?.provenance) // fresh entry — never the old kind's
    expect(target?.ki?.provenance).not.toHaveProperty('source')

    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
  })

  it('matches provenance by stable identity only — never by name, position or order', async () => {
    const { onSave } = renderEdit(editableFixture())

    // Rename the surviving target: its own parameters must not move.
    const rowB = targetRows()[1] as HTMLElement
    fireEvent.change(within(rowB).getByLabelText('Target name *'), {
      target: { value: 'TEST-S RENAMED' },
    })

    // Remove the first target — its literature provenance leaves with it.
    fireEvent.click(
      within(targetRows()[0] as HTMLElement).getByRole('button', { name: 'Remove target TEST-R' }),
    )

    // Re-create a target with the same name and the same Kd value/unit as
    // the removed one: a new identity must not inherit the old provenance.
    fireEvent.click(screen.getByTestId('add-target'))
    const rowsAfterAdd = targetRows()
    const newRow = rowsAfterAdd[rowsAfterAdd.length - 1] as HTMLElement
    fireEvent.change(within(newRow).getByLabelText('Target name *'), {
      target: { value: 'TEST-R' },
    })
    fireEvent.click(within(newRow).getByTestId('add-param'))
    fireEvent.change(within(newRow).getByLabelText('Parameter *'), { target: { value: 'kd' } })
    fireEvent.change(within(newRow).getByLabelText('Value *'), { target: { value: '12.4' } })
    fireEvent.change(within(newRow).getByLabelText('Unit *'), { target: { value: 'nM' } })

    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    expect(input.targets).toHaveLength(2)

    // The surviving target shifted array position — its provenance did not.
    const survivor = input.targets?.[0]
    expect(survivor?.id).toBe('fixture-target-2')
    expect(survivor?.name).toBe('TEST-S RENAMED')
    expect(survivor?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(survivor?.ic50?.provenance).toBe(USER_PROVENANCE)

    // The re-created row has no stored identity: a fresh user entry — not
    // the removed target's literature provenance, not the other target's.
    const recreated = input.targets?.[1]
    expect(recreated?.name).toBe('TEST-R')
    expect(recreated).not.toHaveProperty('id')
    expect(recreated?.kd?.value).toBe(12.4)
    expectFreshUserStamp(recreated?.kd?.provenance)
    expect(recreated?.kd?.provenance).not.toHaveProperty('source')
  })

  it('stamps only a newly added parameter with user provenance', async () => {
    const { onSave } = renderEdit(editableFixture())
    const rowA = targetRows()[0] as HTMLElement
    fireEvent.click(within(rowA).getByTestId('add-param'))
    const kinds = within(rowA).getAllByLabelText('Parameter *')
    fireEvent.change(kinds[kinds.length - 1] as HTMLSelectElement, { target: { value: 'ki' } })
    const values = within(rowA).getAllByLabelText('Value *')
    fireEvent.change(values[values.length - 1] as HTMLInputElement, { target: { value: '7' } })
    const units = within(rowA).getAllByLabelText('Unit *')
    fireEvent.change(units[units.length - 1] as HTMLSelectElement, { target: { value: 'nM' } })

    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))

    const input = onSave.mock.calls[0]?.[0] as DrugInput
    const target = input.targets?.[0]
    expect(target?.kd?.provenance).toBe(LITERATURE) // existing parameter untouched
    expect(target?.ki?.value).toBe(7)
    expectFreshUserStamp(target?.ki?.provenance) // new parameter: normal user entry

    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
  })
})

describe('DrugForm — target metadata preservation on edit', () => {
  /**
   * Synthetic target-level metadata — invented fixture values, never
   * pharmacological information. Three targets with deliberately different
   * metadata shapes: all four supported fields, only a gene, and none at
   * all — absent metadata must stay absent through every edit.
   */
  const NOTE_A = 'Synthetic target note A — not pharmacological information.'
  const LITERATURE = {
    type: 'literature' as const,
    source: 'Synthetic fixture source',
    citation: 'Invented for tests, 2026',
    syntheticExtension: 'synthetic-extension-value',
  }
  const USER_PROVENANCE = { type: 'user' as const, recordedAt: FIXTURE_TIMESTAMP }

  function metadataFixture(): Drug {
    return syntheticDrug({
      targets: [
        {
          id: 'fixture-target-1',
          name: 'TEST-R',
          gene: 'SYNTH-A',
          action: 'antagonist',
          species: 'synthetic',
          notes: NOTE_A,
          kd: { value: 12.4, unit: 'nM', provenance: LITERATURE },
        },
        {
          id: 'fixture-target-2',
          name: 'TEST-S',
          gene: 'SYNTH-B',
          kd: { value: 12.4, unit: 'nM', provenance: USER_PROVENANCE },
          ic50: { value: 88, unit: 'nM', provenance: USER_PROVENANCE },
        },
        {
          id: 'fixture-target-3',
          name: 'TEST-X',
          kd: { value: 5, unit: 'nM', provenance: USER_PROVENANCE },
        },
      ],
    })
  }

  function renderEdit(drug: Drug) {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm drug={drug} onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  function targetRows(): HTMLElement[] {
    return screen.getAllByTestId('target-row')
  }

  /**
   * Submit the form and return the exact `DrugInput` handed to `onSave`
   * (structural parameter type — no dependence on vitest's Mock generics).
   */
  async function submitAndGetInput(onSave: {
    mock: { calls: ReadonlyArray<readonly [input: DrugInput]> }
  }): Promise<DrugInput> {
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    return onSave.mock.calls[0]?.[0] as DrugInput
  }

  it('keeps all four metadata fields when only the drug name, synonyms, tags and notes change', async () => {
    const drug = metadataFixture()
    const { onSave } = renderEdit(drug)

    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Fixture Compound A Renamed' },
    })
    fireEvent.change(screen.getByLabelText(/^Synonyms/), { target: { value: 'FCA, RENAMED' } })
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'fixture, edited' } })
    fireEvent.change(screen.getByLabelText(/^Notes/), {
      target: { value: 'Synthetic note after edit' },
    })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.name).toBe('Fixture Compound A Renamed')
    expect(input.identifiers.synonyms).toEqual(['FCA', 'RENAMED'])
    expect(input.tags).toEqual(['fixture', 'edited'])
    expect(input.notes).toBe('Synthetic note after edit')

    // The full-metadata target keeps every field, its id and its parameter
    // provenance (the Phase 9A rule is untouched by this fix).
    expect(input.targets?.[0]).toMatchObject({
      id: 'fixture-target-1',
      name: 'TEST-R',
      gene: 'SYNTH-A',
      action: 'antagonist',
      species: 'synthetic',
      notes: NOTE_A,
    })
    expect(input.targets?.[0]?.kd?.provenance).toBe(LITERATURE)

    // The partial-metadata target keeps exactly its own gene; the bare
    // target gains nothing.
    expect(input.targets?.[1]).toMatchObject({ id: 'fixture-target-2', gene: 'SYNTH-B' })
    expect(input.targets?.[1]).not.toHaveProperty('action')
    expect(input.targets?.[1]).not.toHaveProperty('species')
    expect(input.targets?.[1]).not.toHaveProperty('notes')
    expect(input.targets?.[2]).not.toHaveProperty('gene')
    expect(input.targets?.[2]).not.toHaveProperty('action')
    expect(input.targets?.[2]).not.toHaveProperty('species')
    expect(input.targets?.[2]).not.toHaveProperty('notes')

    // The source record and its nested objects were not mutated along the way.
    expect(drug.targets[0]).toMatchObject({
      gene: 'SYNTH-A',
      action: 'antagonist',
      species: 'synthetic',
      notes: NOTE_A,
    })
    expect(drug.targets[0]?.kd?.provenance).toEqual(LITERATURE)
  })

  it('keeps a target’s metadata when only that target is renamed', async () => {
    const { onSave } = renderEdit(metadataFixture())
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Target name *'), {
      target: { value: 'TEST-R RENAMED' },
    })
    const input = await submitAndGetInput(onSave)

    expect(input.targets?.[0]).toMatchObject({
      id: 'fixture-target-1',
      name: 'TEST-R RENAMED',
      gene: 'SYNTH-A',
      action: 'antagonist',
      species: 'synthetic',
      notes: NOTE_A,
    })
    expect(input.targets?.[0]?.kd?.provenance).toBe(LITERATURE)
  })

  it('keeps metadata and sibling provenance when one scientific parameter changes', async () => {
    const { onSave } = renderEdit(metadataFixture())
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Value *'), {
      target: { value: '50' },
    })
    const input = await submitAndGetInput(onSave)

    // Target metadata rides through the parameter edit unchanged…
    expect(input.targets?.[0]).toMatchObject({
      id: 'fixture-target-1',
      gene: 'SYNTH-A',
      action: 'antagonist',
      species: 'synthetic',
      notes: NOTE_A,
    })
    // …the changed parameter alone is restamped (Phase 9A rule intact)…
    expect(input.targets?.[0]?.kd?.value).toBe(50)
    expect(input.targets?.[0]?.kd?.provenance).toMatchObject({ type: 'user' })
    expect(Object.keys(input.targets?.[0]?.kd?.provenance ?? {})).toEqual(['type', 'recordedAt'])
    // …and the unchanged siblings keep their original provenance objects.
    expect(input.targets?.[1]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]?.ic50?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[2]?.kd?.provenance).toBe(USER_PROVENANCE)
    expect(input.targets?.[1]).toMatchObject({ id: 'fixture-target-2', gene: 'SYNTH-B' })
    expect(input.targets?.[2]).toMatchObject({ id: 'fixture-target-3' })
    expect(input.targets?.[2]).not.toHaveProperty('gene')
  })

  it('keeps each target’s own distinct metadata through renames of every row', async () => {
    const { onSave } = renderEdit(metadataFixture())
    const names = ['RENAMED-R', 'RENAMED-S', 'RENAMED-X']
    targetRows().forEach((row, index) => {
      fireEvent.change(within(row).getByLabelText('Target name *'), {
        target: { value: names[index] },
      })
    })
    const input = await submitAndGetInput(onSave)

    expect(input.targets?.[0]).toMatchObject({
      id: 'fixture-target-1',
      name: 'RENAMED-R',
      gene: 'SYNTH-A',
      action: 'antagonist',
      species: 'synthetic',
      notes: NOTE_A,
    })
    // The second target’s gene is its own — not the first target’s fields.
    expect(input.targets?.[1]).toMatchObject({
      id: 'fixture-target-2',
      name: 'RENAMED-S',
      gene: 'SYNTH-B',
    })
    expect(input.targets?.[1]).not.toHaveProperty('action')
    expect(input.targets?.[1]).not.toHaveProperty('species')
    expect(input.targets?.[1]).not.toHaveProperty('notes')
    // The third target never had metadata and gains none.
    expect(Object.keys(input.targets?.[2] ?? {})).toEqual(['id', 'name', 'kd'])
  })

  it('does not move a removed target’s metadata onto a survivor after a position shift', async () => {
    const { onSave } = renderEdit(metadataFixture())

    // Remove the first row (the full-metadata one) — the survivors shift
    // up one position — and rename the now-second survivor as well.
    fireEvent.click(
      within(targetRows()[0] as HTMLElement).getByRole('button', { name: 'Remove target TEST-R' }),
    )
    const shifted = targetRows()
    fireEvent.change(within(shifted[1] as HTMLElement).getByLabelText('Target name *'), {
      target: { value: 'TEST-X RENAMED' },
    })
    const input = await submitAndGetInput(onSave)

    expect(input.targets).toHaveLength(2)
    // The survivor that took over position 0 keeps its own gene only —
    // never the removed target’s action/species/notes.
    expect(input.targets?.[0]).toMatchObject({
      id: 'fixture-target-2',
      name: 'TEST-S',
      gene: 'SYNTH-B',
    })
    expect(input.targets?.[0]).not.toHaveProperty('action')
    expect(input.targets?.[0]).not.toHaveProperty('species')
    expect(input.targets?.[0]).not.toHaveProperty('notes')
    // The survivor that shifted to position 1 stays bare.
    expect(input.targets?.[1]).toMatchObject({ id: 'fixture-target-3', name: 'TEST-X RENAMED' })
    expect(Object.keys(input.targets?.[1] ?? {})).toEqual(['id', 'name', 'kd'])
  })

  it('does not restore or inherit metadata when a removed target’s name is recreated', async () => {
    const { onSave } = renderEdit(metadataFixture())

    // Remove the full-metadata TEST-R, then add a new target with the same
    // name and the same Kd value/unit: a new identity inherits nothing.
    fireEvent.click(
      within(targetRows()[0] as HTMLElement).getByRole('button', { name: 'Remove target TEST-R' }),
    )
    fireEvent.click(screen.getByTestId('add-target'))
    const rowsAfterAdd = targetRows()
    const newRow = rowsAfterAdd[rowsAfterAdd.length - 1] as HTMLElement
    fireEvent.change(within(newRow).getByLabelText('Target name *'), {
      target: { value: 'TEST-R' },
    })
    fireEvent.click(within(newRow).getByTestId('add-param'))
    fireEvent.change(within(newRow).getByLabelText('Parameter *'), { target: { value: 'kd' } })
    fireEvent.change(within(newRow).getByLabelText('Value *'), { target: { value: '12.4' } })
    fireEvent.change(within(newRow).getByLabelText('Unit *'), { target: { value: 'nM' } })
    const input = await submitAndGetInput(onSave)

    expect(input.targets).toHaveLength(3)
    // Survivors keep their own metadata (and the shifted bare one stays bare).
    expect(input.targets?.[0]).toMatchObject({ id: 'fixture-target-2', gene: 'SYNTH-B' })
    expect(input.targets?.[0]).not.toHaveProperty('action')
    expect(Object.keys(input.targets?.[1] ?? {})).toEqual(['id', 'name', 'kd'])
    // The recreated row carries only what the form collected: no stored id,
    // no gene/action/species/notes — not even as explicit undefined keys.
    expect(input.targets?.[2]?.name).toBe('TEST-R')
    expect(Object.keys(input.targets?.[2] ?? {})).toEqual(['name', 'kd'])
    expect(input.targets?.[2]?.kd?.value).toBe(12.4)
  })

  it('leaves absent metadata absent after an unrelated edit — no fabricated or undefined keys', async () => {
    const { onSave } = renderEdit(metadataFixture())
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'fixture, edited' } })
    const input = await submitAndGetInput(onSave)

    // Exact key sets: the partial target has only its gene, the bare
    // target none of the four fields — an explicit `field: undefined`
    // key would fail these assertions just like a fabricated value.
    expect(Object.keys(input.targets?.[0] ?? {})).toEqual([
      'id',
      'name',
      'gene',
      'action',
      'species',
      'notes',
      'kd',
    ])
    expect(Object.keys(input.targets?.[1] ?? {})).toEqual(['id', 'name', 'gene', 'kd', 'ic50'])
    expect(Object.keys(input.targets?.[2] ?? {})).toEqual(['id', 'name', 'kd'])
    expect(input.targets?.[1]).toMatchObject({ gene: 'SYNTH-B' })
  })

  it('create mode submits only what the user entered — no metadata is invented', async () => {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm onSave={onSave} onCancel={vi.fn()} />)

    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'New Compound' } })
    fireEvent.click(screen.getByTestId('add-target'))
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Target name *'), {
      target: { value: 'NEW-T' },
    })
    fireEvent.click(within(targetRows()[0] as HTMLElement).getByTestId('add-param'))
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Parameter *'), {
      target: { value: 'kd' },
    })
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Value *'), {
      target: { value: '4.2' },
    })
    fireEvent.change(within(targetRows()[0] as HTMLElement).getByLabelText('Unit *'), {
      target: { value: 'nM' },
    })
    const input = await submitAndGetInput(onSave)

    // The repository assigns the id (never the UI) and no stored metadata
    // exists to inherit: exactly name + parameter, nothing else.
    expect(Object.keys(input.targets?.[0] ?? {})).toEqual(['name', 'kd'])
    expect(input.targets?.[0]?.name).toBe('NEW-T')
    expect(input.targets?.[0]?.kd).toMatchObject({ value: 4.2, unit: 'nM' })
  })
})

describe('DrugForm — identifier metadata preservation on edit', () => {
  /**
   * Data-integrity audit DI-01: the form edits only `name` and `synonyms`,
   * but `DrugChanges.identifiers` replaces the whole structure — so the
   * stored-only recognized fields (`description`, `casNumber`) must be
   * reattached from the record at submit. Present keeps its exact stored
   * value; absent stays absent — no key at all, never an explicit
   * `undefined`. All values are synthetic fixtures, not pharmacological
   * information.
   */
  const DESCRIPTION = 'Synthetic fixture description — not pharmacological information.'
  const CAS = 'SYNTH-CAS-0001'

  function identifiersFixture(identifiers: Drug['identifiers']): Drug {
    return syntheticDrug({ identifiers })
  }

  function renderEdit(drug: Drug) {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm drug={drug} onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  /**
   * Submit the form and return the exact `DrugInput` handed to `onSave`
   * (structural parameter type — no dependence on vitest's Mock generics).
   */
  async function submitAndGetInput(onSave: {
    mock: { calls: ReadonlyArray<readonly [input: DrugInput]> }
  }): Promise<DrugInput> {
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    return onSave.mock.calls[0]?.[0] as DrugInput
  }

  it('keeps description and casNumber when only the drug name changes', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({
        name: 'Fixture Compound A',
        synonyms: ['FCA'],
        description: DESCRIPTION,
        casNumber: CAS,
      }),
    )
    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Fixture Compound A Renamed' },
    })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.name).toBe('Fixture Compound A Renamed')
    expect(Object.keys(input.identifiers).sort()).toEqual([
      'casNumber',
      'description',
      'name',
      'synonyms',
    ])
    expect(input.identifiers.description).toBe(DESCRIPTION)
    expect(input.identifiers.casNumber).toBe(CAS)
    expect(input.identifiers.synonyms).toEqual(['FCA'])
  })

  it('keeps description and casNumber when synonyms, tags and notes change', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({
        name: 'Fixture Compound A',
        synonyms: ['FCA'],
        description: DESCRIPTION,
        casNumber: CAS,
      }),
    )
    fireEvent.change(screen.getByLabelText(/^Synonyms/), { target: { value: 'FCA, EDITED' } })
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'fixture, edited' } })
    fireEvent.change(screen.getByLabelText(/^Notes/), { target: { value: 'Edited note' } })
    const input = await submitAndGetInput(onSave)

    // The editable fields carry the form's new values …
    expect(input.identifiers.synonyms).toEqual(['FCA', 'EDITED'])
    expect(input.tags).toEqual(['fixture', 'edited'])
    expect(input.notes).toBe('Edited note')
    // … while the stored-only fields ride through unchanged.
    expect(Object.keys(input.identifiers).sort()).toEqual([
      'casNumber',
      'description',
      'name',
      'synonyms',
    ])
    expect(input.identifiers.description).toBe(DESCRIPTION)
    expect(input.identifiers.casNumber).toBe(CAS)
  })

  it('keeps a lone description without gaining a casNumber', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({ name: 'Fixture Compound A', synonyms: ['FCA'], description: DESCRIPTION }),
    )
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'Renamed' } })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.description).toBe(DESCRIPTION)
    expect(Object.keys(input.identifiers).sort()).toEqual(['description', 'name', 'synonyms'])
    // An explicit `undefined` property would still satisfy toHaveProperty.
    expect(input.identifiers).not.toHaveProperty('casNumber')
  })

  it('keeps a lone casNumber without gaining a description', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({ name: 'Fixture Compound A', synonyms: ['FCA'], casNumber: CAS }),
    )
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'Renamed' } })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.casNumber).toBe(CAS)
    expect(Object.keys(input.identifiers).sort()).toEqual(['casNumber', 'name', 'synonyms'])
    expect(input.identifiers).not.toHaveProperty('description')
  })

  it('adds neither field when the record never had them', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({ name: 'Fixture Compound A', synonyms: ['FCA'] }),
    )
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: 'edited' } })
    const input = await submitAndGetInput(onSave)

    expect(Object.keys(input.identifiers).sort()).toEqual(['name', 'synonyms'])
    expect(input.identifiers).not.toHaveProperty('description')
    expect(input.identifiers).not.toHaveProperty('casNumber')
  })

  it('submits editable name and synonyms from form state, not the stored record', async () => {
    const { onSave } = renderEdit(
      identifiersFixture({
        name: 'Fixture Compound A',
        synonyms: ['FCA'],
        description: DESCRIPTION,
        casNumber: CAS,
      }),
    )
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'Form State Name' } })
    fireEvent.change(screen.getByLabelText(/^Synonyms/), { target: { value: 'FORM, STATE' } })
    const input = await submitAndGetInput(onSave)

    // The stored originals are not reattached over the editable fields …
    expect(input.identifiers.name).toBe('Form State Name')
    expect(input.identifiers.synonyms).toEqual(['FORM', 'STATE'])
    expect(input.identifiers.name).not.toBe('Fixture Compound A')
    // … and the stored-only fields still come from the record.
    expect(input.identifiers.description).toBe(DESCRIPTION)
    expect(input.identifiers.casNumber).toBe(CAS)
  })

  it('does not mutate the source drug record or its identifiers', async () => {
    const drug = identifiersFixture({
      name: 'Fixture Compound A',
      synonyms: ['FCA'],
      description: DESCRIPTION,
      casNumber: CAS,
    })
    const snapshot = structuredClone(drug)
    const { onSave } = renderEdit(drug)
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'Renamed' } })
    fireEvent.change(screen.getByLabelText(/^Synonyms/), { target: { value: 'RE' } })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.description).toBe(DESCRIPTION)
    expect(drug).toEqual(snapshot)
    expect(drug.identifiers).toEqual(snapshot.identifiers)
    expect(Object.keys(drug.identifiers).sort()).toEqual([
      'casNumber',
      'description',
      'name',
      'synonyms',
    ])
  })

  it('create mode still submits only name and synonyms — nothing is invented', async () => {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm onSave={onSave} onCancel={vi.fn()} />)
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: 'New Compound' } })
    const input = await submitAndGetInput(onSave)

    expect(Object.keys(input.identifiers).sort()).toEqual(['name', 'synonyms'])
    expect(input.identifiers).not.toHaveProperty('description')
    expect(input.identifiers).not.toHaveProperty('casNumber')
  })
})

describe('DrugForm — untouched list/text preservation on edit', () => {
  /**
   * Data-integrity audit DI-03: the comma-delimited draft is potentially
   * lossy (distinct arrays render identically), so unchanged status is
   * decided by comparing the current draft *text* with the mount-time
   * baseline — never by re-splitting — and an unchanged field submits the
   * stored source value verbatim: embedded commas, duplicate entries and
   * edge whitespace all survive. All values are synthetic fixtures, not
   * pharmacological information.
   */
  const PADDED_NAME = '  Fixture Compound A  '
  const PADDED_NOTES = '  Synthetic edge-note with padding  '

  function r4Fixture(): Drug {
    return syntheticDrug({
      identifiers: {
        name: PADDED_NAME,
        synonyms: ['Alpha,Beta', 'X', 'X'],
        description: FIXTURE_NOTE,
      },
      tags: ['one,two', 'duplicate', 'duplicate'],
      notes: PADDED_NOTES,
    })
  }

  function renderEdit(drug: Drug) {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm drug={drug} onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  async function submitAndGetInput(onSave: {
    mock: { calls: ReadonlyArray<readonly [input: DrugInput]> }
  }): Promise<DrugInput> {
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    return onSave.mock.calls[0]?.[0] as DrugInput
  }

  it('keeps embedded commas and duplicate entries in untouched synonyms and tags', async () => {
    const { onSave } = renderEdit(r4Fixture())
    const input = await submitAndGetInput(onSave)

    // Regression (audit DI-03 repro R4): this previously re-split and
    // de-duplicated both arrays without the user touching them.
    expect(input.identifiers.synonyms).toEqual(['Alpha,Beta', 'X', 'X'])
    expect(input.tags).toEqual(['one,two', 'duplicate', 'duplicate'])
  })

  it('preserves an untouched name and top-level notes byte-for-byte', async () => {
    const { onSave } = renderEdit(r4Fixture())
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.name).toBe(PADDED_NAME)
    expect(input.notes).toBe(PADDED_NOTES)
  })

  it('leaves every untouched field verbatim when an unrelated field changes', async () => {
    const { onSave } = renderEdit(r4Fixture())
    // Unrelated edit: add a target row; no drug-level draft is touched.
    fireEvent.click(screen.getByTestId('add-target'))
    const nameInputs = screen.getAllByLabelText(/Target name/)
    fireEvent.change(nameInputs[nameInputs.length - 1] as HTMLInputElement, {
      target: { value: 'NEW-T' },
    })
    const input = await submitAndGetInput(onSave)

    expect(input.targets).toHaveLength(3)
    expect(input.identifiers.synonyms).toEqual(['Alpha,Beta', 'X', 'X'])
    expect(input.tags).toEqual(['one,two', 'duplicate', 'duplicate'])
    expect(input.identifiers.name).toBe(PADDED_NAME)
    expect(input.notes).toBe(PADDED_NOTES)
  })

  it('still parses a synonyms or tags draft the user actually changed', async () => {
    const { onSave } = renderEdit(r4Fixture())
    fireEvent.change(screen.getByLabelText(/^Synonyms/), {
      target: { value: '  New Syn , Other , Other  ' },
    })
    fireEvent.change(screen.getByLabelText(/^Tags/), { target: { value: ' alpha , beta , beta ' } })
    const input = await submitAndGetInput(onSave)

    // The established parser policy applies only to changed drafts:
    // comma-split, trimmed, empty parts dropped, de-duplicated.
    expect(input.identifiers.synonyms).toEqual(['New Syn', 'Other'])
    expect(input.tags).toEqual(['alpha', 'beta'])
  })

  it('trims only the name and notes drafts the user actually changed', async () => {
    const { onSave } = renderEdit(r4Fixture())
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: '  Renamed  ' } })
    fireEvent.change(screen.getByLabelText(/^Notes/), { target: { value: '  edited note  ' } })
    const input = await submitAndGetInput(onSave)

    expect(input.identifiers.name).toBe('Renamed')
    expect(input.notes).toBe('edited note')
    // The untouched lists stay verbatim even though other fields changed.
    expect(input.identifiers.synonyms).toEqual(['Alpha,Beta', 'X', 'X'])
    expect(input.tags).toEqual(['one,two', 'duplicate', 'duplicate'])
  })

  it('treats a draft reverted to its exact initial text as unchanged', async () => {
    const { onSave } = renderEdit(r4Fixture())
    fireEvent.change(screen.getByLabelText(/^Synonyms/), { target: { value: 'typed something' } })
    fireEvent.change(screen.getByLabelText(/^Synonyms/), {
      target: { value: 'Alpha,Beta, X, X' },
    })
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: '  Something Else  ' } })
    fireEvent.change(screen.getByLabelText('Name *'), { target: { value: PADDED_NAME } })
    const input = await submitAndGetInput(onSave)

    // Back at the exact baseline: the SOURCE value is submitted, not a
    // re-parse of the display text (which would lose the comma entry and
    // the duplicates) and not a trim of the padded name.
    expect(input.identifiers.synonyms).toEqual(['Alpha,Beta', 'X', 'X'])
    expect(input.identifiers.name).toBe(PADDED_NAME)
  })

  it('keeps an absent top-level notes field absent through an edit', async () => {
    const { notes: _notes, ...withoutNotes } = syntheticDrug()
    const { onSave } = renderEdit(withoutNotes)
    const input = await submitAndGetInput(onSave)

    // The form always submits the `notes` key (documented contract:
    // explicit `undefined` = clear), so absence is expressed as that
    // clear — an invented value would fail this — and `toRecord` omits
    // the key from the stored row (records.ts, covered by mapper tests).
    expect(input.notes).toBeUndefined()
    expect(input.identifiers.name).toBe('Fixture Compound A')
  })

  it('keeps an explicitly empty top-level notes value present', async () => {
    const { onSave } = renderEdit(syntheticDrug({ notes: '' }))
    const input = await submitAndGetInput(onSave)

    expect(input).toHaveProperty('notes', '')
  })
})

describe('DrugForm — negative-zero parameter preservation on edit', () => {
  /**
   * Audit DI-04 (form path): the input shows a stored `-0` as `"0"`
   * (`String(-0)`), so a submit used to re-parse it to `+0`, fail the
   * `Object.is` provenance check and restamp the untouched parameter with
   * fresh user provenance. Fix: a draft still reading the source's own
   * textual representation submits the SOURCE number verbatim — matched by
   * stable target id + parameter kind, never by re-parsing. Synthetic
   * fixtures only; every sign assertion uses `Object.is`.
   */
  const LITERATURE = {
    type: 'literature' as const,
    source: 'Synthetic fixture source',
    citation: 'Invented for tests, 2026',
    doi: '10.5555/synthetic-fixture',
    url: 'https://example.invalid/synthetic-fixture',
    accessedAt: FIXTURE_TIMESTAMP,
    notes: FIXTURE_NOTE,
    syntheticExtension: 'synthetic-extension-value',
  }
  const USER_PROVENANCE = { type: 'user' as const, recordedAt: FIXTURE_TIMESTAMP }

  /** Target 1 carries the negative zero; target 2 a +0 and an ordinary value. */
  function negZeroFixture(): Drug {
    return syntheticDrug({
      targets: [
        {
          id: 'negzero-target-1',
          name: 'NZ-R',
          kd: { value: -0, unit: 'nM', provenance: LITERATURE },
        },
        {
          id: 'negzero-target-2',
          name: 'NZ-S',
          kd: { value: 12.4, unit: 'nM', provenance: USER_PROVENANCE },
          ic50: { value: 0, unit: 'nM', provenance: USER_PROVENANCE },
        },
      ],
    })
  }

  function renderEdit(drug: Drug) {
    const onSave = vi.fn<(input: DrugInput) => Promise<unknown>>(async () => undefined)
    render(<DrugForm drug={drug} onSave={onSave} onCancel={vi.fn()} />)
    return { onSave }
  }

  async function submitAndGetInput(onSave: {
    mock: { calls: ReadonlyArray<readonly [input: DrugInput]> }
  }): Promise<DrugInput> {
    fireEvent.submit(screen.getByTestId('drug-form'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    return onSave.mock.calls[0]?.[0] as DrugInput
  }

  it('displays and preserves an untouched negative-zero parameter with its complete provenance', async () => {
    const { onSave } = renderEdit(negZeroFixture())
    // The display keeps the existing UI representation of -0.
    expect((screen.getAllByLabelText('Value *')[0] as HTMLInputElement).value).toBe('0')
    // Unrelated edit: rename the drug; no parameter draft is touched.
    fireEvent.change(screen.getByLabelText('Name *'), {
      target: { value: 'Synthetic Negative-Zero Renamed' },
    })
    const input = await submitAndGetInput(onSave)

    // The SOURCE value is submitted, not the re-parse of "0".
    expect(Object.is(input.targets?.[0]?.kd?.value, -0)).toBe(true)
    // The complete stored provenance object survives — not restamped.
    expect(input.targets?.[0]?.kd?.provenance).toEqual(LITERATURE)
    expect(input.targets?.[0]?.kd?.provenance).toMatchObject({ type: 'literature' })
  })

  it('keeps a positive zero positive and ordinary values unchanged', async () => {
    const { onSave } = renderEdit(negZeroFixture())
    const input = await submitAndGetInput(onSave)

    expect(Object.is(input.targets?.[1]?.ic50?.value, 0)).toBe(true)
    expect(Object.is(input.targets?.[1]?.ic50?.value, -0)).toBe(false)
    expect(input.targets?.[1]?.kd?.value).toBe(12.4)
    expect(input.targets?.[1]?.kd?.provenance).toEqual(USER_PROVENANCE)
  })

  it('restamps and rewrites a negative-zero parameter the user explicitly changed', async () => {
    const { onSave } = renderEdit(negZeroFixture())
    // "0.0" is a different textual representation → an explicit change.
    const values = screen.getAllByLabelText('Value *')
    fireEvent.change(values[0] as HTMLInputElement, { target: { value: '0.0' } })
    const input = await submitAndGetInput(onSave)

    expect(Object.is(input.targets?.[0]?.kd?.value, 0)).toBe(true)
    expect(Object.is(input.targets?.[0]?.kd?.value, -0)).toBe(false)
    expect(input.targets?.[0]?.kd?.provenance).toMatchObject({ type: 'user' })
    expect(Object.keys(input.targets?.[0]?.kd?.provenance ?? {})).toEqual(['type', 'recordedAt'])
    // The untouched parameters on the other target keep theirs.
    expect(Object.is(input.targets?.[1]?.ic50?.value, 0)).toBe(true)
    expect(input.targets?.[1]?.ic50?.provenance).toEqual(USER_PROVENANCE)
  })

  it('editing one target neither restamps nor rewrites another target\'s negative zero', async () => {
    const { onSave } = renderEdit(negZeroFixture())
    const rows = screen.getAllByTestId('target-row')
    const secondRowValues = within(rows[1] as HTMLElement).getAllByLabelText('Value *')
    fireEvent.change(secondRowValues[0] as HTMLInputElement, { target: { value: '13' } })
    const input = await submitAndGetInput(onSave)

    // NZ-R's -0 and its literature provenance are untouched by the edit.
    expect(Object.is(input.targets?.[0]?.kd?.value, -0)).toBe(true)
    expect(input.targets?.[0]?.kd?.provenance).toEqual(LITERATURE)
    // The actually changed parameter follows the changed-value rules.
    expect(input.targets?.[1]?.kd?.value).toBe(13)
    expect(input.targets?.[1]?.kd?.provenance).toMatchObject({ type: 'user' })
    expect(Object.keys(input.targets?.[1]?.kd?.provenance ?? {})).toEqual(['type', 'recordedAt'])
    expect(Object.is(input.targets?.[1]?.ic50?.value, 0)).toBe(true)
  })
})

describe('DrugForm — save outcomes: conflict recovery (phase 20, audit GAP-4)', () => {
  const DRAFT_NAME = 'My Draft Rename'

  function conflictSaver() {
    return vi.fn<(input: DrugInput, expectedRevision?: number) => Promise<unknown>>(
      async () => ({ ok: false, conflict: true, message: 'record changed elsewhere' }),
    )
  }

  async function submitEdit(onSave: ReturnType<typeof conflictSaver>): Promise<void> {
    render(<DrugForm drug={syntheticDrug()} onSave={onSave} onCancel={vi.fn()} />)
    fireEvent.change(screen.getByTestId('drug-name'), { target: { value: DRAFT_NAME } })
    fireEvent.click(screen.getByTestId('save-drug'))
    await screen.findByTestId('save-conflict')
  }

  it('submits the mount-captured revision token with the edit', async () => {
    const onSave = vi.fn<(input: DrugInput, expectedRevision?: number) => Promise<unknown>>(
      async () => ({ ok: true }),
    )
    render(
      <DrugForm drug={{ ...syntheticDrug(), revision: 42 }} onSave={onSave} onCancel={vi.fn()} />,
    )
    fireEvent.click(screen.getByTestId('save-drug'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    expect(onSave.mock.calls[0]?.[0]).toMatchObject({ identifiers: { name: 'Fixture Compound A' } })
    // The token is the drug's revision as of mount — the state the draft
    // was based on, not a value read back at submit time.
    expect(onSave.mock.calls[0]?.[1]).toBe(42)
  })

  it('create mode submits no token (there is no stored state to be stale against)', async () => {
    const onSave = vi.fn<(input: DrugInput, expectedRevision?: number) => Promise<unknown>>(
      async () => ({ ok: true }),
    )
    render(<DrugForm onSave={onSave} onCancel={vi.fn()} />)
    fireEvent.change(screen.getByTestId('drug-name'), { target: { value: 'New Probe' } })
    fireEvent.click(screen.getByTestId('save-drug'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(1))
    expect(onSave.mock.calls[0]?.[1]).toBeUndefined()
  })

  it('a conflict keeps the form open with the draft intact, names the conflict, and offers recovery', async () => {
    const onSave = conflictSaver()
    await submitEdit(onSave)

    // The alert names the conflict distinctly from an ordinary failure…
    expect(screen.getByTestId('save-conflict')).toHaveTextContent('Record changed elsewhere')
    expect(screen.queryByTestId('save-failed')).not.toBeInTheDocument()
    // …the edit session is still open with the user's draft untouched…
    expect(screen.getByTestId('drug-form')).toBeInTheDocument()
    expect(screen.queryByTestId('drug-detail')).not.toBeInTheDocument()
    expect((screen.getByTestId('drug-name') as HTMLInputElement).value).toBe(DRAFT_NAME)
    // …and both recovery paths are offered: review the latest record
    // without losing the draft, or reload (explicitly labeled as
    // discarding it).
    expect(screen.getByTestId('conflict-open-latest')).toBeInTheDocument()
    expect(screen.getByTestId('conflict-reload')).toHaveTextContent(/discards this draft/i)
    // Exactly one save attempt: the form never auto-retries the stale
    // full-snapshot write.
    expect(onSave.mock.calls).toHaveLength(1)
    expect(screen.getByTestId('save-drug')).not.toBeDisabled()
  })

  it('dismissing the conflict clears only the alert — the draft survives', async () => {
    const onSave = conflictSaver()
    await submitEdit(onSave)

    fireEvent.click(screen.getByTestId('save-failure-dismiss'))
    expect(screen.queryByTestId('save-conflict')).not.toBeInTheDocument()
    expect(screen.getByTestId('drug-form')).toBeInTheDocument()
    expect((screen.getByTestId('drug-name') as HTMLInputElement).value).toBe(DRAFT_NAME)
    // The mount-time token is unchanged too: re-saving the same stale
    // draft keeps conflicting until the user reloads the record.
    fireEvent.click(screen.getByTestId('save-drug'))
    await vi.waitFor(() => expect(onSave.mock.calls).toHaveLength(2))
    expect(onSave.mock.calls[1]?.[1]).toBe(onSave.mock.calls[0]?.[1])
  })

  it('an ordinary failure surfaces as save-failed without conflict recovery actions', async () => {
    const onSave = vi.fn<(input: DrugInput, expectedRevision?: number) => Promise<unknown>>(
      async () => ({ ok: false, conflict: false, message: 'storage unavailable' }),
    )
    render(
      <DrugForm drug={{ ...syntheticDrug(), revision: 3 }} onSave={onSave} onCancel={vi.fn()} />,
    )
    fireEvent.click(screen.getByTestId('save-drug'))
    const failure = await screen.findByTestId('save-failed')
    expect(failure).toHaveTextContent('Save failed')
    expect(failure).toHaveTextContent('storage unavailable')
    expect(screen.queryByTestId('save-conflict')).not.toBeInTheDocument()
    expect(screen.queryByTestId('conflict-open-latest')).not.toBeInTheDocument()
    // The draft and the form stay put for a retry.
    expect((screen.getByTestId('drug-name') as HTMLInputElement).value).toBe('Fixture Compound A')
    expect(screen.getByTestId('drug-form')).toBeInTheDocument()
  })

  it('drops a duplicate submit while a save is in flight', async () => {
    let release: ((value: unknown) => void) | undefined
    const onSave = vi.fn<(input: DrugInput, expectedRevision?: number) => Promise<unknown>>(
      () =>
        new Promise<unknown>((resolve) => {
          release = resolve
        }),
    )
    render(<DrugForm drug={syntheticDrug()} onSave={onSave} onCancel={vi.fn()} />)
    const saveButton = screen.getByTestId('save-drug')

    fireEvent.click(saveButton)
    // While the first save is pending the button is disabled and a second
    // activation is dropped — never two saves from one draft.
    await vi.waitFor(() => expect(saveButton).toBeDisabled())
    fireEvent.click(saveButton)
    expect(onSave.mock.calls).toHaveLength(1)

    release?.({ ok: true })
    await vi.waitFor(() => expect(saveButton).not.toBeDisabled())
    expect(onSave.mock.calls).toHaveLength(1)
  })
})

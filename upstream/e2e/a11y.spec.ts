// Named import — the form @axe-core/playwright documents. Its single
// shared .d.ts has no `"type": "module"`, so under `module: nodenext` a
// default import resolves to the module namespace (unconstructable) even
// though the runtime ESM build does export a default.
import { AxeBuilder } from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import { mockChEMBL } from './sourceMocks.js'

/**
 * Automated accessibility scans (phase 6).
 *
 * Every stable, user-reachable state listed in the testing documentation is
 * scanned with axe-core under the WCAG 2.x A/AA rule tags. The scans run
 * against the real application in a real browser: no rules are disabled and
 * no violations are suppressed — a violation fails this spec and has to be
 * fixed in the application, not silenced here.
 *
 * Every value used here is synthetic test data — no real pharmacological
 * parameter is ever introduced to make a test convenient.
 */

const WCAG_TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']

/** Fill a minimal, explicit test scenario; the production editor starts blank. */
async function fillMinimalScenario(page: Page, withInfusion = false): Promise<void> {
  for (const [testId, value] of [
    ['central-volume-value', '10'],
    ['peripheral-volume-value', '20'],
    ['clearance-value', '2'],
    ['q-value', '3'],
    ['initial-central-value', '100'],
    ['initial-peripheral-value', '0'],
    ['start-time-value', '0'],
    ['end-time-value', '24'],
    ['output-interval-value', '0.25'],
  ] as const) {
    await page.getByTestId(testId).fill(value)
  }
  if (withInfusion) {
    await page.getByTestId('add-infusion').click()
    await page.getByTestId('infusion-1-start').fill('2')
    await page.getByTestId('infusion-1-stop').fill('6')
    await page.getByTestId('infusion-1-rate').fill('10')
  }
}

interface Violation {
  readonly id: string
  readonly impact: string
  readonly help: string
  readonly nodes: readonly string[]
}

/**
 * Wait for the transitions that are actually running on the page to finish.
 *
 * Several controls fade their colours (`transition-colors`, 150 ms) — the
 * curve-scale chips even swap checked state when the model changes, because
 * each model has its own default x-axis scale. Sampling axe during that
 * window measures an interpolated colour pair whose contrast can fall below
 * AA although both end colours pass, so the scan would report a violation
 * that does not exist in the settled UI. This waits on animation state
 * rather than on wall-clock time: if nothing is running it returns at once.
 */
async function settleTransitions(page: Page): Promise<void> {
  await page.evaluate(async () => {
    const running = document.getAnimations().filter((animation) => animation instanceof CSSTransition)
    await Promise.all(running.map((animation) => animation.finished.catch(() => undefined)))
  })
}

/** Run axe over the current page and fail with a readable violation list. */
async function scan(page: Page, state: string): Promise<void> {
  await settleTransitions(page)
  const results = await new AxeBuilder({ page }).withTags(WCAG_TAGS).analyze()
  const violations: Violation[] = results.violations.map((violation) => ({
    id: violation.id,
    impact: violation.impact ?? 'unknown',
    help: violation.help,
    nodes: violation.nodes.slice(0, 3).map((node) => node.target.join(' ')),
  }))
  expect(violations, `axe violations on ${state}`).toEqual([])
}

/** Create one synthetic record through the real form (library → detail). */
async function createSyntheticRecord(page: Page): Promise<void> {
  await page.goto('/library')
  await page.getByTestId('new-drug').click()
  await page.getByTestId('drug-name').fill('Synthetic A11y Probe')
  await page.locator('#drug-tags').fill('synthetic-fixture')
  await page.getByTestId('add-target').click()
  await page.locator('#target-name-1').fill('A11Y-R1')
  await page.getByTestId('add-param').click()
  await page.locator('#param-kind-1-0').selectOption('kd')
  await page.locator('#param-value-1-0').fill('6.3')
  await page.locator('#param-unit-1-0').selectOption('nM')
  await page.getByTestId('save-drug').click()
  await expect(page.getByTestId('drug-detail')).toBeVisible()
}

test('a11y: the drug library and the create form pass the axe scan', async ({ page }) => {
  await page.goto('/library')
  await expect(page.getByTestId('library-count')).toBeVisible()
  await scan(page, 'drug library')

  await page.goto('/library/new')
  await expect(page.getByTestId('drug-form')).toBeVisible()
  await scan(page, 'create drug form')
})

test('a11y: the detail view and the edit form pass the axe scan', async ({ page }) => {
  await createSyntheticRecord(page)
  await scan(page, 'drug detail')

  await page.getByTestId('edit-drug').click()
  await expect(page.getByTestId('drug-form')).toBeVisible()
  await scan(page, 'edit drug form')
})

test('a11y: the imported source-data detail view and the library indicator pass the axe scan', async ({
  page,
}) => {
  await mockChEMBL(page)

  // Store a compound identity record, then import it into the library.
  await page.goto('/data-sources')
  await page.getByTestId('source-select').selectOption('chembl')
  await page.getByTestId('scope-targets').click()
  await page.getByTestId('query-input').fill('synthetic target')
  await page.getByTestId('search-button').click()
  await page.getByTestId('target-select-CHEMBL99991001').click()
  await page.getByTestId('fetch-observations-button').click()
  await expect(page.getByTestId('observation-row').first()).toBeVisible()
  await page.getByTestId('observation-select-chembl:99000001').check()
  await page.getByTestId('confirm-import-button').click()
  await expect(page.getByTestId('import-report')).toContainText('1 new measurement record')

  // The stored panel's import controls are a scanned state too.
  await scan(page, 'data sources (stored compound with import controls)')

  await page.getByTestId('add-to-library-chembl:CHEMBL99990001').click()
  await expect(page.getByTestId('apply-notice')).toContainText('complete ChEMBL source record')

  // The library list with its source-origin indicator.
  await page.goto('/library')
  await expect(page.getByTestId('list-source-origin')).toBeVisible()
  await scan(page, 'drug library (with imported source data)')

  // The detail page with every imported-source section rendered.
  await page.getByRole('link', { name: 'SYNTHETIC FIXTURE COMPOUND' }).click()
  await expect(page.getByTestId('drug-source-data')).toBeVisible()
  await expect(page.getByTestId('source-observations')).toBeVisible()
  await scan(page, 'drug detail (imported source data)')
})

test('a11y: the calculator passes the axe scan with input, PK mode and result states', async ({
  page,
}) => {
  await page.goto('/calculator')
  await expect(page.getByTestId('calculator-view')).toBeVisible()
  await scan(page, 'calculator (initial)')

  // PK parameterization with the half-life mode selected.
  await page.locator('#model-select').selectOption('pk.first-order-one-compartment')
  await expect(page.getByTestId('pk-mode-toggle')).toBeVisible()
  await scan(page, 'calculator (PK half-life mode)')

  // A completed calculation: result panel, inputs used, assumptions.
  await page.locator('#calc-c0-value').fill('100')
  await page.locator('#calc-c0-unit').selectOption('nM')
  await page.locator('#calc-time-value').fill('8')
  await page.locator('#calc-time-unit').selectOption('h')
  await page.locator('#calc-halfLife-value').fill('8')
  await page.locator('#calc-halfLife-unit').selectOption('h')
  await page.getByTestId('calculate-btn').click()
  await expect(page.getByTestId('result-panel')).toBeVisible()
  await scan(page, 'calculator (with result)')
})

test('a11y: the data sources page passes the axe scan in idle, results and apply states', async ({
  page,
}) => {
  // Idle first, WITHOUT any route: the page must render its honest empty
  // state with no network at all (nothing is fetched on load).
  await page.goto('/data-sources')
  await expect(page.getByTestId('data-sources-view')).toBeVisible()
  await expect(page.getByTestId('stored-status')).toContainText('0 compound identity records')
  await scan(page, 'data sources (idle, nothing fetched)')

  // The populated states are scanned against the mocked ChEMBL payloads.
  await mockChEMBL(page)
  await page.getByTestId('source-select').selectOption('chembl')
  await page.getByTestId('scope-targets').click()
  await page.getByTestId('query-input').fill('synthetic target')
  await page.getByTestId('search-button').click()
  await expect(page.getByTestId('target-result')).toBeVisible()
  await page.getByTestId('target-select-CHEMBL99991001').click()
  await page.getByTestId('fetch-observations-button').click()
  await expect(page.getByTestId('observation-row').first()).toBeVisible()
  await scan(page, 'data sources (target results + measurements)')

  // Import one record, then scan the stored panel and the apply form.
  await page.getByTestId('observation-select-chembl:99000001').check()
  await page.getByTestId('confirm-import-button').click()
  await expect(page.getByTestId('import-report')).toBeVisible()
  await scan(page, 'data sources (import report)')

  await page.getByTestId('apply-to-parameter-chembl:99000001').click()
  await expect(page.getByTestId('apply-card')).toBeVisible()
  await scan(page, 'data sources (apply card)')
})

test('a11y: import mapping, import preview and the export view pass the axe scan', async ({
  page,
}) => {
  await page.goto('/import-export')
  await expect(page.getByTestId('library-record-count')).toBeVisible()
  await scan(page, 'import / export (empty import state)')

  // CSV column mapping: every destination select is visible and unmapped.
  const csv = 'compound,target_name,Kd/Ki,units\r\nSynthetic CSV Probe,A11Y-T,4.2,nM\r\n'
  await page
    .getByTestId('csv-file-input')
    .setInputFiles({
      name: 'synthetic-a11y.csv',
      mimeType: 'text/csv',
      buffer: Buffer.from(csv, 'utf8'),
    })
  await expect(page.getByTestId('csv-mapping')).toBeVisible()
  await scan(page, 'import (CSV column mapping)')

  // NPSL preview with the confirmation controls.
  const npsl = Buffer.from(
    JSON.stringify({
      formatVersion: '1.0.0',
      schemaVersion: '1.0.0',
      libraryMetadata: {
        id: 'a11y-library',
        name: 'Synthetic A11y Library',
        createdAt: '2026-01-01T00:00:00.000Z',
        updatedAt: '2026-01-01T00:00:00.000Z',
        dataStatus: 'example',
      },
      drugs: [
        {
          id: 'a11y-drug-1',
          origin: 'user',
          identifiers: { name: 'Synthetic A11y Import', synonyms: [] },
          tags: ['synthetic-fixture'],
          targets: [],
          pharmacokinetics: {},
          createdAt: '2026-01-01T00:00:00.000Z',
          updatedAt: '2026-01-01T00:00:00.000Z',
        },
      ],
    }),
    'utf8',
  )
  await page
    .getByTestId('npsl-file-input')
    .setInputFiles({
      name: 'synthetic-a11y.npsl',
      mimeType: 'application/json',
      buffer: npsl,
    })
  await expect(page.getByTestId('import-preview')).toBeVisible()
  await scan(page, 'import (preview and confirmation)')

  // Replace acknowledgement state — the destructive gate itself.
  await page.getByTestId('import-mode').selectOption('replace')
  await expect(page.getByTestId('replace-warning')).toBeVisible()
  await scan(page, 'import (replace acknowledgement)')

  // Export view.
  await page.getByTestId('tab-export').click()
  await expect(page.getByTestId('export-npsl')).toBeVisible()
  await scan(page, 'export view')
})

test('a11y: the experimental dataset import, detail and destructive states pass the axe scan', async ({
  page,
}) => {
  test.setTimeout(180_000)
  await page.goto('/experiments')
  await expect(
    page.getByRole('heading', { level: 1, name: 'Experimental Datasets' }),
  ).toBeVisible()
  await expect(page.getByTestId('datasets-empty')).toBeVisible()
  await scan(page, 'experimental datasets (empty)')

  // Explicit mapping preview.
  await page.getByTestId('csv-dataset-file').setInputFiles({
    name: 'synthetic-a11y-47a.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('time,conc\n0,0\n0,0\n2,1.5\n', 'utf8'),
  })
  await expect(page.getByTestId('csv-dataset-mapping')).toBeVisible()
  await scan(page, 'experimental datasets (CSV mapping)')

  await page.getByTestId('csv-dataset-name').fill('Synthetic A11y Dataset')
  await page.getByTestId('csv-dataset-time-column').selectOption('0')
  await page.getByTestId('csv-dataset-time-unit').selectOption('h')
  await page.getByTestId('csv-dataset-concentration-column').selectOption('1')
  await page.getByTestId('csv-dataset-concentration-unit').selectOption('mg/L')
  await page.getByTestId('csv-dataset-preview').click()
  await expect(page.getByTestId('csv-dataset-preview-result')).toBeVisible()
  await scan(page, 'experimental datasets (validated import preview)')

  await page.getByTestId('csv-dataset-confirm').click()
  await expect(
    page.getByRole('heading', { level: 2, name: 'Synthetic A11y Dataset' }),
  ).toBeVisible()
  await expect(page.getByTestId('experimental-dataset-chart').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'experimental datasets (saved detail, chart and table)')

  // Phase 47C: the fitted state adds the residual plot and the objective
  // profile beside the fit results, so it is scanned in place.
  await page.getByTestId('dataset-fit').click()
  await expect(page.getByTestId('fit-results')).toBeVisible()
  await expect(page.getByTestId('fit-residual-chart').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByTestId('fit-profile-chart').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'experimental datasets (fit results, residual plot and objective profile)')

  // Residual structure: both candidates, two views each. This three-row dataset
  // reports the spread screen as unavailable, which is itself a rendered state.
  await expect(page.getByTestId('residual-structure')).toBeVisible()
  await expect(page.getByTestId('residual-structure-m1')).toBeVisible()
  await expect(page.getByTestId('residual-fitted-chart-m0').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByTestId('residual-fitted-chart-m1').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'experimental datasets (residual structure for both models)')

  // Phase 47C model comparison: the declared-assumption state is scanned with
  // the criterion block on screen. This three-row dataset is too small for the
  // criterion, which is itself a reported state, not a rendering failure.
  await expect(page.getByTestId('fit-model-comparison')).toBeVisible()
  await page.getByTestId('comparison-assumption').check()
  await expect(page.getByTestId('comparison-table')).not.toContainText('NaN')
  await scan(page, 'experimental datasets (model comparison with declared assumption)')

  // The alternative error model has its own declaration and its own table.
  // Its criteria may be unavailable for this small sample; that is a rendered
  // state and must be accessible too.
  await page.getByTestId('proportional-assumption').check()
  await expect(page.getByTestId('proportional-table')).toBeVisible()
  await expect(page.getByTestId('proportional-table')).not.toContainText('NaN')
  await scan(page, 'experimental datasets (proportional-variance comparison)')

  // The NCA card is present without a fit and must be accessible.
  await expect(page.getByTestId('nca-card')).toBeVisible()
  await scan(page, 'experimental datasets (noncompartmental analysis)')

  // Phase 50C: a repeated regimen with a selected, confirmed interval renders
  // the AUCτ block and the steady-state parameter table. Both states (offered
  // and refused) are scanned, because each carries its own explanations.
  await page.getByTestId('csv-dataset-file').setInputFiles({
    name: 'synthetic-a11y-50c.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from(
      'time,concentration\n0,100\n2,90\n4,80\n6,70\n8,60\n10,50\n12,40\n',
      'utf8',
    ),
  })
  await expect(page.getByTestId('csv-dataset-mapping')).toBeVisible()
  await page.getByTestId('csv-dataset-name').fill('Synthetic A11y Steady State')
  await page.getByTestId('csv-dataset-time-column').selectOption('0')
  await page.getByTestId('csv-dataset-time-unit').selectOption('h')
  await page.getByTestId('csv-dataset-concentration-column').selectOption('1')
  await page.getByTestId('csv-dataset-concentration-unit').selectOption('mg/L')
  await page.getByTestId('csv-dataset-preview').click()
  await page.getByTestId('csv-dataset-confirm').click()
  await expect(
    page.getByRole('heading', { level: 2, name: 'Synthetic A11y Steady State' }),
  ).toBeVisible()

  await page.getByTestId('administration-edit').click()
  await page.getByTestId('administration-route').selectOption('iv-bolus')
  await page.getByTestId('administration-regimen').selectOption('repeated-dose-steady-state')
  await page.getByTestId('administration-time-reference').selectOption('dose-time')
  await page.getByTestId('administration-dose').fill('84')
  await page.getByTestId('administration-dose-basis').selectOption('per-administration')
  await page.getByTestId('administration-interval').fill('12')
  await page.getByTestId('administration-save').click()

  await expect(page.getByTestId('repeated-dose-nca')).toBeVisible()
  await scan(page, 'experimental datasets (repeated dosing, no interval selected)')

  await page.getByTestId('repeated-interval-start').selectOption('0')
  await page.getByTestId('repeated-interval-end').selectOption('12')
  await page.getByTestId('interval-aligned').check()
  await expect(page.getByTestId('steady-state-cl-status')).toContainText('available')
  await scan(page, 'experimental datasets (steady-state parameters)')

  // Back to the first dataset for the rename/delete scans.
  await page
    .getByRole('list', { name: 'Saved experimental datasets' })
    .getByRole('button', { name: /Synthetic A11y Dataset/ })
    .click()
  await expect(
    page.getByRole('heading', { level: 2, name: 'Synthetic A11y Dataset' }),
  ).toBeVisible()

  await page.getByTestId('dataset-rename').click()
  await expect(page.getByTestId('dataset-rename-name')).toBeVisible()
  await scan(page, 'experimental datasets (rename form)')
  await page.getByTestId('dataset-rename').click()

  await page.getByTestId('dataset-delete').click()
  await expect(page.getByTestId('dataset-delete-confirm')).toBeDisabled()
  await scan(page, 'experimental datasets (delete confirmation)')
  await page.getByTestId('dataset-delete-ack').check()
  await expect(page.getByTestId('dataset-delete-confirm')).toBeEnabled()
  await scan(page, 'experimental datasets (delete acknowledged)')
})

test('a11y: the recovery backup states pass the axe scan', async ({ page }) => {
  await page.goto('/import-export')
  await expect(page.getByTestId('library-record-count')).toBeVisible()

  // Initial recovery state on an empty library.
  await page.getByTestId('tab-recovery').click()
  await expect(page.getByTestId('recovery-export')).toBeVisible()
  await scan(page, 'recovery (initial, empty library)')

  // Rejected archive — the structured refusal state.
  await page.getByTestId('recovery-restore-file').setInputFiles({
    name: 'broken.npsb',
    mimeType: 'application/json',
    buffer: Buffer.from('{"formatId": "npsb",', 'utf8'),
  })
  await expect(page.getByTestId('recovery-rejected')).toBeVisible()
  await scan(page, 'recovery (rejected archive)')

  // Import one synthetic record so the preview counts are non-empty.
  await page.getByTestId('tab-import').click()
  const npsl = Buffer.from(
    JSON.stringify({
      formatVersion: '1.0.0',
      schemaVersion: '1.0.0',
      libraryMetadata: {
        id: 'a11y-library',
        name: 'Synthetic A11y Library',
        createdAt: '2026-01-01T00:00:00.000Z',
        updatedAt: '2026-01-01T00:00:00.000Z',
        dataStatus: 'example',
      },
      drugs: [
        {
          id: 'a11y-recovery-1',
          origin: 'user',
          identifiers: { name: 'Synthetic A11y Recovery', synonyms: [] },
          tags: ['synthetic-fixture'],
          targets: [],
          pharmacokinetics: {},
          createdAt: '2026-01-01T00:00:00.000Z',
          updatedAt: '2026-01-01T00:00:00.000Z',
        },
      ],
    }),
    'utf8',
  )
  await page
    .getByTestId('npsl-file-input')
    .setInputFiles({
      name: 'synthetic-a11y-recovery.npsl',
      mimeType: 'application/json',
      buffer: npsl,
    })
  await expect(page.getByTestId('import-preview')).toBeVisible()
  await page.getByTestId('confirm-import').click()
  await expect(page.getByTestId('import-report')).toContainText('Import complete (merge)')

  // Preview + explicit acknowledgement — the destructive gate itself.
  await page.getByTestId('tab-recovery').click()
  const downloadPromise = page.waitForEvent('download')
  await page.getByTestId('recovery-export').click()
  const download = await downloadPromise
  const archivePath = await download.path()
  if (archivePath === null) {
    throw new Error('recovery export produced no file path')
  }
  await page.getByTestId('recovery-restore-file').setInputFiles(archivePath)
  await expect(page.getByTestId('recovery-preview')).toBeVisible()
  await page.getByTestId('recovery-acknowledge').check()
  await expect(page.getByTestId('recovery-restore-confirm')).toBeEnabled()
  await scan(page, 'recovery (preview and acknowledgement)')

  // Committed restore outcome — the success report state.
  await page.getByTestId('recovery-restore-confirm').click()
  await expect(page.getByTestId('recovery-restore-report')).toContainText('Restore complete')
  await scan(page, 'recovery (restore outcome report)')
})

test('a11y: the settings page passes the axe scan in its default and confirm states', async ({ page }) => {
  await page.goto('/settings')
  await expect(page.getByTestId('settings-view')).toBeVisible()
  await scan(page, 'settings (defaults)')

  // The reset acknowledgement step is a stable, user-reachable state.
  await page.getByTestId('settings-reset').click()
  await expect(page.getByTestId('settings-reset-confirm')).toBeVisible()
  await scan(page, 'settings (reset confirmation)')
})

test('a11y: the simulation scenario editor passes the axe scans', async ({ page }) => {
  await page.goto('/simulation')
  await expect(page.getByRole('heading', { level: 1, name: 'Simulation' })).toBeVisible()
  // Initial editor is blank and does not display a numerical example warning.
  await expect(page.getByTestId('synthetic-scenario-notice')).toHaveCount(0)
  await expect(page.getByTestId('central-volume-value')).toHaveValue('')
  await scan(page, 'simulation editor (initial, blank)')

  // Validation errors: a blank required field blocks the run.
  await page.getByTestId('run-simulation').click()
  await expect(page.getByTestId('form-errors')).toBeVisible()
  await scan(page, 'simulation editor (form validation errors)')
  await page.getByTestId('clear-scenario').click()

  // Event editing: an added bolus row with blank values.
  await page.getByTestId('add-bolus').click()
  await scan(page, 'simulation editor (added event row)')
  await page.getByTestId('remove-event-1').click()

  // Successful simulation with charts, event table and diagnostics.
  await fillMinimalScenario(page, true)
  await page.getByTestId('run-simulation').click()
  await expect(page.getByTestId('simulation-chart-concentration').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'simulation editor (result: charts, events, diagnostics)')

  // Engine error state.
  await page.getByTestId('central-volume-value').fill('0')
  await page.getByTestId('run-simulation').click()
  await expect(page.getByTestId('simulation-errors')).toBeVisible()
  await scan(page, 'simulation editor (engine error)')
  await page.getByTestId('clear-scenario').click()

  // Infusion-rate chart unavailable: a valid scenario with no infusion.
  await fillMinimalScenario(page)
  await page.getByTestId('run-simulation').click()
  await expect(page.getByTestId('simulation-chart-concentration').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await expect(page.getByTestId('view-tab-infusion-rate')).toBeDisabled()
  await expect(page.getByTestId('view-availability-note')).toBeVisible()
  await scan(page, 'simulation editor (infusion-rate view unavailable)')
})

test('a11y: each simulation chart view passes the axe scan', async ({ page }) => {
  await page.goto('/simulation')
  await fillMinimalScenario(page, true)
  await page.getByTestId('run-simulation').click()
  await expect(page.getByTestId('simulation-chart-concentration').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'simulation result (concentration view)')

  await page.getByTestId('view-tab-amount').click()
  await expect(page.getByTestId('simulation-chart-amount').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'simulation result (amount view)')

  await page.getByTestId('view-tab-infusion-rate').click()
  await expect(page.getByTestId('simulation-chart-infusion-rate').locator('.js-plotly-plot')).toBeVisible({
    timeout: 30_000,
  })
  await scan(page, 'simulation result (infusion-rate view)')
})

test('a11y: the saved-scenario library passes the axe scans', async ({ page }) => {
  await page.goto('/simulation')
  await expect(page.getByTestId('scenarios-empty')).toBeVisible()
  await scan(page, 'saved scenarios (empty)')

  // Named validation error on the save field.
  await page.getByTestId('scenario-name-input').fill('   ')
  await page.getByTestId('scenario-save').click()
  await expect(page.getByTestId('scenario-name-input')).toHaveAttribute('aria-invalid', 'true')
  await scan(page, 'saved scenarios (name validation error)')

  // A populated list with rename and delete controls.
  await page.getByTestId('scenario-name-input').fill('Synthetic example copy')
  await page.getByTestId('scenario-save').click()
  await expect(page.getByTestId('scenario-list')).toContainText('Synthetic example copy')
  await scan(page, 'saved scenarios (populated list)')

  // Destructive confirmation.
  await page.getByTestId('scenario-list').getByRole('button', { name: /^Delete “Synthetic example copy”$/ }).click()
  await expect(page.locator('[data-testid^="delete-confirm-panel-"]')).toBeVisible()
  await scan(page, 'saved scenarios (delete confirmation)')
  await page.locator('[data-testid^="delete-cancel-"]').click()

  // Unsaved-changes guard.
  await page.getByTestId('clearance-value').fill('6')
  await page.getByTestId('scenario-list').getByRole('button', { name: /^Load “Synthetic example copy”$/ }).click()
  await expect(page.getByTestId('scenario-load-confirm')).toBeVisible()
  await scan(page, 'saved scenarios (unsaved-changes guard)')
})

test('a11y: a below-limit dataset passes the axe scan in its refused-NCA state', async ({ page }) => {
  test.setTimeout(120_000)
  await page.goto('/experiments')
  await expect(page.getByTestId('datasets-empty')).toBeVisible()

  await page.getByTestId('csv-dataset-file').setInputFiles({
    name: 'synthetic-a11y-blq.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('time,conc,lloq\n0,5,0.1\n1,<0.1,0.1\n2,BLQ,0.1\n', 'utf8'),
  })
  await expect(page.getByTestId('csv-dataset-mapping')).toBeVisible()
  await page.getByTestId('csv-dataset-name').fill('Synthetic A11y BLQ')
  await page.getByTestId('csv-dataset-time-column').selectOption('0')
  await page.getByTestId('csv-dataset-time-unit').selectOption('h')
  await page.getByTestId('csv-dataset-concentration-column').selectOption('1')
  await page.getByTestId('csv-dataset-concentration-unit').selectOption('mg/L')
  await page.getByTestId('csv-dataset-lloq-column').selectOption('2')
  await page.getByTestId('csv-dataset-allow-censored').check()
  await scan(page, 'experimental datasets (below-limit mapping)')
  await page.getByTestId('csv-dataset-preview').click()
  await expect(page.getByTestId('csv-dataset-preview-result')).toBeVisible()
  await scan(page, 'experimental datasets (below-limit import preview)')

  await page.getByTestId('csv-dataset-confirm').click()
  await expect(page.getByRole('heading', { level: 2, name: 'Synthetic A11y BLQ' })).toBeVisible()
  // NCA is refused and the below-limit rows render distinctly in the table.
  await expect(page.getByTestId('nca-error')).toBeVisible()
  await expect(page.locator('[data-testid="dataset-measurement-row"]')).toHaveCount(3)
  await scan(page, 'experimental datasets (below-limit detail, refused NCA)')
})

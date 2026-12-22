/**
 * Schema migration demo (ADR-14): a database written by an older build
 * is upgraded in place — scientific data survives byte-for-byte, unknown
 * (future) fields are never destroyed, only bookkeeping is backfilled,
 * and the newer indexes/tables become usable. Three chains are covered:
 *
 * - v1 → v2 → v3 → v4 (the historical path): bookkeeping backfill runs,
 *   then the additive v3 schema adds the source-data tables and the
 *   additive v4 schema adds the phase-20 `revisions` table;
 * - v2 → v3 → v4 (what an existing install actually performs): drugs and
 *   meta are untouched, the new `compounds`/`observations` tables open
 *   empty, and startup never seeds them;
 * - v4 specifically: opening a pre-v4 database invents no revision rows
 *   (every existing record simply reads as revision 0 until its first
 *   edit) and never rewrites a drug row.
 *
 * fake-indexeddb provides the storage; the legacy databases are declared
 * here exactly as the old builds declared them (a second version() in
 * this file would not exercise Dexie's real upgrade path).
 */
import 'fake-indexeddb/auto'
import Dexie, { type EntityTable } from 'dexie'
import { describe, expect, it } from 'vitest'
import { FIXTURE_NOTE, FIXTURE_TIMESTAMP, syntheticDrug } from '../../tests/fixtures'
import { fromRecord, toRecord } from '../mappers/records'
import { SandboxDatabase } from './database'

let sequence = 0
function freshName(): string {
  sequence += 1
  return `migration-test-${Date.now()}-${sequence}`
}

/** The v1 build's schema, declared verbatim for the upgrade test. */
class LegacyDatabaseV1 extends Dexie {
  drugs!: EntityTable<Record<string, unknown>, 'id'>
  meta!: EntityTable<Record<string, unknown>, 'id'>

  constructor(name: string) {
    super(name)
    this.version(1).stores({ drugs: 'id', meta: 'id' })
  }
}

/** The immediately previous build's schema, declared verbatim. */
class LegacyDatabaseV2 extends Dexie {
  drugs!: EntityTable<Record<string, unknown>, 'id'>
  meta!: EntityTable<Record<string, unknown>, 'id'>

  constructor(name: string) {
    super(name)
    this.version(1).stores({ drugs: 'id', meta: 'id' })
    this.version(2).stores({ drugs: 'id, origin, updatedAt', meta: 'id' })
  }
}

/** The v3 build's schema (source-data tables, no revisions), verbatim. */
class LegacyDatabaseV3 extends Dexie {
  drugs!: EntityTable<Record<string, unknown>, 'id'>
  meta!: EntityTable<Record<string, unknown>, 'id'>
  compounds!: EntityTable<Record<string, unknown>, 'id'>

  constructor(name: string) {
    super(name)
    this.version(1).stores({ drugs: 'id', meta: 'id' })
    this.version(2).stores({ drugs: 'id, origin, updatedAt', meta: 'id' })
    this.version(3).stores({
      drugs: 'id, origin, updatedAt',
      meta: 'id',
      compounds: 'id',
      observations: 'id, compoundId',
    })
  }
}

/** The phase-45 build's schema: revisions and scenarios, no datasets. */
class LegacyDatabaseV5 extends Dexie {
  drugs!: EntityTable<Record<string, unknown>, 'id'>
  meta!: EntityTable<Record<string, unknown>, 'id'>
  scenarios!: EntityTable<Record<string, unknown>, 'id'>

  constructor(name: string) {
    super(name)
    this.version(1).stores({ drugs: 'id', meta: 'id' })
    this.version(2).stores({ drugs: 'id, origin, updatedAt', meta: 'id' })
    this.version(3).stores({
      drugs: 'id, origin, updatedAt',
      meta: 'id',
      compounds: 'id',
      observations: 'id, compoundId',
    })
    this.version(4).stores({
      drugs: 'id, origin, updatedAt',
      meta: 'id',
      compounds: 'id',
      observations: 'id, compoundId',
      revisions: 'id',
    })
    this.version(5).stores({
      drugs: 'id, origin, updatedAt',
      meta: 'id',
      compounds: 'id',
      observations: 'id, compoundId',
      revisions: 'id',
      scenarios: 'id, updatedAt',
    })
  }
}

describe('SandboxDatabase — fresh database', () => {
  it('opens empty at the current schema version, with empty source tables', async () => {
    const db = new SandboxDatabase(freshName())
    try {
      expect(db.verno).toBe(6)
      expect(await db.drugs.count()).toBe(0)
      expect(await db.meta.count()).toBe(0)
      // The on-demand source tables exist but are never seeded at startup.
      expect(await db.compounds.count()).toBe(0)
      expect(await db.observations.count()).toBe(0)
      // Phase 20: the revisions table is equally empty on a fresh run —
      // tokens only ever come from writes through the repository.
      expect(await db.revisions.count()).toBe(0)
      // Phase 45: the saved-scenario table is additive and opens empty too.
      expect(await db.scenarios.count()).toBe(0)
      // Phase 47A: imported datasets are user-created only, never seeded.
      expect(await db.experimentDatasets.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })
})

describe('SandboxDatabase — v1 → v2 → v3 → v4 migration', () => {
  it('backfills bookkeeping only; scientific and unknown fields survive verbatim', async () => {
    const name = freshName()

    // 1. Write a v1-era database the way the old build did: no
    //    persistenceVersion, one record without timestamps, one record with
    //    a future field the current build does not know.
    const legacy = new LegacyDatabaseV1(name)
    const legacyDrug: Record<string, unknown> = { ...toRecord(syntheticDrug()) }
    delete legacyDrug['persistenceVersion']
    const legacyNoTimestamps: Record<string, unknown> = {
      ...toRecord(syntheticDrug({ id: 'fixture-drug-no-times' })),
    }
    delete legacyNoTimestamps['persistenceVersion']
    delete legacyNoTimestamps['createdAt']
    delete legacyNoTimestamps['updatedAt']
    const withFutureField: Record<string, unknown> = {
      ...toRecord(syntheticDrug({ id: 'fixture-drug-future' })),
      futureField: { keep: 'me' },
      identifiers: {
        name: 'Fixture Compound A',
        synonyms: ['FCA'],
        description: FIXTURE_NOTE,
        futureIdentifierField: 'keep-me-too',
      },
    }
    await legacy.drugs.bulkPut([legacyDrug, legacyNoTimestamps, withFutureField])
    await legacy.meta.put({ id: 'legacy-library', name: 'Legacy library' })
    legacy.close()

    // 2. Open with the current build — Dexie runs the version(2),
    //    version(3) and version(4) upgrades.
    const db = new SandboxDatabase(name)
    try {
      expect(db.verno).toBe(6)

      // Bookkeeping was backfilled…
      const plain = await db.drugs.get('fixture-drug-1')
      expect(plain?.persistenceVersion).toBe(2)
      const noTimes = await db.drugs.get('fixture-drug-no-times')
      expect(noTimes?.createdAt).toMatch(/^\d{4}-\d{2}-\d{2}T/)
      expect(noTimes?.updatedAt).toBe(noTimes?.createdAt) // one stamp, both keys

      // …scientific data survived unchanged…
      const upgraded = await db.drugs.get('fixture-drug-1')
      expect(fromRecord(upgraded).ok).toBe(true)
      const parsed = fromRecord(upgraded)
      if (parsed.ok) {
        expect(parsed.drug.targets[0]?.kd).toEqual({
          value: 12.4,
          unit: 'nM',
          provenance: {
            type: 'literature',
            source: 'Synthetic fixture source',
            citation: 'Invented for tests, 2026',
          },
        })
        expect(parsed.drug.createdAt).toBe(FIXTURE_TIMESTAMP)
        expect(parsed.drug.updatedAt).toBe(FIXTURE_TIMESTAMP)
      }

      // …and unknown fields at both levels were never touched.
      const future = (await db.drugs.get('fixture-drug-future')) as unknown as Record<
        string,
        unknown
      > & { identifiers: Record<string, unknown> }
      expect(future['futureField']).toEqual({ keep: 'me' })
      expect(future.identifiers['futureIdentifierField']).toBe('keep-me-too')

      // The v2 indexes are live: queries by origin/updatedAt now work.
      expect(await db.drugs.where('origin').equals('user').count()).toBe(3)
      expect(await db.drugs.where('updatedAt').above('2000-01-01').count()).toBe(3)

      // Metadata survived the upgrade untouched as well.
      const meta = await db.meta.get('legacy-library')
      expect(meta?.name).toBe('Legacy library')
    } finally {
      await db.delete()
    }
  })

  it('is stable across close/reopen after the upgrade (no second rewrite)', async () => {
    const name = freshName()
    const legacy = new LegacyDatabaseV1(name)
    await legacy.drugs.put(toRecord(syntheticDrug()))
    legacy.close()

    const first = new SandboxDatabase(name)
    const afterUpgrade = structuredClone(await first.drugs.get('fixture-drug-1'))
    expect(afterUpgrade).toBeDefined()
    first.close()

    const second = new SandboxDatabase(name)
    try {
      expect(await second.drugs.get('fixture-drug-1')).toEqual(afterUpgrade)
    } finally {
      await second.delete()
    }
  })
})

describe('SandboxDatabase — v2 → v3 → v4 migration', () => {
  it('adds empty source tables without touching stored data, and never seeds them', async () => {
    const name = freshName()

    // A v2-era database with a real drug record and library metadata.
    const legacy = new LegacyDatabaseV2(name)
    const legacyDrug = { ...toRecord(syntheticDrug()), futureField: { keep: 'me' } }
    await legacy.drugs.put(legacyDrug)
    await legacy.meta.put({ id: 'v2-library', name: 'V2 library' })
    legacy.close()

    const db = new SandboxDatabase(name)
    try {
      expect(db.verno).toBe(6)

      // Existing data is untouched — record shape, bookkeeping and the
      // unknown future field all survive byte-for-byte.
      const upgraded = await db.drugs.get('fixture-drug-1')
      expect(upgraded).toEqual(legacyDrug)
      expect(fromRecord(upgraded).ok).toBe(true)
      const meta = await db.meta.get('v2-library')
      expect(meta?.name).toBe('V2 library')

      // The new tables are present and empty: opening an existing
      // database never creates, fetches or seeds source records.
      expect(await db.compounds.count()).toBe(0)
      expect(await db.observations.count()).toBe(0)

      // Phase 20: the revisions table opens empty too — the upgrade
      // invents no tokens, so every pre-existing record reads as the
      // documented "never revised" revision 0 until its first edit.
      expect(await db.revisions.count()).toBe(0)
      // Phase 45: the saved-scenario table is additive and opens empty too.
      expect(await db.scenarios.count()).toBe(0)
      // Phase 47A: the experimental-dataset table opens empty as well.
      expect(await db.experimentDatasets.count()).toBe(0)

      // …and they are immediately usable (id + compoundId indexes live).
      const compound = {
        id: 'chembl:CHEMBL99990001',
        source: 'chembl',
        sourceId: 'CHEMBL99990001',
        synonyms: [],
        identifiers: { chemblId: 'CHEMBL99990001' },
        provenance: {
          source: 'chembl',
          sourceName: 'ChEMBL',
          recordId: 'CHEMBL99990001',
          url: 'https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL99990001',
          retrievedAt: FIXTURE_TIMESTAMP,
        },
        createdAt: FIXTURE_TIMESTAMP,
        updatedAt: FIXTURE_TIMESTAMP,
      }
      await db.compounds.put(compound)
      const observation = {
        id: 'chembl:99000001',
        compoundId: 'chembl:CHEMBL99990001',
        compoundSourceId: 'CHEMBL99990001',
        target: {},
        endpoint: 'IC50',
        value: 3.5,
        unit: 'nM',
        qualifier: '=' as const,
        provenance: {
          source: 'chembl',
          sourceName: 'ChEMBL',
          recordId: '99000001',
          url: 'https://www.ebi.ac.uk/chembl/api/data/activity.json?activity_id=99000001',
          retrievedAt: FIXTURE_TIMESTAMP,
        },
        createdAt: FIXTURE_TIMESTAMP,
        updatedAt: FIXTURE_TIMESTAMP,
      }
      await db.observations.put(observation)
      expect(
        await db.observations.where('compoundId').equals('chembl:CHEMBL99990001').count(),
      ).toBe(1)
      expect(await db.compounds.get('chembl:CHEMBL99990001')).toEqual(compound)
    } finally {
      await db.delete()
    }
  })
})

describe('SandboxDatabase — v3 → v4 migration (phase 20)', () => {
  it('adds the empty revisions table without touching any stored row', async () => {
    const name = freshName()

    // A v3-era database: a drug record with an unknown field and library
    // metadata — the shape an existing install actually has today.
    const legacy = new LegacyDatabaseV3(name)
    const legacyDrug = { ...toRecord(syntheticDrug()), futureField: { keep: 'me' } }
    await legacy.drugs.put(legacyDrug)
    await legacy.meta.put({ id: 'v3-library', name: 'V3 library' })
    legacy.close()

    const db = new SandboxDatabase(name)
    try {
      expect(db.verno).toBe(6)

      // Drug rows and metadata survive byte-for-byte — the v4 upgrade is
      // purely additive and rewrites nothing.
      expect(await db.drugs.get('fixture-drug-1')).toEqual(legacyDrug)
      expect((await db.meta.get('v3-library'))?.name).toBe('V3 library')

      // The revisions table opens EMPTY: no token is invented by the
      // upgrade, so existing records simply read as revision 0 until the
      // repository writes them.
      expect(await db.revisions.count()).toBe(0)
      // Phase 45: the saved-scenario table is additive and opens empty too.
      expect(await db.scenarios.count()).toBe(0)

      // …and the table is immediately usable with its `id` key.
      await db.revisions.put({ id: 'fixture-drug-1', revision: 1 })
      expect(await db.revisions.get('fixture-drug-1')).toEqual({
        id: 'fixture-drug-1',
        revision: 1,
      })
    } finally {
      await db.delete()
    }
  })
})

describe('SandboxDatabase — v5 → v6 migration (phase 47A)', () => {
  it('adds the empty experimental-dataset table without touching saved scenarios', async () => {
    const name = freshName()

    // A phase-45 database with one saved scenario and one drug row.
    const legacy = new LegacyDatabaseV5(name)
    const legacyDrug = { ...toRecord(syntheticDrug()), futureField: { keep: 'me' } }
    const scenario = {
      id: 'fixture-scenario-1',
      name: 'Synthetic saved scenario',
      draft: { compoundId: 'fixture-drug-1' },
      createdAt: FIXTURE_TIMESTAMP,
      updatedAt: FIXTURE_TIMESTAMP,
    }
    await legacy.drugs.put(legacyDrug)
    await legacy.scenarios.put(scenario)
    legacy.close()

    const db = new SandboxDatabase(name)
    try {
      expect(db.verno).toBe(6)
      // v6 is purely additive: the scenario row and the drug row survive
      // byte-for-byte and no dataset or migration backfill is invented.
      expect(await db.scenarios.get('fixture-scenario-1')).toEqual(scenario)
      expect(await db.drugs.get('fixture-drug-1')).toEqual(legacyDrug)
      expect(await db.experimentDatasets.count()).toBe(0)

      await db.experimentDatasets.put({
        id: 'fixture-dataset-1',
        name: 'Synthetic dataset',
        createdAt: FIXTURE_TIMESTAMP,
        updatedAt: FIXTURE_TIMESTAMP,
        timeUnit: 'h',
        concentrationUnit: 'mg/L',
        measurements: [],
        provenance: { source: 'csv', importedAt: FIXTURE_TIMESTAMP },
      })
      expect(await db.experimentDatasets.get('fixture-dataset-1')).toBeDefined()
    } finally {
      await db.delete()
    }
  })
})

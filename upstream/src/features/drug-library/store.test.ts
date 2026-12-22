/**
 * Session-store tests (ADR-17): hydration (including in-flight guard and
 * quarantine reporting), CRUD refresh back from storage, error surfaces,
 * selection and filter session state. Runs against the real Dexie
 * repository on fake-indexeddb — session state must mirror the database.
 */
import 'fake-indexeddb/auto'
import { describe, expect, it } from 'vitest'
import { SandboxDatabase } from '../../data/db/database'
import { DexieDrugRepository } from '../../data/repositories/dexieDrugRepository'
import type { DrugRepository } from '../../data/repositories/repository'
import { syntheticDrug, syntheticNpslText } from '../../tests/fixtures'
import { createLibraryStore } from './store'

let sequence = 0
async function makeStore() {
  sequence += 1
  const db = new SandboxDatabase(`store-test-${Date.now()}-${sequence}`)
  const repo = new DexieDrugRepository(db)
  const store = createLibraryStore(repo)
  return { db, repo, store }
}

describe('createLibraryStore — hydration', () => {
  it('loads drugs, metadata and marks the session ready', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.createDrug({ identifiers: { name: 'Fixture Compound H', synonyms: [] } })
      await store.getState().hydrate()

      const state = store.getState()
      expect(state.status).toBe('ready')
      expect(state.drugs.map((d) => d.identifiers.name)).toEqual(['Fixture Compound H'])
      expect(state.metadata?.id).toBe('local-library')
      expect(state.quarantine).toEqual([])
      expect(state.error).toBeNull()
    } finally {
      await db.delete()
    }
  })

  it('reports quarantined records instead of emptying the database', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.createDrug({ identifiers: { name: 'Fixture Compound H2', synonyms: [] } })
      await db.drugs.put({ id: 'bad-1', origin: 'bogus' } as never)

      await store.getState().hydrate()
      const state = store.getState()
      expect(state.status).toBe('ready')
      expect(state.drugs).toHaveLength(1)
      expect(state.quarantine.map((q) => q.id)).toEqual(['bad-1'])
      // The invalid record is still on disk.
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('ignores a second hydrate while the first is in flight', async () => {
    const { db } = await makeStore()
    let calls = 0
    // Count reads through a proxy over the real repository.
    const guardedRepo = new Proxy(new DexieDrugRepository(db), {
      get(target, prop, receiver) {
        if (prop === 'getAllDrugs') {
          return async () => {
            calls += 1
            await new Promise((resolve) => setTimeout(resolve, 5))
            return target.getAllDrugs()
          }
        }
        return Reflect.get(target, prop, receiver)
      },
    })
    const guarded = createLibraryStore(guardedRepo)
    try {
      const first = guarded.getState().hydrate()
      const second = guarded.getState().hydrate()
      await Promise.all([first, second])
      expect(calls).toBe(1)
      expect(guarded.getState().status).toBe('ready')
    } finally {
      await db.delete()
    }
  })

  it('surfaces repository failures as an error state', async () => {
    const failing: DrugRepository = {
      getAllDrugs: async () => {
        throw new Error('storage unavailable')
      },
      getDrug: async () => undefined,
      createDrug: async () => {
        throw new Error('unused')
      },
      updateDrug: async () => {
        throw new Error('unused')
      },
      deleteDrug: async () => {},
      getLibraryMetadata: async () => {
        throw new Error('unused')
      },
      replaceLibrary: async () => {},
      importLibrary: async () => {
        throw new Error('unused')
      },
      exportLibrary: async () => {
        throw new Error('unused')
      },
      exportRecoveryArchive: async () => {
        throw new Error('unused')
      },
      previewRecoveryArchive: async () => {
        throw new Error('unused')
      },
      restoreRecoveryArchive: async () => {
        throw new Error('unused')
      },
    }
    const store = createLibraryStore(failing)
    await store.getState().hydrate()
    const state = store.getState()
    expect(state.status).toBe('error')
    expect(state.error).toContain('storage unavailable')
  })
})

describe('createLibraryStore — CRUD refreshes from storage', () => {
  it('create adds to the session and returns the new record', async () => {
    const { db, store } = await makeStore()
    try {
      const created = await store.getState().createDrug({
        identifiers: { name: 'Fixture Compound C', synonyms: ['FCC'] },
        notes: 'Synthetic test fixture — not pharmacological information.',
      })
      expect(created).not.toBeNull()
      const state = store.getState()
      expect(state.drugs.map((d) => d.identifiers.name)).toEqual(['Fixture Compound C'])
      expect(state.metadata?.updatedAt).toBeDefined()
      expect(state.error).toBeNull()
    } finally {
      await db.delete()
    }
  })

  it('an invalid creation reports the error and leaves session state untouched', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.createDrug({ identifiers: { name: 'Fixture Compound D', synonyms: [] } })
      await store.getState().hydrate()

      const result = await store.getState().createDrug({ identifiers: { name: '', synonyms: [] } })
      expect(result).toBeNull()
      expect(store.getState().error).toBeTruthy()
      expect(store.getState().drugs.map((d) => d.identifiers.name)).toEqual([
        'Fixture Compound D',
      ])
    } finally {
      await db.delete()
    }
  })

  it('update and delete mirror back into the session', async () => {
    const { db, repo, store } = await makeStore()
    try {
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound E', synonyms: [] },
      })
      await store.getState().hydrate()
      store.getState().selectDrug(created.id)

      // Phase 20: the store submits the token of the session state the
      // edit is based on (the hydrated drug's own revision).
      const base = store.getState().drugs.find((candidate) => candidate.id === created.id)
      const updated = await store
        .getState()
        .updateDrug(created.id, { tags: ['edited'] }, base?.revision ?? 0)
      expect(updated.status).toBe('ok')
      if (updated.status !== 'ok') return
      expect(updated.drug.tags).toEqual(['edited'])
      expect(store.getState().drugs[0]?.tags).toEqual(['edited'])

      const removed = await store
        .getState()
        .deleteDrug(created.id, updated.drug.revision ?? 0)
      expect(removed.status).toBe('ok')
      expect(store.getState().drugs).toEqual([])
      expect(store.getState().selectedDrugId).toBeNull()
    } finally {
      await db.delete()
    }
  })

  it('reports a stale-token save as a typed conflict without touching the session', async () => {
    const { db, repo, store } = await makeStore()
    try {
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound Conflict', synonyms: [] },
        notes: 'original',
      })
      await store.getState().hydrate()
      store.getState().selectDrug(created.id)

      // Another session commits a rename (advancing the revision) after
      // this session hydrated — exactly a second tab's save.
      await repo.updateDrug(
        created.id,
        { identifiers: { name: 'Renamed Elsewhere', synonyms: [] } },
        created.revision ?? 0,
      )

      // The stale save is rejected: typed conflict, distinct from `error`.
      const result = await store
        .getState()
        .updateDrug(created.id, { tags: ['stale-tags'] }, created.revision ?? 0)
      expect(result.status).toBe('conflict')
      // The session error banner is untouched (the conflict belongs to the
      // edit form that owns recovery), and the session keeps its previous
      // contents — no refresh, no silent adoption of either version.
      expect(store.getState().error).toBeNull()
      expect(store.getState().drugs[0]?.identifiers.name).toBe('Fixture Compound Conflict')
      // Storage kept the OTHER session's rename; the stale tags were
      // never written anywhere.
      const stored = await repo.getDrug(created.id)
      expect(stored?.identifiers.name).toBe('Renamed Elsewhere')
      expect(stored?.tags).toEqual([])

      // A fresh token (the current revision) commits normally.
      const retry = await store
        .getState()
        .updateDrug(created.id, { tags: ['reapplied'] }, stored?.revision ?? 0)
      expect(retry.status).toBe('ok')
      expect(store.getState().drugs[0]?.tags).toEqual(['reapplied'])
      expect(store.getState().drugs[0]?.identifiers.name).toBe('Renamed Elsewhere')
    } finally {
      await db.delete()
    }
  })

  it('a failed delete reports an error outcome and the error message', async () => {
    const { db, store } = await makeStore()
    try {
      const removed = await store.getState().deleteDrug('missing-id', 0)
      expect(removed.status).toBe('error')
      if (removed.status === 'error') {
        expect(removed.message).toContain('no drug with id')
      }
      expect(store.getState().error).toBeTruthy()
    } finally {
      await db.delete()
    }
  })

  it('reports a stale-token delete as a typed conflict without touching the session or storage', async () => {
    const { db, repo, store } = await makeStore()
    try {
      const created = await repo.createDrug({
        identifiers: { name: 'Delete Conflict Probe', synonyms: [] },
        notes: 'original',
      })
      await store.getState().hydrate()
      store.getState().selectDrug(created.id)

      // Another session commits after this session hydrated — the stored
      // record is now at a higher revision than the session's token.
      await repo.updateDrug(
        created.id,
        { identifiers: { name: 'Renamed Elsewhere', synonyms: [] } },
        created.revision ?? 0,
      )

      // The stale delete is rejected: typed conflict, distinct from
      // `error`.
      const result = await store.getState().deleteDrug(created.id, created.revision ?? 0)
      expect(result.status).toBe('conflict')
      if (result.status === 'conflict') {
        expect(result.message).toContain('nothing was deleted')
      }
      // The session error banner is untouched (the conflict belongs to
      // the delete-confirmation UI that owns recovery), the session keeps
      // its previous contents — no refresh — and the record is STILL
      // THERE in storage: deletion did not happen anywhere.
      expect(store.getState().error).toBeNull()
      expect(store.getState().drugs).toHaveLength(1)
      expect(store.getState().drugs[0]?.identifiers.name).toBe('Delete Conflict Probe')
      const stored = await repo.getDrug(created.id)
      expect(stored?.identifiers.name).toBe('Renamed Elsewhere')
      expect(stored?.revision).toBe(2)

      // Recovery: the CURRENT revision deletes normally.
      const retry = await store.getState().deleteDrug(created.id, stored?.revision ?? 0)
      expect(retry.status).toBe('ok')
      expect(store.getState().drugs).toEqual([])
    } finally {
      await db.delete()
    }
  })

  it('the fixture drug round-trips through hydrate (provenance intact)', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.replaceLibrary({
        metadata: {
          id: 'fixture-library',
          name: 'Synthetic fixture library',
          createdAt: '2026-01-01T00:00:00.000Z',
          updatedAt: '2026-01-01T00:00:00.000Z',
          dataStatus: 'example',
        },
        drugs: [syntheticDrug()],
      })
      await store.getState().hydrate()
      expect(store.getState().drugs[0]?.targets[0]?.kd?.provenance).toEqual({
        type: 'literature',
        source: 'Synthetic fixture source',
        citation: 'Invented for tests, 2026',
      })
    } finally {
      await db.delete()
    }
  })
})

describe('createLibraryStore — session-only state', () => {
  it('setFilter stores the string; clear selectDrug resets selection', async () => {
    const { db, store } = await makeStore()
    try {
      store.getState().setFilter('  Compound ')
      expect(store.getState().filter).toBe('  Compound ')
      store.getState().selectDrug('some-id')
      expect(store.getState().selectedDrugId).toBe('some-id')
      store.getState().selectDrug(null)
      expect(store.getState().selectedDrugId).toBeNull()
    } finally {
      await db.delete()
    }
  })
})

describe('createLibraryStore — importLibrary', () => {
  it('commits a valid NPSL import and refreshes the session from storage', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await store.getState().hydrate()
      expect(store.getState().drugs).toEqual([])

      const outcome = await store
        .getState()
        .importLibrary(syntheticNpslText([syntheticDrug()]), 'merge')
      expect(outcome.status).toBe('ok')
      if (outcome.status !== 'ok') throw new Error('expected a committed import')
      expect(outcome.report.mode).toBe('merge')
      expect(outcome.report.created).toBe(1)
      expect(outcome.report.updated).toBe(0)

      // session mirrors the database (the repository re-read happened)
      expect(store.getState().drugs).toHaveLength(1)
      const stored = await repo.getAllDrugs()
      expect(stored.drugs).toHaveLength(1)
      expect(stored.drugs[0]?.targets[0]?.kd?.provenance).toEqual({
        type: 'literature',
        source: 'Synthetic fixture source',
        citation: 'Invented for tests, 2026',
      })
    } finally {
      await db.delete()
    }
  })

  it('reports malformed input as invalid without writing anything', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await store.getState().hydrate()
      const outcome = await store.getState().importLibrary('{broken', 'merge')
      expect(outcome.status).toBe('invalid')
      if (outcome.status !== 'invalid') throw new Error('expected a rejected import')
      expect(outcome.errors[0]?.code).toBe('PARSE')

      const stored = await repo.getAllDrugs()
      expect(stored.drugs).toEqual([])
      expect(store.getState().drugs).toEqual([])
    } finally {
      await db.delete()
    }
  })

  it('rejects duplicate ids inside the file and leaves the library unchanged', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await store.getState().hydrate()
      await store.getState().importLibrary(syntheticNpslText([syntheticDrug()]), 'merge')

      const duplicate = syntheticNpslText([
        syntheticDrug(),
        syntheticDrug({ identifiers: { name: 'Synthetic duplicate', synonyms: [] } }),
      ])
      const outcome = await store.getState().importLibrary(duplicate, 'merge')
      expect(outcome.status).toBe('invalid')
      if (outcome.status !== 'invalid') throw new Error('expected a rejected import')
      expect(outcome.errors.some((e) => e.code === 'DUPLICATE_ID')).toBe(true)

      const stored = await repo.getAllDrugs()
      expect(stored.drugs).toHaveLength(1)
      expect(stored.drugs[0]?.identifiers.name).toBe('Fixture Compound A')
      expect(store.getState().drugs).toHaveLength(1)
    } finally {
      await db.delete()
    }
  })

  it('surfaces a storage failure as failed and keeps the session intact', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await store.getState().hydrate()
      repo.importLibrary = async () => {
        throw new Error('storage failure')
      }

      const outcome = await store.getState().importLibrary(
        syntheticNpslText([syntheticDrug()]),
        'merge',
      )
      expect(outcome).toEqual({ status: 'failed', message: 'storage failure' })
      expect(store.getState().error).toBe('storage failure')
      expect(store.getState().drugs).toEqual([])
      // A genuine transaction failure really did roll back.
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })

  it('reports a committed import when the post-commit refresh fails (never as a rollback)', async () => {
    const { db, repo } = await makeStore()
    // Failure injection against the REAL Dexie repository: the import
    // transaction commits, then the refresh read throws deterministically.
    let failReads = false
    const proxied = new Proxy(repo, {
      get(target, prop, receiver) {
        if (prop === 'getAllDrugs') {
          return async () => {
            if (failReads) throw new Error('post-commit read failure')
            return target.getAllDrugs()
          }
        }
        return Reflect.get(target, prop, receiver)
      },
    })
    const session = createLibraryStore(proxied)
    try {
      await session.getState().hydrate()
      expect(session.getState().drugs).toHaveLength(0)

      failReads = true
      const outcome = await session
        .getState()
        .importLibrary(syntheticNpslText([syntheticDrug()]), 'merge')
      expect(outcome.status).toBe('committed-refresh-failed')
      if (outcome.status !== 'committed-refresh-failed') {
        throw new Error('expected committed-refresh-failed')
      }
      // The report proves the commit happened; the message is the ORIGINAL
      // refresh error, not a rolled-back-transaction claim.
      expect(outcome.report.ok).toBe(true)
      expect(outcome.report.created).toBe(1)
      expect(outcome.message).toBe('post-commit read failure')

      // The store surfaces commit + refresh failure together.
      expect(session.getState().error).toContain('Import committed')
      expect(session.getState().error).toContain('post-commit read failure')
      expect(session.getState().error).toContain('database contains the imported records')

      // The session is NOT marked synchronized — contents stay stale and
      // visibly flagged instead of being silently refreshed or cleared.
      expect(session.getState().drugs).toHaveLength(0)

      // The database DOES contain the imported record.
      const stored = await repo.getAllDrugs()
      expect(stored.drugs).toHaveLength(1)
      expect(stored.drugs[0]?.identifiers.name).toBe('Fixture Compound A')

      // Recovery is a hydrate retry — never an automatic re-import: the
      // session catches up and the record count does not double.
      failReads = false
      await session.getState().hydrate()
      expect(session.getState().drugs).toHaveLength(1)
      expect(session.getState().error).toBeNull()
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })
})

describe('createLibraryStore — restoreArchive', () => {
  it('commits a valid restore and refreshes the session from storage', async () => {
    const { db, repo, store } = await makeStore()
    try {
      // Archive of a one-drug library with a quarantined raw row.
      await repo.createDrug({ identifiers: { name: 'Fixture Compound R', synonyms: [] } })
      await db.drugs.put({ id: 'quarantine-seed', origin: 'bogus' } as never)
      const exported = await repo.exportRecoveryArchive()
      if (!exported.ok) throw new Error(JSON.stringify(exported.issues))
      await store.getState().hydrate()
      expect(store.getState().drugs).toHaveLength(1)
      expect(store.getState().quarantine.map((q) => q.id)).toEqual(['quarantine-seed'])

      // Replace the library with different content before restoring.
      await repo.createDrug({ identifiers: { name: 'Fixture Compound S', synonyms: [] } })
      await store.getState().hydrate()
      expect(store.getState().drugs).toHaveLength(2)

      const outcome = await store.getState().restoreArchive(exported.text)
      expect(outcome.status).toBe('ok')
      if (outcome.status !== 'ok') throw new Error('expected a committed restore')
      expect(outcome.report.counts).toEqual(exported.counts)
      expect(outcome.report.currentBuild).toEqual({ readable: 1, quarantined: 1 })
      expect(outcome.report.warnings).toEqual([])

      // Session mirrors storage: the archive contents replaced the newer
      // library, quarantined row included, no error surfaced.
      expect(store.getState().drugs.map((d) => d.identifiers.name)).toEqual([
        'Fixture Compound R',
      ])
      expect(store.getState().quarantine.map((q) => q.id)).toEqual(['quarantine-seed'])
      expect(store.getState().error).toBeNull()
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('reports a rejected restore without modifying the library', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.createDrug({ identifiers: { name: 'Fixture Compound T', synonyms: [] } })
      await store.getState().hydrate()

      const outcome = await store.getState().restoreArchive('{broken')
      expect(outcome.status).toBe('rejected')
      if (outcome.status !== 'rejected') throw new Error('expected a rejected restore')
      expect(outcome.issues[0]?.code).toBe('ARCHIVE_PARSE')

      // Structured issues are the UI's job — no store error, no writes.
      expect(store.getState().error).toBeNull()
      expect(store.getState().drugs).toHaveLength(1)
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('surfaces a restore transaction failure as failed and keeps the session intact', async () => {
    const { db, repo, store } = await makeStore()
    try {
      await repo.createDrug({ identifiers: { name: 'Fixture Compound U', synonyms: [] } })
      const exported = await repo.exportRecoveryArchive()
      if (!exported.ok) throw new Error(JSON.stringify(exported.issues))
      await store.getState().hydrate()

      // Direct failure injection mirrors the import tests; the real
      // transaction rollback is covered in the repository tests.
      repo.restoreRecoveryArchive = async () => {
        throw new Error('restore txn failure')
      }
      const outcome = await store.getState().restoreArchive(exported.text)
      expect(outcome).toEqual({ status: 'failed', message: 'restore txn failure' })
      expect(store.getState().error).toBe('restore txn failure')
      expect(store.getState().drugs).toHaveLength(1)
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('reports a committed restore when the post-commit refresh fails (never as a rollback)', async () => {
    const { db, repo } = await makeStore()
    // Failure injection against the REAL Dexie repository: the restore
    // transaction commits, then the refresh read throws deterministically.
    let failReads = false
    let restoreCalls = 0
    const proxied = new Proxy(repo, {
      get(target, prop, receiver) {
        if (prop === 'getAllDrugs') {
          return async () => {
            if (failReads) throw new Error('post-commit read failure')
            return target.getAllDrugs()
          }
        }
        if (prop === 'restoreRecoveryArchive') {
          return async (text: string) => {
            restoreCalls += 1
            return target.restoreRecoveryArchive(text)
          }
        }
        return Reflect.get(target, prop, receiver)
      },
    })
    const session = createLibraryStore(proxied)
    try {
      // Archive of a one-drug library, then start from an empty one.
      await repo.createDrug({ identifiers: { name: 'Fixture Compound V', synonyms: [] } })
      const exported = await repo.exportRecoveryArchive()
      if (!exported.ok) throw new Error(JSON.stringify(exported.issues))
      await db.drugs.clear()
      await session.getState().hydrate()
      expect(session.getState().drugs).toHaveLength(0)

      failReads = true
      const outcome = await session.getState().restoreArchive(exported.text)
      expect(outcome.status).toBe('committed-refresh-failed')
      if (outcome.status !== 'committed-refresh-failed') {
        throw new Error('expected committed-refresh-failed')
      }
      // The report proves the commit happened; the message is the ORIGINAL
      // refresh error, not a rolled-back-transaction claim.
      expect(outcome.report.counts).toEqual(exported.counts)
      expect(outcome.message).toBe('post-commit read failure')

      // The store surfaces commit + refresh failure together.
      expect(session.getState().error).toContain('Restore committed')
      expect(session.getState().error).toContain('post-commit read failure')
      expect(session.getState().error).toContain('database contains the restored records')

      // The session is NOT marked synchronized — contents stay stale.
      expect(session.getState().drugs).toHaveLength(0)

      // The database DOES contain the restored record.
      const stored = await repo.getAllDrugs()
      expect(stored.drugs).toHaveLength(1)
      expect(stored.drugs[0]?.identifiers.name).toBe('Fixture Compound V')
      expect(restoreCalls).toBe(1)

      // Recovery is a hydrate retry or a reload — never an automatic
      // re-run of the restore transaction: the count does not double.
      failReads = false
      await session.getState().hydrate()
      expect(session.getState().drugs).toHaveLength(1)
      expect(session.getState().error).toBeNull()
      expect(restoreCalls).toBe(1)
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })
})

/**
 * Repository tests (ADR-14/15): CRUD with validation, metadata stamping,
 * quarantine reporting, atomic replace/import (rollback on failure),
 * unknown-field preservation across edits, reload persistence, and the
 * NPSL export → import round trip.
 *
 * All fixtures are synthetic test data, labeled as such.
 */
import 'fake-indexeddb/auto'
import { describe, expect, it } from 'vitest'
import {
  FIXTURE_NOTE,
  FIXTURE_TIMESTAMP,
  syntheticDrug,
  syntheticDrugB,
  syntheticLibrary,
  syntheticMetadata,
  syntheticNpslText,
} from '../../tests/fixtures'
import { fieldAt } from '../../tests/runtimeFields'
import { SandboxDatabase } from '../db/database'
import { previewNpslImport } from '../import/importPipeline'
import { serializeNpslDocument, toNpslDocument } from '../mappers/npslDocument'
import { toRecord } from '../mappers/records'
import { DexieDrugRepository } from './dexieDrugRepository'
import { RepositoryError } from './repository'

let sequence = 0
function freshDb(): SandboxDatabase {
  sequence += 1
  return new SandboxDatabase(`repo-test-${Date.now()}-${sequence}`)
}

async function expectRejected(promise: Promise<unknown>, code: string): Promise<void> {
  await expect(promise).rejects.toMatchObject({ code })
}

describe('DexieDrugRepository — CRUD', () => {
  it('creates, reads and lists user drugs with assigned identity', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound C', synonyms: ['FCC'] },
        tags: ['fixture'],
        targets: [{ name: 'TEST-R', kd: { value: 5, unit: 'nM', provenance: { type: 'user' } } }],
        notes: 'Synthetic test fixture — not pharmacological information.',
      })

      expect(created.id).toMatch(/^[0-9a-f-]{36}$/) // stable UUID, not a name
      expect(created.origin).toBe('user')
      expect(created.createdAt).toBeDefined()
      expect(created.updatedAt).toBe(created.createdAt)
      // Target rows get stable ids assigned by the repository.
      expect(created.targets[0]?.id).toMatch(/^[0-9a-f-]{36}$/)

      expect(await repo.getDrug(created.id)).toEqual(created)
      const list = await repo.getAllDrugs()
      expect(list.drugs).toHaveLength(1)
      expect(list.quarantine).toEqual([])
    } finally {
      await db.delete()
    }
  })

  it('rejects an invalid creation without storing anything', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await expectRejected(
        repo.createDrug({ identifiers: { name: '', synonyms: [] } }),
        'VALIDATION',
      )
      // A scientific value without provenance is also rejected — provenance
      // is never invented by the storage layer.
      await expectRejected(
        repo.createDrug({
          identifiers: { name: 'X', synonyms: [] },
          targets: [{ name: 'T', kd: { value: 1, unit: 'nM' } as never }],
        }),
        'VALIDATION',
      )
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })

  it('updates fields, clears notes explicitly, and keeps origin/createdAt', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound D', synonyms: [] },
        notes: 'initial note',
      })
      const updated = await repo.updateDrug(
        created.id,
        {
          identifiers: { name: 'Fixture Compound D-1', synonyms: ['FCD'] },
          notes: undefined, // explicit clear
          tags: ['edited'],
        },
        created.revision ?? 0,
      )
      expect(updated.identifiers.name).toBe('Fixture Compound D-1')
      expect(updated.notes).toBeUndefined()
      expect(updated.tags).toEqual(['edited'])
      expect(updated.id).toBe(created.id)
      expect(updated.origin).toBe('user')
      expect(updated.createdAt).toBe(created.createdAt)
      expect(updated.updatedAt).toBeDefined()

      await expectRejected(repo.updateDrug('missing-id', { tags: [] }, 0), 'NOT_FOUND')
    } finally {
      await db.delete()
    }
  })

  it('preserves storage origin on edit (origin is storage, not provenance)', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put({ ...toRecord(syntheticDrug({ origin: 'imported' })) })
      // Raw-seeded row, no revisions row: the "never revised" token 0.
      const edited = await repo.updateDrug('fixture-drug-1', { tags: ['edited'] }, 0)
      expect(edited.origin).toBe('imported')
      expect((await repo.getDrug('fixture-drug-1'))?.origin).toBe('imported')
    } finally {
      await db.delete()
    }
  })

  it('keeps unknown record fields across an edit', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      // Deliberately out-of-contract record: a future field the current
      // build does not know — exactly what the preservation rule must keep.
      type FutureRecord = ReturnType<typeof toRecord> & {
        futureField: { keep: string }
      }
      const withFuture: FutureRecord = {
        ...toRecord(syntheticDrug()),
        futureField: { keep: 'me' },
      }
      await db.drugs.put(withFuture)
      await repo.updateDrug('fixture-drug-1', { notes: 'edited' }, 0)
      const raw = (await db.drugs.get('fixture-drug-1')) as unknown as Record<string, unknown>
      expect(raw['futureField']).toEqual({ keep: 'me' })
      expect(raw['notes']).toBe('edited')
    } finally {
      await db.delete()
    }
  })

  it('deletes records and reports missing ids as NOT_FOUND', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      await repo.deleteDrug('fixture-drug-1', 0)
      expect(await db.drugs.count()).toBe(0)
      await expectRejected(repo.deleteDrug('fixture-drug-1', 0), 'NOT_FOUND')
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — partial DrugChanges merge semantics (audit GAP-4)', () => {
  it('composes an omitted group with an interleaved committed write from another connection', async () => {
    // Repository-level contract (docs/architecture.md §4.2): updateDrug
    // re-reads the row INSIDE its transaction and applies only the
    // supplied groups to that fresh row. A caller that omits groups
    // composes with a write another connection already committed — this
    // is the narrower API contract the real edit form does not use
    // (it always submits its full snapshot; e2e/multitab.spec.ts).
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      // Another connection commits a rename, as a second tab's save would.
      // (Both sides hold the raw-seeded record's "never revised" token 0;
      // the concurrency contract itself is exercised in the phase-20
      // describe below — these tests pin the unchanged merge semantics.)
      const otherConnection = new DexieDrugRepository(db)
      await otherConnection.updateDrug(
        'fixture-drug-1',
        {
          identifiers: { name: 'Concurrent Name', synonyms: ['CN'] },
        },
        0,
      )
      // Our caller supplies ONLY tags: every omitted group must reflect
      // the freshly re-read row, not any earlier snapshot. Its token is
      // the revision the interleaved commit just produced — a *fresh*
      // token, so the update is allowed to compose.
      const updated = await repo.updateDrug('fixture-drug-1', { tags: ['composed'] }, 1)
      expect(updated.identifiers.name).toBe('Concurrent Name')
      expect(updated.tags).toEqual(['composed'])
      // Omitted groups come from the fresh read, byte-for-byte.
      expect(updated.targets).toEqual(syntheticDrug().targets)
      expect(updated.pharmacokinetics).toEqual(syntheticDrug().pharmacokinetics)
      expect(updated.notes).toBe(FIXTURE_NOTE)
      expect(updated.createdAt).toBe(FIXTURE_TIMESTAMP)
      expect(updated.updatedAt).not.toBe(FIXTURE_TIMESTAMP) // restamped per commit
      const stored = await repo.getDrug('fixture-drug-1')
      expect(stored?.identifiers.name).toBe('Concurrent Name')
      expect(stored?.tags).toEqual(['composed'])
      expect(stored?.targets).toEqual(syntheticDrug().targets)
    } finally {
      await db.delete()
    }
  })

  it('replaces a supplied group wholesale — identifiers and targets are replacement groups, never deep-merged', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      // A supplied identifiers group REPLACES the stored one: fields the
      // replacement omits (the fixture's description) do not survive.
      const afterIdentifiers = await repo.updateDrug(
        'fixture-drug-1',
        {
          identifiers: { name: 'Replaced Name', synonyms: [] },
        },
        0,
      )
      expect(afterIdentifiers.identifiers).toEqual({ name: 'Replaced Name', synonyms: [] })
      expect(afterIdentifiers.identifiers.description).toBeUndefined()
      expect(afterIdentifiers.identifiers.casNumber).toBeUndefined()
      const storedIdentifiers = (await db.drugs.get('fixture-drug-1')) as unknown as {
        readonly identifiers: Record<string, unknown>
      }
      expect(storedIdentifiers.identifiers).toEqual({ name: 'Replaced Name', synonyms: [] })

      // A supplied targets group REPLACES the whole stored list: the
      // fixture's two targets become exactly the one supplied row, and no
      // field of the dropped targets lingers anywhere in the raw record.
      const afterTargets = await repo.updateDrug(
        'fixture-drug-1',
        {
          targets: [
            {
              name: 'REPLACED-R',
              kd: { value: 1, unit: 'nM', provenance: { type: 'user' } },
            },
          ],
        },
        1, // the identifiers update above committed revision 1
      )
      expect(afterTargets.targets).toHaveLength(1)
      expect(afterTargets.targets[0]?.name).toBe('REPLACED-R')
      const raw = (await db.drugs.get('fixture-drug-1')) as unknown as Record<string, unknown>
      expect(JSON.stringify(raw)).not.toContain('TEST-R')
      expect(JSON.stringify(raw)).not.toContain('TEST-S')
      // Untouched groups are unaffected by the replacements.
      expect(afterTargets.identifiers).toEqual({ name: 'Replaced Name', synonyms: [] })
      expect(afterTargets.notes).toBe(FIXTURE_NOTE)
      expect(afterTargets.pharmacokinetics).toEqual(syntheticDrug().pharmacokinetics)
    } finally {
      await db.delete()
    }
  })

  it('keeps notes when the key is absent and clears it only on explicit undefined', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      // Absent key: the stored notes survive an unrelated group update.
      const kept = await repo.updateDrug('fixture-drug-1', { tags: [] }, 0)
      expect(kept.notes).toBe(FIXTURE_NOTE)
      // Explicit undefined: the one key whose presence means "clear".
      const cleared = await repo.updateDrug('fixture-drug-1', { notes: undefined }, 1)
      expect(cleared.notes).toBeUndefined()
      expect((await db.drugs.get('fixture-drug-1'))?.['notes']).toBeUndefined()
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — optimistic concurrency (phase 20, audit GAP-4)', () => {
  it('rejects a stale token atomically: the row, its scientific values, its revision and the metadata all stay byte-identical', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Concurrency Probe', synonyms: ['CP'] },
        targets: [
          {
            name: 'CONC-R1',
            kd: {
              value: 4.2,
              unit: 'nM',
              provenance: {
                type: 'literature',
                source: 'Synthetic test source',
                citation: 'Invented for tests, 2026',
              },
            },
          },
        ],
        notes: FIXTURE_NOTE,
      })
      expect(created.revision).toBe(1)

      // Another session commits a rename — the winner of the race.
      const winner = await repo.updateDrug(
        created.id,
        { identifiers: { name: 'Renamed Elsewhere', synonyms: ['CP'] } },
        created.revision ?? 0,
      )
      expect(winner.revision).toBe(2)

      // Byte-level snapshot of the winning state, across every store the
      // rejected transaction could conceivably have touched.
      const rowAfterWinner = structuredClone(await db.drugs.get(created.id))
      const revisionAfterWinner = structuredClone(await db.revisions.get(created.id))
      const metaAfterWinner = structuredClone((await db.meta.toArray())[0])

      // A draft based on revision 1 submits its stale full snapshot —
      // tags-only in this shape, exactly what the edit form sends.
      const attempt = repo.updateDrug(created.id, { tags: ['stale-tags'] }, created.revision ?? 0)
      await expectRejected(attempt, 'CONFLICT')

      // Nothing moved anywhere: row, revision entry and library metadata
      // are byte-identical to the winner's committed state.
      expect(await db.drugs.get(created.id)).toEqual(rowAfterWinner)
      expect(await db.revisions.get(created.id)).toEqual(revisionAfterWinner)
      expect((await db.meta.toArray())[0]).toEqual(metaAfterWinner)
      // And a fresh read shows the winner's name with no trace of the
      // rejected tags.
      const stored = await repo.getDrug(created.id)
      expect(stored?.identifiers.name).toBe('Renamed Elsewhere')
      expect(stored?.tags).toEqual([])
      expect(stored?.targets[0]?.kd).toEqual({
        value: 4.2,
        unit: 'nM',
        provenance: {
          type: 'literature',
          source: 'Synthetic test source',
          citation: 'Invented for tests, 2026',
        },
      })
    } finally {
      await db.delete()
    }
  })

  it('keeps failure codes distinguishable: CONFLICT vs NOT_FOUND vs VALIDATION', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Code Probe', synonyms: [] },
        targets: [{ name: 'CODE-R1', kd: { value: 1, unit: 'nM', provenance: { type: 'user' } } }],
      })
      const token = created.revision ?? 0

      // VALIDATION (invalid changes, FRESH token): rejected on its own
      // code, with no revision advance.
      await expectRejected(
        repo.updateDrug(created.id, { identifiers: { name: '', synonyms: [] } }, token),
        'VALIDATION',
      )
      expect((await repo.getDrug(created.id))?.revision).toBe(token)

      // CONFLICT (same invalid changes, STALE token): the atomic revision
      // check fires first — both are rejections, neither writes.
      await expectRejected(
        repo.updateDrug(created.id, { identifiers: { name: '', synonyms: [] } }, 0),
        'CONFLICT',
      )

      // NOT_FOUND: a missing row reports on its own code for any token.
      await expectRejected(repo.updateDrug('missing-id', { tags: [] }, 7), 'NOT_FOUND')

      // The conflict is a typed RepositoryError, distinguishable by code.
      const conflict: unknown = await repo
        .updateDrug(created.id, { tags: [] }, 0)
        .catch((error: unknown) => error)
      expect(conflict).toBeInstanceOf(RepositoryError)
      expect((conflict as RepositoryError).code).toBe('CONFLICT')
      // The message carries both revisions for diagnostics: the stale
      // token (0) and the stored one (still `token` — the rejected
      // VALIDATION attempt above never advanced it).
      expect((conflict as RepositoryError).message).toContain('revision 0')
      expect((conflict as RepositoryError).message).toContain(`revision ${token}`)
    } finally {
      await db.delete()
    }
  })

  it('two concurrent writers sharing one stale token cannot both commit (one connection)', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Race Probe', synonyms: [] },
        notes: 'original',
      })
      const token = created.revision ?? 0 // 1 — shared by both writers

      // Both writers start from the same token, in one tick: the
      // transaction scope overlaps, so IndexedDB serializes them and the
      // comparison-then-write of each runs as one atomic step.
      const [first, second] = await Promise.allSettled([
        repo.updateDrug(created.id, { tags: ['writer-a'] }, token),
        repo.updateDrug(
          created.id,
          { identifiers: { name: 'Writer B', synonyms: [] } },
          token,
        ),
      ])

      // Exactly one commit succeeded; the other rejected with CONFLICT.
      const settled = [first, second]
      const fulfilled = settled.filter((outcome) => outcome.status === 'fulfilled')
      const rejected = settled.filter((outcome) => outcome.status === 'rejected')
      expect(fulfilled).toHaveLength(1)
      expect(rejected).toHaveLength(1)
      expect(
        (rejected[0] as PromiseRejectedResult & { reason: { code?: string } }).reason?.code,
      ).toBe('CONFLICT')

      // The revision advanced by exactly ONE commit — the loser wrote
      // nothing, not even its token bump.
      const stored = await repo.getDrug(created.id)
      expect(stored?.revision).toBe(token + 1)
      // The stored record is the winner's full state: whichever writer
      // lost contributed nothing.
      expect(stored?.tags).toEqual(first.status === 'fulfilled' ? ['writer-a'] : [])
      expect(stored?.identifiers.name).toBe(
        second.status === 'fulfilled' ? 'Writer B' : 'Race Probe',
      )
    } finally {
      await db.delete()
    }
  })

  it('two connections (two tabs) sharing one stale token cannot both commit', async () => {
    const db = freshDb()
    const dbOther = new SandboxDatabase(db.name)
    try {
      const repo = new DexieDrugRepository(db)
      const repoOther = new DexieDrugRepository(dbOther)
      const created = await repo.createDrug({
        identifiers: { name: 'Two-Tab Probe', synonyms: [] },
        notes: 'original',
      })
      const token = created.revision ?? 0 // both tabs mounted from this state

      // True cross-tab shape: two independent Dexie connections to the
      // same database, both saving from the same stale token.
      const [ours, theirs] = await Promise.allSettled([
        repo.updateDrug(created.id, { tags: ['tab-a'] }, token),
        repoOther.updateDrug(
          created.id,
          { identifiers: { name: 'Tab B', synonyms: [] } },
          token,
        ),
      ])

      const settled = [ours, theirs]
      expect(settled.filter((outcome) => outcome.status === 'fulfilled')).toHaveLength(1)
      const rejected = settled.filter((outcome) => outcome.status === 'rejected')
      expect(rejected).toHaveLength(1)
      expect(
        (rejected[0] as PromiseRejectedResult & { reason: { code?: string } }).reason?.code,
      ).toBe('CONFLICT')

      // Exactly one revision step; the stored record is the winner's.
      const stored = await repo.getDrug(created.id)
      expect(stored?.revision).toBe(token + 1)
      expect(stored?.tags).toEqual(ours.status === 'fulfilled' ? ['tab-a'] : [])
      expect(stored?.identifiers.name).toBe(theirs.status === 'fulfilled' ? 'Tab B' : 'Two-Tab Probe')
    } finally {
      await dbOther.close()
      await db.delete()
    }
  })

  it('a fresh token commits after a conflict, and a successful write advances the token so it can never be replayed', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Retry Probe', synonyms: [] },
        notes: 'original',
      })
      const mounted = created.revision ?? 0 // 1 — this session's token

      // Another session commits first (rename), advancing the revision:
      // this session's token is now genuinely stale.
      await repo.updateDrug(
        created.id,
        { identifiers: { name: 'Retry Probe Renamed', synonyms: [] } },
        mounted,
      )
      await expectRejected(repo.updateDrug(created.id, { tags: ['stale'] }, mounted), 'CONFLICT')

      // Recovery: re-read the record (reload/reopen), take its CURRENT
      // token, re-apply the same edit — the only sanctioned retry, and
      // an explicit user act.
      const fresh = await repo.getDrug(created.id)
      expect(fresh?.revision).toBe(mounted + 1)
      const committed = await repo.updateDrug(
        created.id,
        { tags: ['reapplied'] },
        mounted + 1,
      )
      expect(committed.revision).toBe(mounted + 2)
      expect(committed.tags).toEqual(['reapplied'])
      expect(committed.identifiers.name).toBe('Retry Probe Renamed')

      // Neither the pre-conflict token nor the commit's own token can be
      // replayed afterwards.
      await expectRejected(repo.updateDrug(created.id, { tags: ['replay'] }, mounted), 'CONFLICT')
      await expectRejected(
        repo.updateDrug(created.id, { tags: ['double-spend'] }, mounted + 1),
        'CONFLICT',
      )
      expect((await repo.getDrug(created.id))?.tags).toEqual(['reapplied'])
    } finally {
      await db.delete()
    }
  })

  it('delete → re-create cannot resurrect an old token: the tombstone keeps the sequence monotonic', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Recreate Probe', synonyms: [] },
        notes: 'first life',
      })
      const oldToken = created.revision ?? 0 // 1
      await repo.deleteDrug(created.id, oldToken)

      // A merge import re-creates the SAME id (the only production path
      // that can): the id's revision continues above the tombstone — 2,
      // never restarting at 1.
      const reimported = await repo.importLibrary(
        syntheticNpslText([
          syntheticDrug({ id: created.id, notes: 'second life' }),
        ]),
        { mode: 'merge' },
      )
      expect(reimported.ok).toBe(true)
      const revived = await repo.getDrug(created.id)
      expect(revived?.notes).toBe('second life')
      expect(revived?.revision).toBe(oldToken + 1)

      // The token from the record's FIRST life is rejected — no ABA
      // replay through delete → re-create, even though the row exists
      // again with a valid schema.
      await expectRejected(
        repo.updateDrug(created.id, { notes: 'resurrected edit' }, oldToken),
        'CONFLICT',
      )
      expect((await repo.getDrug(created.id))?.notes).toBe('second life')
    } finally {
      await db.delete()
    }
  })

  it('imports, replaces and restores invalidate every editor token issued before them', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Bulk Probe', synonyms: [] },
        notes: 'original',
      })
      const token = created.revision ?? 0 // 1

      // 1. Merge import over the same id: the row is rewritten, the token
      //    issued before the import must conflict.
      const merged = await repo.importLibrary(
        syntheticNpslText([syntheticDrug({ id: created.id, notes: 'merged' })]),
        { mode: 'merge' },
      )
      expect(merged.ok).toBe(true)
      await expectRejected(repo.updateDrug(created.id, { tags: ['stale'] }, token), 'CONFLICT')
      const afterMerge = await repo.getDrug(created.id)
      expect(afterMerge?.notes).toBe('merged')

      // 2. Replace library (same id survives): same invalidation.
      await repo.replaceLibrary(
        syntheticLibrary([syntheticDrug({ id: created.id, notes: 'replaced' })]),
      )
      const afterReplace = await repo.getDrug(created.id)
      expect(afterReplace?.notes).toBe('replaced')
      const tokenAfterReplace = afterReplace?.revision ?? 0

      // 3. Recovery-archive restore: the archive carries the replaced
      //    row verbatim; committing it rewrites the row and invalidates
      //    the token issued before the restore, while a fresh read shows
      //    the archive's own data.
      const archive = await repo.exportRecoveryArchive()
      expect(archive.ok).toBe(true)
      if (!archive.ok) return
      const restored = await repo.restoreRecoveryArchive(archive.text)
      expect(restored.ok).toBe(true)
      await expectRejected(
        repo.updateDrug(created.id, { tags: ['stale'] }, tokenAfterReplace),
        'CONFLICT',
      )
      const afterRestore = await repo.getDrug(created.id)
      expect(afterRestore?.notes).toBe('replaced') // the archive's verbatim row
      expect(afterRestore?.revision).toBe(tokenAfterReplace + 1)
    } finally {
      await db.delete()
    }
  })

  it('the token lives only in the revisions table: never in a drug row, an NPSL export, or an imported file', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Token-Boundary Probe', synonyms: [] },
        notes: 'original',
      })
      await repo.updateDrug(created.id, { tags: ['edited'] }, created.revision ?? 0)

      // Rows never carry the key — the token is beside them, so every
      // row-level byte contract is untouched.
      const raw = (await db.drugs.get(created.id)) as unknown as Record<string, unknown>
      expect(Object.keys(raw)).not.toContain('revision')

      // Exports never carry it either (round-trip identity).
      const exported = await repo.exportLibrary()
      expect(exported.drugs[0]?.revision).toBeUndefined()
      const text = serializeNpslDocument(toNpslDocument(exported))
      expect(text).not.toContain('"revision"')

      // A hand-edited NPSL file smuggling a `revision` key cannot set the
      // token: the key is dropped at the import boundary and the table
      // stays authoritative (the import itself assigns revision 1).
      const db2 = freshDb()
      try {
        const repo2 = new DexieDrugRepository(db2)
        const report = await repo2.importLibrary(
          syntheticNpslText([{ ...syntheticDrug(), revision: 7 }]),
          { mode: 'merge' },
        )
        expect(report.ok).toBe(true)
        const raw2 = (await db2.drugs.get('fixture-drug-1')) as unknown as Record<string, unknown>
        expect(Object.keys(raw2)).not.toContain('revision')
        expect((await repo2.getDrug('fixture-drug-1'))?.revision).toBe(1)
      } finally {
        await db2.delete()
      }
    } finally {
      await db.delete()
    }
  })

  it('hydration attaches the stored token: 0 for a never-revised record, the entry value afterwards', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      // Raw-seeded row: never written under the token scheme → 0.
      await db.drugs.put(toRecord(syntheticDrug()))
      expect((await repo.getDrug('fixture-drug-1'))?.revision).toBe(0)
      expect((await repo.getAllDrugs()).drugs[0]?.revision).toBe(0)

      // First edit: 0 → 1, visible to the next hydration.
      await repo.updateDrug('fixture-drug-1', { tags: ['first'] }, 0)
      expect((await repo.getDrug('fixture-drug-1'))?.revision).toBe(1)
      expect((await repo.getAllDrugs()).drugs[0]?.revision).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('revision-guarded delete: a stale delete is rejected atomically — the record, its science and the metadata stay byte-identical', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      // A record carrying scientific values, provenance and an external
      // source identity — everything a careless delete could destroy.
      const created = await repo.createDrug({
        identifiers: { name: 'Delete Guard Probe', synonyms: ['DGP'] },
        targets: [
          {
            name: 'DGP-R1',
            kd: {
              value: 4.2,
              unit: 'nM',
              provenance: {
                type: 'literature',
                source: 'Synthetic test source',
                citation: 'Invented for tests, 2026',
              },
            },
            sourceReferences: [
              { source: 'chembl', sourceName: 'ChEMBL', sourceTargetId: 'CHEMBL99991001' },
            ],
          },
        ],
        notes: FIXTURE_NOTE,
      })
      const staleToken = created.revision ?? 0 // 1

      // Another session commits an edit — the record is now at revision 2.
      const winner = await repo.updateDrug(created.id, { notes: 'winner edit' }, staleToken)
      expect(winner.revision).toBe(2)

      // Byte-level snapshot of the winning state, across every store the
      // rejected deletion could conceivably have touched.
      const rowAfterWinner = structuredClone(await db.drugs.get(created.id))
      const revisionAfterWinner = structuredClone(await db.revisions.get(created.id))
      const metaAfterWinner = structuredClone((await db.meta.toArray())[0])

      // The stale page's delete (based on revision 1) is rejected inside
      // the deletion's own transaction — nothing happens first.
      await expectRejected(repo.deleteDrug(created.id, staleToken), 'CONFLICT')

      // Nothing moved anywhere: row (name, values, provenance, source
      // references), revision entry and library metadata byte-identical.
      expect(await db.drugs.get(created.id)).toEqual(rowAfterWinner)
      expect(await db.revisions.get(created.id)).toEqual(revisionAfterWinner)
      expect((await db.meta.toArray())[0]).toEqual(metaAfterWinner)
      const stored = await repo.getDrug(created.id)
      expect(stored?.identifiers.name).toBe('Delete Guard Probe')
      expect(stored?.targets[0]?.kd).toEqual({
        value: 4.2,
        unit: 'nM',
        provenance: {
          type: 'literature',
          source: 'Synthetic test source',
          citation: 'Invented for tests, 2026',
        },
      })
      expect(stored?.targets[0]?.sourceReferences?.[0]).toEqual({
        source: 'chembl',
        sourceName: 'ChEMBL',
        sourceTargetId: 'CHEMBL99991001',
      })
      expect(stored?.revision).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('delete with the CURRENT revision succeeds; the tombstone is kept and deliberately NOT advanced', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Delete Success Probe', synonyms: [] },
        notes: 'to be deleted',
      })
      const token = created.revision ?? 0 // 1

      await repo.deleteDrug(created.id, token)
      expect(await db.drugs.count()).toBe(0)

      // Documented decision (ADR-21): the tombstone stays at exactly the
      // last committed revision — a delete is the absence of data, not a
      // content mutation, and with the row gone every stale action
      // already fails NOT_FOUND, so advancing would add no safety.
      expect((await db.revisions.get(created.id))?.revision).toBe(token)

      // The guard never masks "already gone": repeat deletes fail
      // NOT_FOUND regardless of the token — and a stale save against the
      // deleted row is NOT_FOUND too, never a false success.
      await expectRejected(repo.deleteDrug(created.id, token), 'NOT_FOUND')
      await expectRejected(repo.deleteDrug(created.id, token + 1), 'NOT_FOUND')
      await expectRejected(repo.updateDrug(created.id, { tags: ['x'] }, token), 'NOT_FOUND')
    } finally {
      await db.delete()
    }
  })

  it('delete → re-create: every pre-delete token (edit AND delete) is invalid forever', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Delete Recreate Probe', synonyms: [] },
        notes: 'first life',
      })
      const oldToken = created.revision ?? 0 // 1
      await repo.deleteDrug(created.id, oldToken)

      // A merge import re-creates the SAME id (the only production path
      // that can): the revision continues above the tombstone — 2.
      const report = await repo.importLibrary(
        syntheticNpslText([syntheticDrug({ id: created.id, notes: 'second life' })]),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(true)
      expect((await repo.getDrug(created.id))?.revision).toBe(oldToken + 1)

      // The old token can neither WRITE nor DELETE the new record.
      await expectRejected(repo.updateDrug(created.id, { tags: ['stale'] }, oldToken), 'CONFLICT')
      await expectRejected(repo.deleteDrug(created.id, oldToken), 'CONFLICT')

      // The CURRENT token deletes normally — the guard is a token check,
      // not a lock against deletion itself.
      await repo.deleteDrug(created.id, oldToken + 1)
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })

  it('two concurrent deletion attempts cannot both report success (one connection)', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Concurrent Delete Probe', synonyms: [] },
        notes: 'original',
      })
      const token = created.revision ?? 0

      // Both attempts hold the SAME valid token; the deletion
      // transactions serialize, so the second re-reads the post-delete
      // state inside its own transaction.
      const results = await Promise.allSettled([
        repo.deleteDrug(created.id, token),
        repo.deleteDrug(created.id, token),
      ])
      expect(results.filter((outcome) => outcome.status === 'fulfilled')).toHaveLength(1)
      const rejected = results.filter((outcome) => outcome.status === 'rejected')
      expect(rejected).toHaveLength(1)
      expect(
        (rejected[0] as PromiseRejectedResult & { reason: { code?: string } }).reason?.code,
      ).toBe('NOT_FOUND')
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })

  it('two connections (two tabs) attempting the same delete: exactly one succeeds', async () => {
    const db = freshDb()
    const dbOther = new SandboxDatabase(db.name)
    try {
      const repo = new DexieDrugRepository(db)
      const repoOther = new DexieDrugRepository(dbOther)
      const created = await repo.createDrug({
        identifiers: { name: 'Two-Tab Delete Probe', synonyms: [] },
        notes: 'original',
      })
      const token = created.revision ?? 0 // both tabs reviewed this state

      const results = await Promise.allSettled([
        repo.deleteDrug(created.id, token),
        repoOther.deleteDrug(created.id, token),
      ])
      expect(results.filter((outcome) => outcome.status === 'fulfilled')).toHaveLength(1)
      const rejected = results.filter((outcome) => outcome.status === 'rejected')
      expect(rejected).toHaveLength(1)
      expect(
        (rejected[0] as PromiseRejectedResult & { reason: { code?: string } }).reason?.code,
      ).toBe('NOT_FOUND')
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await dbOther.close()
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — library metadata', () => {
  it('creates one documented default entry on first run', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const first = await repo.getLibraryMetadata()
      const second = await repo.getLibraryMetadata()
      expect(first.id).toBe('local-library')
      expect(first.dataStatus).toBe('unspecified') // empty: nothing claimed
      expect(second).toEqual(first)
      expect(await db.meta.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('CRUD stamps library updatedAt but never createdAt', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.meta.put({
        id: 'local-library',
        name: 'L',
        createdAt: '2020-01-01T00:00:00.000Z',
        updatedAt: '2020-01-01T00:00:00.000Z',
        dataStatus: 'unspecified',
      })
      await repo.createDrug({ identifiers: { name: 'Fixture Compound E', synonyms: [] } })
      const meta = await repo.getLibraryMetadata()
      expect(meta.createdAt).toBe('2020-01-01T00:00:00.000Z')
      expect(meta.updatedAt).not.toBe('2020-01-01T00:00:00.000Z')
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — quarantine (never silently empty the DB)', () => {
  it('reports invalid records and keeps them stored untouched', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      await db.drugs.put({ id: 'bad-1', origin: 'bogus' } as never)

      const loaded = await repo.getAllDrugs()
      expect(loaded.drugs.map((d) => d.id)).toEqual(['fixture-drug-1'])
      expect(loaded.quarantine).toHaveLength(1)
      expect(loaded.quarantine[0]?.id).toBe('bad-1')
      expect(loaded.quarantine[0]?.errors.length).toBeGreaterThan(0)
      expect(loaded.quarantine[0]?.record).toMatchObject({ id: 'bad-1' })

      // Still stored — hydration never deletes.
      expect(await db.drugs.count()).toBe(2)
      // Reading it individually fails loudly instead of returning garbage.
      await expectRejected(repo.getDrug('bad-1'), 'VALIDATION')
      // Exports contain only readable records; the broken one stays put.
      const exported = await repo.exportLibrary()
      expect(exported.drugs).toHaveLength(1)
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — replaceLibrary (atomic, all-or-nothing)', () => {
  it('replaces drugs and metadata wholesale', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      await repo.replaceLibrary(syntheticLibrary([syntheticDrugB()]))
      const list = await repo.getAllDrugs()
      expect(list.drugs.map((d) => d.id)).toEqual(['fixture-drug-2'])
      expect((await repo.getLibraryMetadata()).name).toBe('Synthetic fixture library')
    } finally {
      await db.delete()
    }
  })

  it('rejects duplicate ids inside the transaction — current data survives', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      await db.meta.put({
        id: 'local-library',
        name: 'Original',
        createdAt: '2020-01-01T00:00:00.000Z',
        updatedAt: '2020-01-01T00:00:00.000Z',
        dataStatus: 'unspecified',
      })

      await expectRejected(
        repo.replaceLibrary(syntheticLibrary([syntheticDrugB(), syntheticDrugB()])),
        'VALIDATION',
      )

      // Nothing was cleared, nothing was written.
      expect((await repo.getDrug('fixture-drug-1'))?.identifiers.name).toBe('Fixture Compound A')
      expect(await db.drugs.count()).toBe(1)
      expect((await repo.getLibraryMetadata()).name).toBe('Original')
    } finally {
      await db.delete()
    }
  })

  it('rejects an invalid drug before the first write', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const broken = syntheticDrug({ id: 'fixture-drug-broken', identifiers: { name: '', synonyms: [] } })
      await expectRejected(repo.replaceLibrary(syntheticLibrary([broken])), 'VALIDATION')
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — importLibrary', () => {
  it('returns PARSE errors without opening a write transaction', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const report = await repo.importLibrary('{broken', { mode: 'merge' })
      expect(report.ok).toBe(false)
      if (!report.ok) expect(report.errors[0]?.code).toBe('PARSE')
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('rolls back: schema-invalid files change nothing', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const broken = syntheticDrug({ id: 'fixture-drug-broken' }) as unknown as Record<string, unknown>
      delete broken['identifiers']
      const text = JSON.stringify({
        formatVersion: '1.0.0',
        schemaVersion: '1.0.0',
        libraryMetadata: syntheticMetadata(),
        drugs: [syntheticDrugB(), broken],
      })
      const report = await repo.importLibrary(text, { mode: 'replace' })
      expect(report.ok).toBe(false)
      if (!report.ok) expect(report.errors[0]?.code).toBe('SCHEMA')
      // The valid drug in the same file was not committed either.
      expect((await repo.getDrug('fixture-drug-1'))?.identifiers.name).toBe('Fixture Compound A')
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('rolls back: duplicate ids are validated inside the transaction', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const report = await repo.importLibrary(
        syntheticNpslText([syntheticDrugB(), syntheticDrugB()]),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(false)
      if (!report.ok) expect(report.errors.map((e) => e.code)).toEqual(['DUPLICATE_ID'])
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('rolls back: duplicate target ids inside one drug leave every stored row byte-identical', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      await db.meta.put({
        id: 'local-library',
        name: 'Original',
        createdAt: '2020-01-01T00:00:00.000Z',
        updatedAt: '2020-01-01T00:00:00.000Z',
        dataStatus: 'unspecified',
      })
      const rowsBefore = structuredClone(await db.drugs.toArray())
      const metaBefore = structuredClone((await db.meta.toArray())[0])

      // Mixed document: one perfectly valid, new record plus one whose
      // two targets collide on `fixture-target-1` — partial application
      // would have added the valid one (audit DI-02).
      const donor = syntheticDrug().targets
      const invalid = syntheticDrug({
        id: 'fixture-drug-3',
        identifiers: { name: 'Fixture Compound C', synonyms: [] },
        targets: [donor[0]!, { ...donor[1]!, id: donor[0]!.id }],
      })
      const report = await repo.importLibrary(
        syntheticNpslText([syntheticDrugB(), invalid]),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(false)
      if (!report.ok) {
        expect(report.errors.map((e) => e.code)).toEqual(['DUPLICATE_ID'])
        expect(report.errors[0]?.message).toContain('fixture-target-1')
      }

      // Zero persistent mutation: raw rows byte-identical (target-level
      // notes and whole parameter provenance included), library metadata
      // untouched, and the valid record from the rejected file absent.
      expect(await db.drugs.toArray()).toEqual(rowsBefore)
      expect((await db.meta.toArray())[0]).toEqual(metaBefore)
      expect(await db.drugs.count()).toBe(1)
      const stored = await db.drugs.get('fixture-drug-1')
      expect(stored?.targets[0]?.kd?.provenance).toEqual({
        type: 'literature',
        source: 'Synthetic fixture source',
        citation: 'Invented for tests, 2026',
      })
      expect(stored?.targets[0]?.notes).toBe(FIXTURE_NOTE)
      expect(await db.drugs.get('fixture-drug-2')).toBeUndefined()
    } finally {
      await db.delete()
    }
  })

  it('merge: updates matching ids, adds new ones, preserves file-declared origin', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      // The file declares an origin of its own — import must not rewrite it.
      const incoming = [
        { ...syntheticDrug(), notes: 'updated by import' },
        { ...syntheticDrugB(), origin: 'built-in-demo' as const },
      ]
      const report = await repo.importLibrary(syntheticNpslText(incoming), { mode: 'merge' })
      expect(report.ok).toBe(true)
      if (report.ok) {
        expect(report).toMatchObject({ total: 2, created: 1, updated: 1 })
        expect(report.warnings).toEqual([])
      }
      expect((await repo.getDrug('fixture-drug-1'))?.notes).toBe('updated by import')
      expect((await repo.getDrug('fixture-drug-2'))?.origin).toBe('built-in-demo')
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('merge: does not stamp library metadata (CRUD alone does)', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.meta.put({
        id: 'local-library',
        name: 'Original',
        createdAt: '2020-01-01T00:00:00.000Z',
        updatedAt: '2020-01-01T00:00:00.000Z',
        dataStatus: 'unspecified',
      })
      const report = await repo.importLibrary(syntheticNpslText([syntheticDrug()]), {
        mode: 'merge',
      })
      expect(report.ok).toBe(true)
      const meta = await repo.getLibraryMetadata()
      expect(meta.updatedAt).toBe('2020-01-01T00:00:00.000Z')
      expect(meta.name).toBe('Original')
    } finally {
      await db.delete()
    }
  })

  it('replace: the file becomes the library (drugs and metadata)', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const report = await repo.importLibrary(syntheticNpslText([syntheticDrugB()]), {
        mode: 'replace',
      })
      expect(report.ok).toBe(true)
      const list = await repo.getAllDrugs()
      expect(list.drugs.map((d) => d.id)).toEqual(['fixture-drug-2'])
      expect((await repo.getLibraryMetadata()).name).toBe('Synthetic fixture library')
    } finally {
      await db.delete()
    }
  })

  it('propagates semantic warnings (duplicate names) in the report', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const sameName = syntheticDrug({ id: 'fixture-drug-3' })
      const report = await repo.importLibrary(syntheticNpslText([syntheticDrug(), sameName]), {
        mode: 'merge',
      })
      expect(report.ok).toBe(true)
      if (report.ok) expect(report.warnings.map((w) => w.code)).toContain('DUPLICATE_NAME')
    } finally {
      await db.delete()
    }
  })
})

// ---------------------------------------------------------------------------
// Phase 18I.1: target source-reference uniqueness — one reference per exact
// source identifier, enforced at the shared schema boundary and exercised
// through the real write/read paths. Synthetic test data only.
// ---------------------------------------------------------------------------

const DUP_REF_A = { source: 'chembl', sourceName: 'ChEMBL', sourceTargetId: 'CHEMBL99991001' }
const DUP_REF_B = { source: 'chembl', sourceName: 'ChEMBL', sourceTargetId: 'CHEMBL99991002' }

describe('DexieDrugRepository — target source-reference uniqueness (18I.1)', () => {
  it('rejects duplicate source references on create, before any write', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const attempt = repo.createDrug({
        identifiers: { name: 'Fixture Compound D', synonyms: ['FFD'] },
        targets: [
          {
            name: 'TEST-R',
            kd: { value: 5, unit: 'nM', provenance: { type: 'user' } },
            sourceReferences: [DUP_REF_A, DUP_REF_B],
          },
        ],
      })
      await expect(attempt).rejects.toMatchObject({ code: 'VALIDATION' })
      // The error names the exact duplicate path, not merely "invalid".
      await expect(attempt).rejects.toThrow('targets.0.sourceReferences.1.source')
      expect(await db.drugs.count()).toBe(0)
    } finally {
      await db.delete()
    }
  })

  it('rejects duplicate source references on update, keeping the stored row untouched', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound E', synonyms: [] },
        targets: [{ name: 'TEST-R', kd: { value: 5, unit: 'nM', provenance: { type: 'user' } } }],
      })
      const stored = structuredClone(await db.drugs.get(created.id))
      const attempt = repo.updateDrug(
        created.id,
        {
          targets: [
            {
              name: 'TEST-R',
              kd: { value: 5, unit: 'nM', provenance: { type: 'user' } },
              // Even an IDENTICAL duplicate is malformed — never deduplicated.
              sourceReferences: [DUP_REF_A, { ...DUP_REF_A }],
            },
          ],
        },
        created.revision ?? 0,
      )
      // VALIDATION is its own failure code — distinct from CONFLICT — and,
      // like it, aborts without touching the stored row.
      await expect(attempt).rejects.toMatchObject({ code: 'VALIDATION' })
      expect(await db.drugs.get(created.id)).toEqual(stored)
      // Nor does a rejected write advance the revision token.
      expect(await db.revisions.get(created.id)).toEqual({
        id: created.id,
        revision: created.revision,
      })
    } finally {
      await db.delete()
    }
  })

  it('rolls back a transactional import: a duplicate-reference record writes nothing', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const rowsBefore = structuredClone(await db.drugs.toArray())

      const invalid = syntheticDrug({
        id: 'fixture-drug-3',
        identifiers: { name: 'Fixture Compound C', synonyms: [] },
      }) as unknown as Record<string, unknown>
      const targets = invalid['targets'] as Record<string, unknown>[]
      const target = targets[0]
      if (target === undefined) throw new Error('fixture needs a target')
      target['sourceReferences'] = [DUP_REF_A, DUP_REF_B]

      // Mixed document: a perfectly valid sibling plus the invalid record.
      const report = await repo.importLibrary(
        JSON.stringify({
          formatVersion: '1.0.0',
          schemaVersion: '1.0.0',
          libraryMetadata: syntheticMetadata(),
          drugs: [syntheticDrugB(), invalid],
        }),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(false)
      if (!report.ok) {
        expect(report.errors[0]?.code).toBe('SCHEMA')
        // The structured issue path pinpoints the duplicate entry.
        expect(report.errors[0]?.path).toBe('drugs.1.targets.0.sourceReferences.1.source')
      }
      // Zero persistent mutation — the valid sibling was not committed.
      expect(await db.drugs.toArray()).toEqual(rowsBefore)
      expect(await db.drugs.get('fixture-drug-2')).toBeUndefined()
    } finally {
      await db.delete()
    }
  })

  it('quarantines a stored duplicate-reference row without mutation; valid rows stay usable', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))

      const record = toRecord(
        syntheticDrug({
          id: 'fixture-drug-dup',
          identifiers: { name: 'Fixture Compound X', synonyms: [] },
        }),
      )
      const target = record.targets[0]
      if (target === undefined) throw new Error('fixture needs a target')
      const malformed = {
        ...record,
        targets: [{ ...target, futureTargetField: 'kept', sourceReferences: [DUP_REF_A, DUP_REF_B] }],
      }
      await db.drugs.put(malformed)
      const before = structuredClone(await db.drugs.get(record.id))

      const loaded = await repo.getAllDrugs()
      // The valid row stays readable next to the quarantined one.
      expect(loaded.drugs.map((d) => d.id)).toEqual(['fixture-drug-1'])
      expect(loaded.quarantine).toHaveLength(1)
      expect(loaded.quarantine[0]?.id).toBe(record.id)
      expect(loaded.quarantine[0]?.errors.join(' ')).toContain('duplicate source reference')

      // Quarantine never deletes, repairs or rewrites: the raw row —
      // duplicate references and the unknown field included — is unchanged.
      expect(await db.drugs.get(record.id)).toEqual(before)
      expect(before).toEqual(malformed)
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })
})

// ---------------------------------------------------------------------------
// Extension fields: the loose-schema contract exercised through the real
// repository path (file → validation → transaction → storage → hydration →
// export → re-import). Synthetic test data only — never pharmacological
// information.
// ---------------------------------------------------------------------------

/**
 * A synthetic NPSL file whose record carries unknown extension fields at
 * every nesting level the schema accepts, optionally with extensions on the
 * library metadata and the envelope itself.
 */
const EXTENSION_DRUG = {
  id: 'fixture-drug-1',
  origin: 'user',
  identifiers: {
    name: 'Fixture Compound A',
    synonyms: ['Synthetic'],
    identifierExtension: 'id-ext',
  },
  tags: ['fixture'],
  rootExtension: { nested: 'root-ext' },
  targets: [
    {
      id: 'fixture-target-1',
      name: 'TEST-R',
      targetExtension: 'target-ext',
      kd: {
        value: 12.4,
        unit: 'nM',
        parameterExtension: 'param-ext',
        provenance: {
          type: 'literature',
          source: 'Synthetic fixture source',
          citation: 'Invented for tests, 2026',
          provenanceExtension: 'prov-ext',
        },
      },
    },
  ],
  pharmacokinetics: {
    pkExtension: 'pk-ext',
    halfLife: {
      value: 8,
      unit: 'h',
      provenance: { type: 'user', recordedAt: '2026-01-01T00:00:00.000Z' },
    },
  },
  notes: 'Synthetic fixture — not pharmacological information.',
  createdAt: '2026-01-01T00:00:00.000Z',
  updatedAt: '2026-01-01T00:00:00.000Z',
}

function extendedNpslText(
  drugs: readonly unknown[],
  metadataExtras: Record<string, unknown> = {},
  envelopeExtras: Record<string, unknown> = {},
): string {
  return JSON.stringify({
    formatVersion: '1.0.0',
    schemaVersion: '1.0.0',
    libraryMetadata: {
      id: 'fixture-library',
      name: 'Synthetic fixture library',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:00.000Z',
      dataStatus: 'example',
      ...metadataExtras,
    },
    drugs,
    ...envelopeExtras,
  })
}

/** Every extension level a preserved record must expose. */
function expectDrugExtensions(drug: unknown): void {
  expect(fieldAt(drug, 'rootExtension')).toEqual({ nested: 'root-ext' })
  expect(fieldAt(drug, 'identifiers', 'identifierExtension')).toBe('id-ext')
  expect(fieldAt(drug, 'targets', '0', 'targetExtension')).toBe('target-ext')
  expect(fieldAt(drug, 'targets', '0', 'kd', 'parameterExtension')).toBe('param-ext')
  expect(fieldAt(drug, 'targets', '0', 'kd', 'provenance', 'provenanceExtension')).toBe('prov-ext')
  expect(fieldAt(drug, 'pharmacokinetics', 'pkExtension')).toBe('pk-ext')
  // Known scientific values ride along untouched alongside the extensions.
  expect(fieldAt(drug, 'targets', '0', 'kd', 'value')).toBe(12.4)
  expect(fieldAt(drug, 'targets', '0', 'kd', 'unit')).toBe('nM')
}

describe('DexieDrugRepository — extension fields (unknown-field preservation)', () => {
  it('replace import carries extensions through storage, hydration, metadata and export', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const report = await repo.importLibrary(
        extendedNpslText([EXTENSION_DRUG], { customMetadataField: 'meta-ext' }),
        { mode: 'replace' },
      )
      expect(report.ok).toBe(true)

      // 1. storage
      const stored: unknown = await db.drugs.get('fixture-drug-1')
      expect(stored).toBeDefined()
      expectDrugExtensions(stored)

      // 2. hydration (domain objects carry the loose parse result)
      const loaded = await repo.getAllDrugs()
      expect(loaded.quarantine).toEqual([])
      expect(loaded.drugs).toHaveLength(1)
      expectDrugExtensions(loaded.drugs[0])

      // 3. library metadata extension (replace stores resolved metadata)
      const metadata: unknown = await repo.getLibraryMetadata()
      expect(fieldAt(metadata, 'customMetadataField')).toBe('meta-ext')
      expect(fieldAt(metadata, 'name')).toBe('Synthetic fixture library')

      // 4. export
      const exported = await repo.exportLibrary()
      expectDrugExtensions(exported.drugs[0])
      expect(fieldAt(exported.metadata, 'customMetadataField')).toBe('meta-ext')
    } finally {
      await db.delete()
    }
  })

  it('merge import of a new id preserves extensions and does not touch library metadata', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const metadataBefore: unknown = await repo.getLibraryMetadata()
      const report = await repo.importLibrary(
        extendedNpslText([EXTENSION_DRUG], { customMetadataField: 'file-meta' }),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(true)
      if (report.ok) expect(report).toMatchObject({ created: 1, updated: 0 })

      const stored: unknown = await db.drugs.get('fixture-drug-1')
      expectDrugExtensions(stored)

      // Merge keeps the current library metadata (established contract) —
      // the file's metadata (known *and* extension fields) is not adopted.
      const metadataAfter: unknown = await repo.getLibraryMetadata()
      expect(metadataAfter).toEqual(metadataBefore)
      expect(fieldAt(metadataAfter, 'customMetadataField')).toBeUndefined()

      // The extensions also survive a storage→domain→export crossing.
      const exported = await repo.exportLibrary()
      expectDrugExtensions(exported.drugs[0])
    } finally {
      await db.delete()
    }
  })

  it('merge of an existing id: incoming wins a key collision, stored-only extensions are kept', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      // A stored record that already carries extensions.
      await db.drugs.put({
        ...toRecord(syntheticDrug()),
        futureField: 'stored',
        onlyStored: 'keep-me',
      } as never)
      const incoming = {
        ...EXTENSION_DRUG,
        futureField: 'incoming',
        onlyIncoming: 'added',
        notes: 'updated by merge',
      }
      const report = await repo.importLibrary(extendedNpslText([incoming]), { mode: 'merge' })
      expect(report.ok).toBe(true)
      if (report.ok) expect(report).toMatchObject({ updated: 1, created: 0 })

      const stored: unknown = await db.drugs.get('fixture-drug-1')
      // Deterministic collision policy: the incoming file wins.
      expect(fieldAt(stored, 'futureField')).toBe('incoming')
      // Extensions the file never mentioned are not silently discarded.
      expect(fieldAt(stored, 'onlyStored')).toBe('keep-me')
      // Extensions only the file has are added.
      expect(fieldAt(stored, 'onlyIncoming')).toBe('added')
      // Known fields are governed by the file.
      expect(fieldAt(stored, 'notes')).toBe('updated by merge')
      // Every level of extension carried by the incoming file survives.
      expectDrugExtensions(stored)
    } finally {
      await db.delete()
    }
  })

  it('editing an unrelated known field keeps extensions at every level', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const imported = await repo.importLibrary(extendedNpslText([EXTENSION_DRUG]), {
        mode: 'replace',
      })
      expect(imported.ok).toBe(true)

      // The replace import advanced the id's revision (phase 20), so the
      // first post-import edit carries the token hydration attaches to it.
      const updated = await repo.updateDrug('fixture-drug-1', { notes: 'edited' }, 1)
      expect(updated.notes).toBe('edited')
      expectDrugExtensions(updated)

      const stored: unknown = await db.drugs.get('fixture-drug-1')
      expectDrugExtensions(stored)
      expect(fieldAt(stored, 'notes')).toBe('edited')
    } finally {
      await db.delete()
    }
  })

  it('export → re-import → export preserves accepted extensions', async () => {
    const dbA = freshDb()
    const dbB = freshDb()
    try {
      const repoA = new DexieDrugRepository(dbA)
      const first = await repoA.importLibrary(
        extendedNpslText([EXTENSION_DRUG], { customMetadataField: 'meta-ext' }),
        { mode: 'replace' },
      )
      expect(first.ok).toBe(true)
      const text1 = serializeNpslDocument(toNpslDocument(await repoA.exportLibrary()))

      const repoB = new DexieDrugRepository(dbB)
      const second = await repoB.importLibrary(text1, { mode: 'replace' })
      expect(second.ok).toBe(true)
      const export2 = await repoB.exportLibrary()
      const text2 = serializeNpslDocument(toNpslDocument(export2))

      // The re-imported library round-trips to an identical envelope —
      // extensions at every level included.
      expectDrugExtensions(export2.drugs[0])
      expect(fieldAt(export2.metadata, 'customMetadataField')).toBe('meta-ext')
      expect(JSON.parse(text2)).toEqual(JSON.parse(text1))
    } finally {
      await dbA.delete()
      await dbB.delete()
    }
  })

  it('a failed import leaves existing records and their extensions untouched', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const first = await repo.importLibrary(extendedNpslText([EXTENSION_DRUG]), {
        mode: 'replace',
      })
      expect(first.ok).toBe(true)

      // Duplicate id inside the file → blocking error → rollback.
      const failed = await repo.importLibrary(
        extendedNpslText([EXTENSION_DRUG, EXTENSION_DRUG]),
        { mode: 'replace' },
      )
      expect(failed.ok).toBe(false)

      const stored: unknown = await db.drugs.get('fixture-drug-1')
      expectDrugExtensions(stored)
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('reports unknown envelope fields as a non-blocking warning', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const report = await repo.importLibrary(
        extendedNpslText([EXTENSION_DRUG], {}, { futureEnvelopeField: { x: 1 } }),
        { mode: 'replace' },
      )
      expect(report.ok).toBe(true)
      if (report.ok) {
        const warning = report.warnings.find((w) => w.code === 'ENVELOPE_FIELDS_DROPPED')
        expect(warning).toBeDefined()
        expect(warning?.message).toContain('futureEnvelopeField')
      }
      // The warning never blocks: the record is committed as usual.
      expect(await db.drugs.count()).toBe(1)
      expectDrugExtensions(await db.drugs.get('fixture-drug-1'))
    } finally {
      await db.delete()
    }
  })
})

describe('DexieDrugRepository — round trip and reload', () => {
  it('export → NPSL → import → export is identity (metadata, origin, provenance)', async () => {
    const dbA = freshDb()
    const dbB = freshDb()
    try {
      const repoA = new DexieDrugRepository(dbA)
      await repoA.replaceLibrary(syntheticLibrary([syntheticDrug(), syntheticDrugB()]))
      const original = await repoA.exportLibrary()

      const text = serializeNpslDocument(toNpslDocument(original))

      const repoB = new DexieDrugRepository(dbB)
      const report = await repoB.importLibrary(text, { mode: 'replace' })
      expect(report.ok).toBe(true)
      const reimported = await repoB.exportLibrary()

      expect(reimported).toEqual(original)
      // Provenance triples survived whole.
      expect(reimported.drugs[0]?.targets[0]?.kd?.provenance).toEqual(
        original.drugs[0]?.targets[0]?.kd?.provenance,
      )
      expect(reimported.drugs[1]?.origin).toBe(original.drugs[1]?.origin)
    } finally {
      await dbA.delete()
      await dbB.delete()
    }
  })

  it('data survives close/reopen (the reload case)', async () => {
    const name = `repo-test-reload-${Date.now()}`
    const first = new SandboxDatabase(name)
    try {
      const repo = new DexieDrugRepository(first)
      const created = await repo.createDrug({
        identifiers: { name: 'Fixture Compound R', synonyms: [] },
        notes: 'Synthetic test fixture — not pharmacological information.',
      })
      first.close()

      const second = new SandboxDatabase(name)
      try {
        const repo2 = new DexieDrugRepository(second)
        expect((await repo2.getDrug(created.id))?.identifiers.name).toBe('Fixture Compound R')
        expect((await repo2.getAllDrugs()).drugs).toHaveLength(1)
      } finally {
        await second.delete()
      }
    } finally {
      await first.close()
    }
  })
})

describe('RepositoryError', () => {
  it('is a typed Error (name and code)', () => {
    const error = new RepositoryError('NOT_FOUND', 'gone')
    expect(error).toBeInstanceOf(Error)
    expect(error.name).toBe('RepositoryError')
    expect(error.code).toBe('NOT_FOUND')
    expect(error.message).toBe('gone')
  })
})

/**
 * Negative-zero NPSL preservation (data-integrity audit DI-04). The
 * document text below is a hand-written template literal: the numeric
 * token `-0` appears verbatim — never built through `JSON.stringify`,
 * which would canonicalize `-0` to `0` before the fixture reached the
 * implementation. Sign assertions use `Object.is`. Synthetic data only.
 */
const NEG_ZERO_NPSL_TEXT = `{
  "formatVersion": "1.0.0",
  "schemaVersion": "1.0.0",
  "libraryMetadata": {
    "id": "fixture-library",
    "name": "Synthetic negative-zero library",
    "createdAt": "2026-01-01T00:00:00.000Z",
    "updatedAt": "2026-01-01T00:00:00.000Z",
    "dataStatus": "example"
  },
  "drugs": [
    {
      "id": "negzero-drug-1",
      "origin": "imported",
      "identifiers": {
        "name": "Synthetic Negative-Zero Fixture",
        "synonyms": [],
        "description": "Synthetic string containing 0 and -0 tokens."
      },
      "tags": [],
      "targets": [
        {
          "id": "negzero-target-1",
          "name": "NZ-R",
          "kd": {
            "value": -0,
            "unit": "nM",
            "syntheticExtension": "neg-zero-ext",
            "provenance": {
              "type": "literature",
              "source": "Synthetic fixture source",
              "citation": "Invented for tests, 2026",
              "syntheticProvenanceExtension": "neg-zero-prov-ext"
            }
          }
        }
      ],
      "pharmacokinetics": {
        "halfLife": {
          "value": -0,
          "unit": "h",
          "provenance": { "type": "user", "recordedAt": "2026-01-01T00:00:00.000Z" }
        }
      }
    }
  ]
}`

describe('DexieDrugRepository — negative-zero NPSL preservation (audit DI-04)', () => {
  it('imports literal -0 tokens, exports them verbatim and re-imports them exactly', async () => {
    const dbA = freshDb()
    const dbB = freshDb()
    try {
      const repoA = new DexieDrugRepository(dbA)
      const report = await repoA.importLibrary(NEG_ZERO_NPSL_TEXT, { mode: 'replace' })
      expect(report.ok).toBe(true)

      // Raw stored row — before any mapper — holds the exact negative zero
      // for both scientific values, with the extension fields intact.
      const raw: unknown = await dbA.drugs.get('negzero-drug-1')
      expect(Object.is(fieldAt(raw, 'targets', '0', 'kd', 'value'), -0)).toBe(true)
      expect(Object.is(fieldAt(raw, 'pharmacokinetics', 'halfLife', 'value'), -0)).toBe(true)
      expect(fieldAt(raw, 'targets', '0', 'kd', 'syntheticExtension')).toBe('neg-zero-ext')
      expect(fieldAt(raw, 'targets', '0', 'kd', 'provenance', 'syntheticProvenanceExtension')).toBe(
        'neg-zero-prov-ext',
      )
      expect(fieldAt(raw, 'identifiers', 'description')).toBe(
        'Synthetic string containing 0 and -0 tokens.',
      )

      // A fresh repository read hydrates the same values and provenance.
      const drug = await repoA.getDrug('negzero-drug-1')
      expect(Object.is(drug?.targets[0]?.kd?.value, -0)).toBe(true)
      expect(Object.is(drug?.pharmacokinetics?.halfLife?.value, -0)).toBe(true)
      expect(drug?.targets[0]?.kd?.provenance).toEqual(
        fieldAt(raw, 'targets', '0', 'kd', 'provenance'),
      )

      // Export emits the numeric token `-0` twice (kd + halfLife) — not
      // `0`, not the string "-0" — and the look-alike description stays
      // a quoted string.
      const text = serializeNpslDocument(toNpslDocument(await repoA.exportLibrary()))
      expect(text.match(/"value": -0/g) ?? []).toHaveLength(2)
      expect(text).toContain('"Synthetic string containing 0 and -0 tokens."')

      // Re-importing the exported text preserves the exact values again,
      // with the parameter's whole provenance unchanged.
      const repoB = new DexieDrugRepository(dbB)
      const second = await repoB.importLibrary(text, { mode: 'replace' })
      expect(second.ok).toBe(true)
      const reimported = await repoB.getDrug('negzero-drug-1')
      expect(Object.is(reimported?.targets[0]?.kd?.value, -0)).toBe(true)
      expect(Object.is(reimported?.pharmacokinetics?.halfLife?.value, -0)).toBe(true)
      expect(reimported?.targets[0]?.kd?.provenance).toEqual(drug?.targets[0]?.kd?.provenance)
      const rawB: unknown = await dbB.drugs.get('negzero-drug-1')
      expect(Object.is(fieldAt(rawB, 'targets', '0', 'kd', 'value'), -0)).toBe(true)
      expect(Object.is(fieldAt(rawB, 'pharmacokinetics', 'halfLife', 'value'), -0)).toBe(true)
    } finally {
      await dbA.delete()
      await dbB.delete()
    }
  })
})

/**
 * GAP-1 fixture: a drug whose two targets carry *distinct* unknown
 * extension fields (nested object + array), distinct provenance-level
 * extensions and a record-level extension — assembled untyped (mirroring
 * `EXTENSION_DRUG`) so the unknown keys can ride in through the loose NPSL
 * schema. Synthetic data only.
 */
const GAP1_DRUG = {
  id: 'gap1-drug-1',
  origin: 'imported',
  identifiers: { name: 'Synthetic Gap1 Fixture', synonyms: ['Synthetic'] },
  tags: ['fixture'],
  rootExtension: { note: 'gap1 root extension' },
  targets: [
    {
      id: 'gap1-target-a',
      name: 'GAP1-A',
      gene: 'GAP1A',
      kd: {
        value: 3.2,
        unit: 'nM',
        provenance: {
          type: 'literature',
          source: 'Synthetic fixture source',
          provenanceExtension: { family: 'ext-a', markers: ['x', 'y'] },
        },
      },
      futureTargetA: { nested: { list: ['keep', 'me'], count: 2 }, flag: true },
    },
    {
      id: 'gap1-target-b',
      name: 'GAP1-B',
      ic50: {
        value: 7.5,
        unit: 'nM',
        provenance: {
          type: 'user',
          recordedAt: '2026-01-01T00:00:00.000Z',
          provenanceExtension: 'prov-b',
        },
      },
      futureTargetB: ['array', 'extension'],
    },
  ],
  notes: 'Synthetic fixture — not pharmacological information.',
}

describe('GAP-1 — unknown target extensions under a targets-replacing update (audit)', () => {
  const TS = '2026-01-01T00:00:00.000Z'

  it('reattaches unknown target fields by stable id after a reordered targets replacement', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const report = await repo.importLibrary(extendedNpslText([GAP1_DRUG]), { mode: 'replace' })
      expect(report.ok).toBe(true)

      // Baseline: the unknown fields really made it into the raw row.
      const before: unknown = await db.drugs.get('gap1-drug-1')
      expect(fieldAt(before, 'targets', '0', 'futureTargetA', 'nested', 'list')).toEqual([
        'keep',
        'me',
      ])

      // A targets-REPLACING update (the form path always supplies
      // `targets`): same stable ids, positions swapped, one recognized
      // name changed, plus an unrelated drug-level edit. Token 1 = the
      // revision the replace import created (phase 20).
      await repo.updateDrug(
        'gap1-drug-1',
        {
          targets: [
            {
              id: 'gap1-target-b',
              name: 'GAP1-B Renamed',
              ic50: { value: 7.5, unit: 'nM', provenance: { type: 'user', recordedAt: TS } },
            },
            {
              id: 'gap1-target-a',
              name: 'GAP1-A',
              gene: 'GAP1A',
              kd: { value: 3.2, unit: 'nM', provenance: { type: 'user', recordedAt: TS } },
            },
          ],
          notes: 'gap1 unrelated edit',
        },
        1,
      )

      const raw: unknown = await db.drugs.get('gap1-drug-1')
      // The replacement governs the array: new order, stable ids.
      expect(fieldAt(raw, 'targets', '0', 'id')).toBe('gap1-target-b')
      expect(fieldAt(raw, 'targets', '1', 'id')).toBe('gap1-target-a')
      // Position 0 (once target A) now carries B's own extension — not A's.
      expect(fieldAt(raw, 'targets', '0', 'futureTargetB')).toEqual(['array', 'extension'])
      expect(fieldAt(raw, 'targets', '0', 'futureTargetA')).toBeUndefined()
      // Position 1 (once target B) now carries A's nested extension byte-exact.
      expect(fieldAt(raw, 'targets', '1', 'futureTargetA')).toEqual({
        nested: { list: ['keep', 'me'], count: 2 },
        flag: true,
      })
      expect(fieldAt(raw, 'targets', '1', 'futureTargetB')).toBeUndefined()
      // Provenance-level extensions reattach under their own parameter even
      // though the replacement supplied fresh contract provenance.
      expect(fieldAt(raw, 'targets', '1', 'kd', 'provenance', 'provenanceExtension')).toEqual({
        family: 'ext-a',
        markers: ['x', 'y'],
      })
      expect(fieldAt(raw, 'targets', '0', 'ic50', 'provenance', 'provenanceExtension')).toBe(
        'prov-b',
      )
      // Record-level extension and the unrelated edit both applied.
      expect(fieldAt(raw, 'rootExtension')).toEqual({ note: 'gap1 root extension' })
      expect(fieldAt(raw, 'notes')).toBe('gap1 unrelated edit')
      // Known fields are governed by the replacement, not the old row.
      expect(fieldAt(raw, 'targets', '0', 'name')).toBe('GAP1-B Renamed')

      // A fresh repository read returns the same preserved extensions.
      const reloaded = await repo.getDrug('gap1-drug-1')
      expect(fieldAt(reloaded, 'targets', '0', 'futureTargetB')).toEqual([
        'array',
        'extension',
      ])
      expect(fieldAt(reloaded, 'targets', '1', 'futureTargetA', 'nested', 'count')).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('does not transplant removed-target extensions onto survivors or a new target id', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      const report = await repo.importLibrary(extendedNpslText([GAP1_DRUG]), { mode: 'replace' })
      expect(report.ok).toBe(true)

      // Remove target A entirely; keep B (moved to position 0); add a
      // brand-new stable id C. Token 1 = the replace import's revision.
      await repo.updateDrug(
        'gap1-drug-1',
        {
          targets: [
            {
              id: 'gap1-target-b',
              name: 'GAP1-B',
              ic50: { value: 7.5, unit: 'nM', provenance: { type: 'user', recordedAt: TS } },
            },
            {
              id: 'gap1-target-c',
              name: 'GAP1-C',
              kd: { value: 1.6, unit: 'nM', provenance: { type: 'user', recordedAt: TS } },
            },
          ],
          notes: 'removed target a',
        },
        1,
      )

      const raw: unknown = await db.drugs.get('gap1-drug-1')
      expect(fieldAt(raw, 'targets')).toHaveLength(2)
      expect(fieldAt(raw, 'targets', '0', 'id')).toBe('gap1-target-b')
      expect(fieldAt(raw, 'targets', '1', 'id')).toBe('gap1-target-c')
      // The survivor keeps its OWN extension at its new position.
      expect(fieldAt(raw, 'targets', '0', 'futureTargetB')).toEqual(['array', 'extension'])
      expect(fieldAt(raw, 'targets', '0', 'futureTargetA')).toBeUndefined()
      // The new id inherits nothing from the removed target or the survivor.
      expect(fieldAt(raw, 'targets', '1', 'futureTargetA')).toBeUndefined()
      expect(fieldAt(raw, 'targets', '1', 'futureTargetB')).toBeUndefined()
      expect(fieldAt(raw, 'targets', '1', 'kd', 'provenance', 'provenanceExtension')).toBeUndefined()
      // The removed target's unknown data exists nowhere in the raw row.
      const text = JSON.stringify(raw)
      expect(text).not.toContain('futureTargetA')
      expect(text).not.toContain('ext-a')
      // The unrelated edit was applied; the survivor's provenance stands.
      expect(fieldAt(raw, 'notes')).toBe('removed target a')
      expect(fieldAt(raw, 'targets', '0', 'ic50', 'provenance', 'provenanceExtension')).toBe(
        'prov-b',
      )
    } finally {
      await db.delete()
    }
  })
})

// ---------------------------------------------------------------------------
// GAP-3 (audit): merge import vs a colliding quarantined raw row. The
// fail-safe contract — a merge id matching a stored row the authoritative
// hydration classifier (`fromRecord` inside `getAllDrugs`) quarantines is a
// blocking conflict: the whole document is rejected inside the transaction
// before any write, the quarantined raw row stays byte-identical, and the
// id remains in the quarantine report. Synthetic test data only.
// ---------------------------------------------------------------------------

/** Raw row that fails hydration (invalid `origin` enum) — the GAP-3 class. */
const GAP3_QUARANTINED_ROW = {
  id: 'gap3-raw-1',
  origin: 'bogus',
  identifiers: { name: 'Synthetic Gap3 Quarantined Fixture' },
  unknownFutureField: { keep: ['me'], nested: { flag: true } },
}

/** A valid incoming drug claiming the given (here: quarantined) id. */
function gap3IncomingText(id: string): string {
  return syntheticNpslText([
    syntheticDrug({ id, identifiers: { name: 'Synthetic Gap3 Incoming', synonyms: [] } }),
  ])
}

describe('DexieDrugRepository — merge import vs a quarantined row (audit GAP-3)', () => {
  it('rejects the collision and preserves the raw quarantined row byte-identical', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(GAP3_QUARANTINED_ROW as never)

      // Baseline through the authoritative hydration path: the id IS
      // reported as quarantined (derived from schema classification — no
      // test-only quarantine flag exists in storage).
      const baseline = await repo.getAllDrugs()
      expect(baseline.drugs).toEqual([])
      expect(baseline.quarantine.map((q) => q.id)).toEqual(['gap3-raw-1'])
      expect(baseline.quarantine[0]?.errors.length).toBeGreaterThan(0)

      // Deep copy of the entire raw representation — malformed field and
      // unknown extension included.
      const rawBefore = structuredClone(await db.drugs.get('gap3-raw-1'))
      expect(rawBefore).toBeDefined()

      // The preview is pure (no storage access): it cannot see this
      // conflict — proving preview is NOT the integrity boundary.
      expect(previewNpslImport(gap3IncomingText('gap3-raw-1'), []).ok).toBe(true)

      const report = await repo.importLibrary(gap3IncomingText('gap3-raw-1'), { mode: 'merge' })
      expect(report.ok).toBe(false)
      if (!report.ok) {
        expect(report.errors.map((e) => e.code)).toEqual(['QUARANTINE_CONFLICT'])
        expect(report.errors[0]?.message).toContain('gap3-raw-1')
        expect(report.errors[0]?.message).toContain('preserved unchanged')
      }

      // The raw row deep-equals the pre-import snapshot: malformed field
      // and unknown extension untouched — no repair, no strip, no delete.
      const rawAfter = await db.drugs.get('gap3-raw-1')
      expect(rawAfter).toEqual(rawBefore)
      expect(fieldAt(rawAfter, 'unknownFutureField')).toEqual({
        keep: ['me'],
        nested: { flag: true },
      })

      // Fresh hydration: still quarantined; the incoming valid drug never
      // appears as a valid record and no row was added.
      const after = await repo.getAllDrugs()
      expect(after.quarantine.map((q) => q.id)).toEqual(['gap3-raw-1'])
      expect(after.drugs).toEqual([])
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })

  it('rejects the WHOLE merge document — no partial writes, metadata untouched', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      // Library: one valid record, one quarantined raw row, stamped metadata.
      await db.drugs.put(toRecord(syntheticDrug()))
      await db.drugs.put(GAP3_QUARANTINED_ROW as never)
      await db.meta.put({
        id: 'local-library',
        name: 'Original',
        createdAt: '2020-01-01T00:00:00.000Z',
        updatedAt: '2020-01-01T00:00:00.000Z',
        dataStatus: 'unspecified',
      })

      const rowsBefore = structuredClone(await db.drugs.toArray())
      const metaBefore = structuredClone((await db.meta.toArray())[0])

      // One document: a new drug, an update to the valid drug, and a
      // collision with the quarantined id.
      const report = await repo.importLibrary(
        syntheticNpslText([
          syntheticDrugB(),
          syntheticDrug({ notes: 'updated by merge' }),
          syntheticDrug({
            id: 'gap3-raw-1',
            identifiers: { name: 'Synthetic Gap3 Incoming', synonyms: [] },
          }),
        ]),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(false)
      if (!report.ok) expect(report.errors.map((e) => e.code)).toEqual(['QUARANTINE_CONFLICT'])

      // Whole-library snapshot: the new drug was not inserted, the valid
      // drug was not partially updated, the quarantined row is unchanged,
      // and library metadata is byte-identical.
      expect(await db.drugs.toArray()).toEqual(rowsBefore)
      expect((await db.meta.toArray())[0]).toEqual(metaBefore)
      expect(await db.drugs.get('fixture-drug-2')).toBeUndefined()
      expect((await db.drugs.get('fixture-drug-1'))?.identifiers.name).toBe('Fixture Compound A')
      expect((await db.drugs.get('fixture-drug-1'))?.notes).toBe(FIXTURE_NOTE)
      expect(await db.drugs.count()).toBe(2)
    } finally {
      await db.delete()
    }
  })

  it('still merges a VALID existing record with the same id — only quarantined collisions block', async () => {
    const db = freshDb()
    try {
      const repo = new DexieDrugRepository(db)
      await db.drugs.put(toRecord(syntheticDrug()))
      const report = await repo.importLibrary(
        syntheticNpslText([syntheticDrug({ notes: 'updated past the guard' })]),
        { mode: 'merge' },
      )
      expect(report.ok).toBe(true)
      if (report.ok) expect(report).toMatchObject({ total: 1, created: 0, updated: 1 })
      expect((await repo.getDrug('fixture-drug-1'))?.notes).toBe('updated past the guard')
      expect((await repo.getAllDrugs()).quarantine).toEqual([])
      expect(await db.drugs.count()).toBe(1)
    } finally {
      await db.delete()
    }
  })
})

/**
 * GAP-3 detection must use the ONE authority that classifies storage rows:
 * `fromRecord` schema validation during hydration (there is no quarantine
 * table, flag or cached list — `getAllDrugs` derives the report from the
 * same parse on every read). The helper proves the merge is blocked if and
 * only if that classifier quarantines the row, for each schema-failure
 * class below. The archive-side classifier (`classifyArchiveDrugs`) governs
 * `.npsb` imports only and is deliberately out of scope here.
 */
async function expectBlockedByAuthoritativeClassifier(
  raw: Record<string, unknown>,
): Promise<void> {
  const db = freshDb()
  try {
    const repo = new DexieDrugRepository(db)
    await db.drugs.put(raw as never)
    const id = String(raw['id'])

    const baseline = await repo.getAllDrugs()
    expect(baseline.quarantine.map((q) => q.id)).toContain(id)
    const classified = baseline.quarantine.find((q) => q.id === id)
    expect(classified?.errors.length).toBeGreaterThan(0)
    const snapshot = structuredClone(await db.drugs.get(id))

    const report = await repo.importLibrary(gap3IncomingText(id), { mode: 'merge' })
    expect(report.ok).toBe(false)
    if (!report.ok) {
      expect(report.errors.map((e) => e.code)).toContain('QUARANTINE_CONFLICT')
      expect(report.errors[0]?.message).toContain(id)
    }
    expect(await db.drugs.get(id)).toEqual(snapshot)
    expect((await repo.getAllDrugs()).quarantine.map((q) => q.id)).toContain(id)
  } finally {
    await db.delete()
  }
}

describe('DexieDrugRepository — quarantine collision uses the authoritative classifier (audit GAP-3)', () => {
  it('blocks the schema-enum failure class (invalid origin) — the GAP-3 reproduction class', async () => {
    await expectBlockedByAuthoritativeClassifier({
      id: 'gap3-class-enum',
      origin: 'bogus',
      futureField: { keep: true },
    })
  })

  it('blocks the schema-structure failure class (malformed targets)', async () => {
    await expectBlockedByAuthoritativeClassifier({
      id: 'gap3-class-structure',
      origin: 'user',
      targets: 'not-an-array',
    })
  })
})

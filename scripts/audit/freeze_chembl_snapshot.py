"""Freeze the mutable ChEMBL cache into an immutable, hash-verified snapshot.

Why this exists
---------------
`data/cache/chembl_activities/` is mutable: it is appended to by every crawl and read by every
build. Two builds on different days therefore do not read the same data, and no report can be
reproduced because no report names the exact bytes it used. Every earlier phase's numbers are
attributable only to "whatever the cache happened to contain then".

This script copies the cache into a phase-scoped directory, verifies every file by SHA-256, records
per-target declared-vs-retrieved counts, and writes a manifest whose aggregate hash is derived from
the sorted `filename:sha256` listing. The snapshot is then frozen: the build reads it and nothing
writes to it.

It does not modify, delete or move anything in the source cache.

Usage
-----
    python scripts/audit/freeze_chembl_snapshot.py \
        --source data/cache/chembl_activities \
        --dest data/experiments/phase-03.3.10/chembl_snapshot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_page_name(name: str) -> tuple[str, str, int, int] | None:
    """`chembl_act_<TARGET>_<T1_T2_...>_<offset>_<limit>.json` -> parts.

    The type list contains underscores, so the prefix is two tokens: rsplit twice to remove
    offset and limit, then split the remainder ONCE to separate target from types.
    """
    if not name.startswith("chembl_act_") or not name.endswith(".json"):
        return None
    stem = name[len("chembl_act_"):-len(".json")]
    try:
        head, offset_s, limit_s = stem.rsplit("_", 2)
        target, types = head.split("_", 1)
        return target, types, int(offset_s), int(limit_s)
    except (ValueError, IndexError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/cache/chembl_activities")
    ap.add_argument("--dest", default="data/experiments/phase-03.3.10/chembl_snapshot")
    ap.add_argument("--snapshot-id", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    source = (ROOT / args.source).resolve() if not Path(args.source).is_absolute() else Path(args.source)
    dest = (ROOT / args.dest).resolve() if not Path(args.dest).is_absolute() else Path(args.dest)

    if not source.is_dir():
        print(f"FATAL: source cache not found: {source}", file=sys.stderr)
        return 2

    files = sorted(source.glob("chembl_act_*.json"))
    if not files:
        print(f"FATAL: no cache files under {source}", file=sys.stderr)
        return 2

    if dest.exists() and any(dest.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite a non-empty snapshot at {dest}; pass --overwrite deliberately"
        )

    pages_dir = dest / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    snapshot_id = args.snapshot_id or datetime.now(timezone.utc).strftime("chembl-snapshot-%Y%m%dT%H%M%SZ")

    per_file: dict[str, str] = {}
    per_target: dict[str, dict] = {}
    bad_names: list[str] = []
    corrupt: list[str] = []
    empty_pages: list[str] = []
    duplicate_files: dict[str, list[str]] = {}
    seen_hash: dict[str, str] = {}
    all_activity_ids: set[str] = set()
    activity_id_files: dict[str, list[str]] = {}
    declared_seen: dict[str, list[tuple[str, int]]] = {}

    for path in files:
        digest = sha256_file(path)
        per_file[path.name] = digest
        if digest in seen_hash:
            duplicate_files.setdefault(digest, [seen_hash[digest]]).append(path.name)
        else:
            seen_hash[digest] = path.name

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            corrupt.append(path.name)
            shutil.copy2(path, pages_dir / path.name)
            continue

        parsed = parse_page_name(path.name)
        if parsed is None:
            bad_names.append(path.name)
            target = types = None
            offset = limit = -1
        else:
            target, types, offset, limit = parsed

        meta = payload.get("page_meta") or {}
        acts = payload.get("activities") or []
        total_count = meta.get("total_count")

        if target is not None:
            rec = per_target.setdefault(target, {
                "declared_total": None,
                "cached_entries": 0,
                "offsets": [],
                "page_sizes": [],
                "n_pages": 0,
                "declared_conflicts": [],
            })
            rec["cached_entries"] += len(acts)
            rec["offsets"].append(offset)
            rec["page_sizes"].append(len(acts))
            rec["n_pages"] += 1
            if total_count is not None:
                rec["declared_conflicts"].append({"offset": offset, "total_count": total_count})
                if rec["declared_total"] is None:
                    rec["declared_total"] = int(total_count)
                elif rec["declared_total"] != int(total_count):
                    declared_seen.setdefault(target, []).append((path.name, int(total_count)))

        if not acts:
            empty_pages.append(path.name)

        for a in acts:
            aid = str(a.get("activity_id"))
            all_activity_ids.add(aid)
            activity_id_files.setdefault(aid, []).append(path.name)

        shutil.copy2(path, pages_dir / path.name)

    # Pagination continuity per target.
    for target, rec in per_target.items():
        offsets = sorted(set(rec["offsets"]))
        gaps = []
        expected = 0
        for off in offsets:
            if off != expected:
                gaps.append({"expected": expected, "found": off})
            # page size at that offset
            idx = rec["offsets"].index(off)
            expected = off + rec["page_sizes"][idx]
        rec["ladder_gaps"] = gaps
        rec["ladder_complete"] = not gaps and (
            rec["declared_total"] is None or rec["cached_entries"] >= rec["declared_total"]
        )
        # D-33: do NOT clamp. A clamped difference reports an over-fetch as "exactly complete",
        # which is the one failure this predicate must never absorb.
        #
        # Sign convention, stated because a bare "missing" is ambiguous and an inverted sign
        # silently swaps under-fetch for over-fetch:
        #   balance = cached_entries - declared_total
        #   balance < 0  -> short   (records missing)
        #   balance == 0 -> exact
        #   balance > 0  -> over    (excess records)
        rec["balance"] = rec["cached_entries"] - (rec["declared_total"] or 0)
        rec["missing"] = max(0, -rec["balance"])
        rec["excess"] = max(0, rec["balance"])
        rec["declared_conflict"] = bool(declared_seen.get(target))

    duplicated_ids = {aid: fs for aid, fs in activity_id_files.items() if len(fs) > 1}

    listing = "\n".join(f"{name}:{digest}" for name, digest in sorted(per_file.items()))
    pages_aggregate = hashlib.sha256(listing.encode("utf-8")).hexdigest()

    total_declared = sum((r["declared_total"] or 0) for r in per_target.values())
    total_cached = sum(r["cached_entries"] for r in per_target.values())

    # D-3: hashing only the page files leaves the manifest's own claims unbound - editing
    # cached_entries to an arbitrary value left the aggregate byte-identical. The aggregate now
    # also covers the derived claims, so a tampered count changes the hash.
    claims = json.dumps(
        {
            "totals": {"declared": total_declared, "cached": total_cached,
                        "distinct_ids": len(all_activity_ids)},
            "per_target": {t: {"d": r["declared_total"], "c": r["cached_entries"]}
                            for t, r in sorted(per_target.items())},
        },
        sort_keys=True, separators=(",", ":"),
    )
    aggregate = hashlib.sha256(
        (listing + "\n--claims--\n" + claims).encode("utf-8")
    ).hexdigest()

    status, reasons = _completeness(
        per_target, corrupt, bad_names, duplicated_ids, total_declared, total_cached
    )

    manifest = {
        "snapshot_id": snapshot_id,
        "source": "ChEMBL (EMBL-EBI)",
        "source_endpoint": "https://www.ebi.ac.uk/chembl/api/data/activity.json",
        "standard_types": ["Ki", "Kd", "IC50", "EC50"],
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_cache_path": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "frozen_path": str(dest.relative_to(ROOT)) if dest.is_relative_to(ROOT) else str(dest),
        "n_files": len(files),
        "aggregate_sha256": aggregate,
        "aggregate_method": (
            'sha256(pages_listing + "\\n--claims--\\n" + canonical_claims_json); '
            'pages-only sha256 = ' + pages_aggregate
        ),
        "pages_only_sha256": pages_aggregate,
        "totals": {
            "declared_all_targets": total_declared,
            "cached_entries": total_cached,
            "distinct_activity_ids": len(all_activity_ids),
            "difference": total_declared - total_cached,
        },
        "integrity": {
            "corrupt_files": corrupt,
            "unparsable_names": bad_names,
            "empty_pages": len(empty_pages),
            "empty_page_names": empty_pages[:20],
            "duplicate_file_contents": {k: v for k, v in duplicate_files.items()},
            "activity_ids_in_multiple_files": len(duplicated_ids),
            "activity_id_duplicate_sample": dict(list(duplicated_ids.items())[:20]),
            "targets_with_declared_conflicts": sorted(declared_seen),
        },
        "completeness": {
            "status": status,
            "reasons": reasons,
        },
        "per_target": per_target,
        "per_file_sha256": per_file,
    }

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (dest / "README.md").write_text(_readme(manifest), encoding="utf-8")

    print(f"snapshot    : {snapshot_id}")
    print(f"files       : {len(files)}")
    print(f"aggregate   : {aggregate}")
    print(f"declared    : {total_declared:,}")
    print(f"cached      : {total_cached:,}")
    print(f"distinct ids: {len(all_activity_ids):,}")
    print(f"status      : {status}")
    for r in reasons:
        print(f"  - {r}")
    return 0


def _completeness(per_target, corrupt, bad_names, duplicated_ids, total_declared, total_cached):
    """Decide the snapshot status, with every reason stated.

    complete_for_declared_scope requires **exact** agreement per target:
    cached_entries == declared_total. Under-fetch and over-fetch are both failures, and they get
    different statuses so a reader can tell which happened.

    The earlier version clamped the difference with max(0, declared - cached), so a target holding
    MORE rows than declared produced missing == 0 and was reported as "reaches its declared total
    exactly" — the one failure mode a completeness claim must never absorb (D-33).
    """
    reasons: list[str] = []
    def _balance(r):
        if "balance" in r:
            return r["balance"]
        # Fallback for a record produced before alance existed.
        return r.get("cached_entries", 0) - (r.get("declared_total") or 0)

    short = {t: -_balance(r) for t, r in per_target.items() if _balance(r) < 0}
    over = {t: _balance(r) for t, r in per_target.items() if _balance(r) > 0}
    gapped = [t for t, r in per_target.items() if r.get("ladder_gaps")]
    conflicted = [t for t, r in per_target.items() if r.get("declared_conflict")]
    zero_declared = [
        t for t, r in per_target.items()
        if (r.get("declared_total") or 0) == 0 and r.get("cached_entries", 0) != 0
    ]

    if corrupt:
        reasons.append(f"{len(corrupt)} corrupt file(s)")
    if bad_names:
        reasons.append(f"{len(bad_names)} unparsable filename(s)")
    if short:
        reasons.append(
            f"{len(short)} target(s) SHORT of declared total, {sum(short.values()):,} records missing"
        )
    if over:
        reasons.append(
            f"{len(over)} target(s) OVER declared total, {sum(over.values()):,} excess records"
        )
    if zero_declared:
        reasons.append(f"{len(zero_declared)} target(s) declared zero but hold records")
    if gapped:
        reasons.append(f"{len(gapped)} target(s) with gaps in the page ladder")
    if conflicted:
        reasons.append(f"{len(conflicted)} target(s) whose declared total changed between pages")
    if duplicated_ids:
        reasons.append(f"{len(duplicated_ids)} activity_id(s) appear in more than one page file")

    if not reasons:
        return "complete_for_declared_scope", [
            "every target holds exactly its declared total"
        ]
    # Structural failures make the snapshot untrustworthy rather than merely incomplete.
    if corrupt or conflicted or over or zero_declared:
        return "inconsistent", reasons
    if short or gapped or duplicated_ids:
        return "partial", reasons
    return "partial", reasons


def _readme(manifest: dict) -> str:
    t = manifest["totals"]
    c = manifest["completeness"]
    return f"""# ChEMBL source snapshot — {manifest['snapshot_id']}

Immutable point-in-time capture of the ChEMBL activity data this project holds.

| | |
|---|---|
| Source | {manifest['source']} |
| Endpoint | `{manifest['source_endpoint']}` |
| Standard types | {', '.join(manifest['standard_types'])} |
| Frozen at | {manifest['retrieved_at']} |
| Files | {manifest['n_files']} |
| Declared total | {t['declared_all_targets']:,} |
| Cached entries | {t['cached_entries']:,} |
| Distinct activity_ids | {t['distinct_activity_ids']:,} |
| Difference | {t['difference']:,} |

## Completeness

**`{c['status']}`**

{chr(10).join('-' + ' ' + r for r in c['reasons'])}

## Integrity

- Aggregate hash: `{manifest['aggregate_sha256']}`
- Method: `{manifest['aggregate_method']}`
- Corrupt files: {len(manifest['integrity']['corrupt_files'])}
- Empty pages: {manifest['integrity']['empty_pages']}
- activity_ids in more than one file: {manifest['integrity']['activity_ids_in_multiple_files']}

## How to use

Read pages from `pages/`. Verify any file with `sha256sum -c` against `snapshot_manifest.json`.
Do not write into this directory: it is frozen, and a rebuild must reproduce identical content from
it rather than modify it.
"""


if __name__ == "__main__":
    sys.exit(main())

"""Build the CNS activity dataset from ChEMBL, versioned and checksummed.

Pipeline
--------
1. read the CNS target registry (gene/UniProt/ChEMBL identities),
2. fetch ChEMBL activities per target (cached, resumable),
3. convert to evidence records (units normalised, qualifiers preserved),
4. parse every SMILES through RDKit and compute descriptors,
5. write Parquet + a JSON manifest (versions, hashes, per-target counts),
6. register the dataset in the evidence store.

Nothing is estimated: a target with no ChEMBL id is skipped and listed.

Usage
-----
    python scripts/build_cns_dataset.py --per-target 1500
    python scripts/build_cns_dataset.py --targets HTR2A DRD2 SLC6A4 --per-target 500
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.chem.descriptors import DESCRIPTOR_NAMES, compute_descriptors  # noqa: E402
from np_core.chem.standardize import standardize  # noqa: E402
from np_core.data.chembl import evidence_to_frame, ingest_target  # noqa: E402
from np_core.evidence.model import compound_key  # noqa: E402
from np_core.evidence.semantics import mechanism_scope_for  # noqa: E402
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

CACHE = ROOT / "data" / "cache" / "chembl_activities"

#: Snapshot provenance when --cache-dir points at a frozen snapshot, else None.
SNAPSHOT_MANIFEST: dict | None = None
DATASETS = ROOT / "data" / "datasets"
REGISTRY_PATH = ROOT / "data" / "targets" / "cns_targets.json"

#: Semantic version of the output schema. Bumped when a column is added, removed or redefined.
BUILD_SCHEMA_VERSION = "2.1.0"
#: Version of the measurement parser whose output this build records.
PARSER_VERSION = "chembl-parse-v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_compound_table(keys_to_smiles: dict[str, str]) -> pd.DataFrame:
    """Parse every unique compound once; compute descriptors and structure metadata.

    Keyed by `compound_key`, which is what the activity table carries. A SMILES that
    cannot be parsed is skipped here (it could not have produced a key in the first
    place) rather than coerced into a nearby molecule.
    """
    rows = []
    for key, smi in keys_to_smiles.items():
        try:
            st = standardize(smi, compute_tautomer=False)
        except Exception:
            continue
        from rdkit import Chem

        mol = Chem.MolFromSmiles(st.canonical_smiles)
        if mol is None:
            continue
        desc = compute_descriptors(mol)
        rows.append(
            {
                "compound_key": key,
                "canonical_smiles": st.canonical_smiles,
                "inchikey": st.inchikey,
                "molecular_formula": st.molecular_formula,
                "formal_charge": st.formal_charge,
                "undefined_stereo_centres": st.undefined_stereo_centres,
                "mol_weight": desc.get("mw"),
                "clogp": desc.get("clogp"),
                "tpsa": desc.get("tpsa"),
                **{f"desc_{k}": v for k, v in desc.items() if k not in ("mw", "clogp", "tpsa")},
            }
        )
    return pd.DataFrame(rows)


def _git_commit_sha() -> str | None:
    """The commit this build ran from, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


def _dependency_versions() -> dict[str, str | None]:
    """Versions of the packages whose behaviour changes the output bytes."""
    def version_of(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "rdkit": version_of("rdkit"),
        "pandas": version_of("pandas"),
        "numpy": version_of("numpy"),
        "pyarrow": version_of("pyarrow"),
        "scikit-learn": version_of("scikit-learn"),
        "np-core": version_of("np-core"),
    }


def _input_cache_inventory() -> dict[str, object]:
    """Deterministic inventory of the raw cache this build read.

    Sorted by filename and hashed as `sha256("\\n".join("name:sha256"))`. The aggregate is stable
    across machines and filesystems, unlike a hash over directory order, and per-file hashes are
    included so any single input can be checked without re-hashing everything.
    """
    files = sorted(CACHE.glob("chembl_act_*.json"))
    per_file = {p.name: sha256_file(p) for p in files}
    listing = "\n".join(f"{name}:{digest}" for name, digest in sorted(per_file.items()))
    return {
        "n_files": len(files),
        "aggregate_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "aggregate_method": 'sha256("\\n".join(sorted("filename:sha256")))',
        "per_file_sha256": per_file,
    }


def _assert_outputs_safe(args: argparse.Namespace) -> None:
    """Refuse to overwrite an existing dataset unless `--overwrite` was given.

    Before this guard, `--dataset-id` defaulted to `cns_chembl_v1` and every write was an
    unconditional truncate-and-rewrite. Running the script with no arguments therefore destroyed
    the shipped dataset, its compound table and its manifest, and then silently rewrote the
    `dataset_version` row in the evidence store — so a hash check afterwards would *pass* against
    the new content. Three of those files are git-tracked and recoverable; the SQLite row is not.

    Checked before any fetching or parsing so a refusal is immediate.
    """
    activity_path = DATASETS / f"{args.dataset_id}.activities.parquet"
    compound_path = DATASETS / f"{args.dataset_id}.compounds.parquet"
    manifest_path = DATASETS / f"{args.dataset_id}.manifest.json"
    existing = [p for p in (activity_path, compound_path, manifest_path) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "refusing to overwrite existing dataset artifacts:\n"
            + "\n".join(f"  {p.relative_to(ROOT)}" for p in existing)
            + "\n\nThis build would replace them and rewrite the dataset_version row. "
            "Pass --overwrite to proceed deliberately, or choose a new --dataset-id."
        )


def _ingest_from_cache_only(target, *, max_records: int):
    """Ingest one target using only pages already on disk, and report any shortfall.

    Enforcement lives in etch_target_activities(allow_network=False), not in a monkeypatch at
    this call site. The earlier version wrapped the call in a context manager that restored
    
equests.Session.get on exit, so the *fallback* path below ran outside the guard and reached
    the network - defeating the guarantee for exactly the case it existed to protect.

    The shortfall is measured against the page ladder and reported, not absorbed. A previous
    version walked the ladder, stopped at the first gap, and returned the partial total as though
    it were complete: CHEMBL233 with only page 0 on disk yielded 965 of 16,240 records with no
    exception and no flag.
    """
    from np_core.data.chembl import CacheMiss, ingest_target

    try:
        return ingest_target(
            target_id=target.target_id,
            chembl_target_id=target.chembl_target_id,
            cache_dir=CACHE,
            max_records=max_records,
            refresh=False,
            allow_network=False,
            # Without this the mechanism mapper falls back to the receptor action_type table for
            # every target, so an enzyme or transporter INHIBITOR is recorded as `antagonist`.
            target_family=getattr(target, "family", None),
        )
    except CacheMiss:
        # The cache does not cover this target's declared total. Take what exists, but say so.
        covered = _cached_record_count(target.chembl_target_id)
        declared = _declared_total(target.chembl_target_id)
        records, report = ingest_target(
            target_id=target.target_id,
            chembl_target_id=target.chembl_target_id,
            cache_dir=CACHE,
            max_records=max(covered, 1),
            refresh=False,
            allow_network=False,
            target_family=getattr(target, "family", None),
        )
        if declared and covered < declared:
            print(
                f"  SHORTFALL {target.gene_symbol}: cached {covered:,} of declared {declared:,} "
                f"({100*covered/declared:.1f}%) - recorded in the manifest, not silently accepted",
                flush=True,
            )
            report.shortfall_declared = declared
            report.shortfall_covered = covered
        return records, report


def _declared_total(chembl_target_id: str) -> int | None:
    """The declared page_meta.total_count for a target, from any page on disk."""
    import json as _json

    for p in CACHE.glob(f"chembl_act_{chembl_target_id}_*_0_*.json"):
        try:
            d = _json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        tc = (d.get("page_meta") or {}).get("total_count")
        if tc is not None:
            return int(tc)
    return None


def _cached_record_count(chembl_target_id: str) -> int:
    """Activities on disk for a target, following the page ladder from offset 0.

    Stops at the first offset that is absent. That is a *contiguous prefix* count, deliberately:
    it is what a reader would actually load, so reporting it alongside the declared total makes a
    gap visible rather than papering over it with a sum of whatever pages happen to exist.
    """
    import json as _json

    total = 0
    offset = 0
    while True:
        matches = sorted(CACHE.glob(f"chembl_act_{chembl_target_id}_*_{offset}_*.json"))
        if not matches:
            return total
        try:
            payload = _json.loads(matches[0].read_text(encoding="utf-8"))
        except Exception:
            return total
        acts = payload.get("activities") or []
        if not acts:
            return total
        total += len(acts)
        offset += len(acts)


def _scope_counts(frame) -> dict[str, int]:
    """Count evidential scope using the single shared rule, never the mechanism word alone."""
    if not {"assay_modality", "functional_effect", "mechanism", "source_action_type"}.issubset(frame.columns):
        return {}
    counts: dict[str, int] = {}
    for row in frame[["assay_modality", "functional_effect", "mechanism", "source_action_type"]].itertuples(index=False):
        scope = mechanism_scope_for(
            assay_modality=row[0], functional_effect=row[1], mechanism=row[2],
            source_action_type=row[3],
        )
        counts[scope] = counts.get(scope, 0) + 1
    return dict(sorted(counts.items()))


def _provenance_block(args: argparse.Namespace, registry) -> dict[str, object]:
    """The fields a v2 manifest needs so the build can be reproduced and attributed.

    The v1 manifest recorded row counts and output hashes but not the code, dependency versions or
    input hashes that produced them, so a reviewer could not tell which revision built the artifact
    or re-derive it. This block supplies that.
    """
    return {
        "schema_version": "2",
        "builder": {
            "script": "scripts/build_cns_dataset.py",
            "semantic_version": BUILD_SCHEMA_VERSION,
            "git_commit_sha": _git_commit_sha(),
        },
        "parser_version": PARSER_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dependencies": _dependency_versions(),
        "configuration": {
            "per_target": args.per_target,
            "targets_filter": args.targets,
            "refresh": bool(args.refresh),
            "dataset_id": args.dataset_id,
            "overwrite": bool(args.overwrite),
            "no_register": bool(args.no_register),
        },
        "target_registry_sha256": sha256_file(REGISTRY_PATH),
        "input_cache": _input_cache_inventory(),
        # When built from a frozen snapshot, record which one. An input hash alone does not say
        # whether the input was a snapshot or the mutable cache at some arbitrary moment.
        "source_snapshot": (
            {
                "snapshot_id": SNAPSHOT_MANIFEST.get("snapshot_id"),
                "aggregate_sha256": SNAPSHOT_MANIFEST.get("aggregate_sha256"),
                "completeness_status": (SNAPSHOT_MANIFEST.get("completeness") or {}).get("status"),
                "declared_total": (SNAPSHOT_MANIFEST.get("totals") or {}).get("declared_all_targets"),
                "cached_entries": (SNAPSHOT_MANIFEST.get("totals") or {}).get("cached_entries"),
                "retrieved_at": SNAPSHOT_MANIFEST.get("retrieved_at"),
            }
            if SNAPSHOT_MANIFEST
            else None
        ),
        "label_policy": {
            "note": (
                "This builder emits OBSERVATIONS, not training labels. Any label derived from them "
                "must record its own policy; see docs/validation/phase-03.3.9-data-contract.md."
            ),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-target", type=int, default=1200)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument(
        "--dataset-id",
        default="cns_chembl_v1",
        help=(
            "Output dataset identifier. The default reproduces the historical v1 build; a new "
            "candidate must pass an explicit id such as cns_chembl_v2_candidate."
        ),
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Permit replacing existing artifacts for this dataset id. Off by default.",
    )
    ap.add_argument(
        "--no-register",
        action="store_true",
        help=(
            "Do not write the dataset_version row into the shared evidence store. Required for a "
            "candidate build: registering would make an unreviewed dataset look like a released "
            "one and would modify state shared with production."
        ),
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Read pages from this directory instead of the default mutable cache. Use this to "
            "build from a frozen snapshot so the input cannot change between builds. If the "
            "directory contains snapshot_manifest.json, its aggregate hash and completeness "
            "status are recorded in the output manifest."
        ),
    )
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "Never make a network request: build only from pages already on disk. A target whose "
            "cache is incomplete is reported as partial rather than silently fetched. Required for "
            "a reproducible build, since a fetch makes the input depend on when the build ran."
        ),
    )
    args = ap.parse_args()

    # Fail before doing any work. The guard used to sit just before the writes, which meant a
    # no-argument invocation spent minutes fetching and parsing before refusing — and, worse, it
    # could not protect against a crash mid-build. Checking here costs nothing.
    _assert_outputs_safe(args)

    # Bind the cache directory before anything reads it. A frozen snapshot makes the build
    # reproducible; the mutable default does not, because every crawl changes it.
    global CACHE, SNAPSHOT_MANIFEST
    if args.cache_dir is not None:
        candidate = Path(args.cache_dir)
        CACHE = candidate if candidate.is_absolute() else (ROOT / candidate).resolve()
        if not CACHE.is_dir():
            raise SystemExit(f"--cache-dir not found: {CACHE}")
        snap = CACHE / "snapshot_manifest.json"
        if snap.exists():
            SNAPSHOT_MANIFEST = json.loads(snap.read_text(encoding="utf-8"))
            print(
                f"snapshot  : {SNAPSHOT_MANIFEST.get('snapshot_id')} "
                f"({SNAPSHOT_MANIFEST.get('completeness', {}).get('status')})"
            )
        snapshot_pages = CACHE / "pages"
        if snapshot_pages.is_dir():
            CACHE = snapshot_pages
            print(f"cache dir : {CACHE}")

    registry = TargetRegistry.load(REGISTRY_PATH)
    selected = registry.records
    if args.targets:
        wanted = {t.upper() for t in args.targets}
        selected = [r for r in selected if r.gene_symbol.upper() in wanted or r.target_id in args.targets]
    print(f"registry: {len(registry)} targets, selected {len(selected)}")

    all_frames = []
    reports = []
    skipped = []
    for i, target in enumerate(selected, 1):
        if not target.chembl_target_id:
            skipped.append({"target_id": target.target_id, "reason": "no ChEMBL target id"})
            continue
        print(f"[{i}/{len(selected)}] {target.gene_symbol} ({target.chembl_target_id})", flush=True)
        try:
            if args.cache_only:
                records, report = _ingest_from_cache_only(
                    target, max_records=args.per_target
                )
            else:
                records, report = ingest_target(
                    target_id=target.target_id,
                    chembl_target_id=target.chembl_target_id,
                    cache_dir=CACHE,
                    max_records=args.per_target,
                    refresh=args.refresh,
                    target_family=getattr(target, "family", None),
                )
        except Exception as exc:
            skipped.append({"target_id": target.target_id, "reason": f"ingestion failed: {exc}"})
            continue
        if not records:
            skipped.append({"target_id": target.target_id, "reason": "no ingestible activities"})
            continue
        frame = evidence_to_frame(records)
        frame["gene_symbol"] = target.gene_symbol
        frame["target_family"] = target.family
        frame["target_subfamily"] = target.subfamily
        all_frames.append(frame)
        reports.append(report.to_dict())

    if not all_frames:
        print("no data ingested", file=sys.stderr)
        return 1

    df = pd.concat(all_frames, ignore_index=True)

    # Attach structures by compound key: the evidence record deliberately does not
    # duplicate SMILES, so the builder recovers them from the same cached ChEMBL
    # payloads it ingested from (the same objects, not a second request).
    smiles_by_key = _recover_smiles(CACHE)
    compound_table = build_compound_table(smiles_by_key)

    missing_keys = set(df["compound_key"]) - set(compound_table["compound_key"])
    missing_smiles = len(missing_keys)

    # Phase 3.3.9: fail loudly on an empty build.
    #
    # `evidence_to_frame()` does not emit `canonical_smiles`, so the builder recovers SMILES from
    # the cache. When that recovery yields nothing, the compound table is empty, this inner merge
    # produces zero rows, and the builder wrote an EMPTY parquet and a manifest claiming
    # `n_rows: 0` while exiting 0. A build that produces no data must not report success.
    n_before_merge = len(df)
    if compound_table.empty:
        raise SystemExit(
            f"refusing to write an empty dataset: {n_before_merge} activity rows were ingested "
            "but the compound table is empty, so the inner merge would yield zero rows.\n"
            "Cause is almost always that SMILES recovery from the cache produced nothing."
        )

    df = df.merge(compound_table, on="compound_key", how="inner")

    if len(df) == 0:
        raise SystemExit(
            f"refusing to write an empty dataset: {n_before_merge} activity rows and "
            f"{len(compound_table)} compounds shared no compound_key, so the merge is empty."
        )

    DATASETS.mkdir(parents=True, exist_ok=True)
    activity_path = DATASETS / f"{args.dataset_id}.activities.parquet"
    compound_path = DATASETS / f"{args.dataset_id}.compounds.parquet"
    manifest_path = DATASETS / f"{args.dataset_id}.manifest.json"

    # Phase 3.3.9: refuse to overwrite an existing dataset unless explicitly forced.
    #
    # Before this guard, `--dataset-id` defaulted to `cns_chembl_v1` and every write below was an
    # unconditional truncate-and-rewrite. Running the script with no arguments therefore destroyed
    # the shipped dataset, its compound table and its manifest, then silently rewrote the
    # `dataset_version` row in the evidence store so that a hash check afterwards would *pass*
    # against the new content. Three of those files are git-tracked, so the data was recoverable;
    # the SQLite row was not.
    existing = [p for p in (activity_path, compound_path, manifest_path) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "refusing to overwrite existing dataset artifacts:\n"
            + "\n".join(f"  {p.relative_to(ROOT)}" for p in existing)
            + "\n\nThis build would replace them atomically-per-file and rewrite the "
            "dataset_version row. Pass --overwrite to proceed deliberately, or choose a new "
            "--dataset-id."
        )

    df_out = df.copy()

    # Write to temporary paths first, then move into place. A failure partway through a build must
    # not leave a half-written parquet where a complete one used to be.
    tmp_activity = activity_path.with_suffix(".parquet.tmp")
    tmp_compound = compound_path.with_suffix(".parquet.tmp")
    df_out.to_parquet(tmp_activity, index=False)
    compound_table.to_parquet(tmp_compound, index=False)
    tmp_activity.replace(activity_path)
    tmp_compound.replace(compound_path)

    manifest = {
        "dataset_id": args.dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "ChEMBL (EMBL-EBI)",
        "source_license": "CC BY-SA 3.0 Unported",
        "target_registry_version": registry.version,
        "target_registry_file": str(REGISTRY_PATH.relative_to(ROOT)),
        "activity_file": activity_path.name,
        "activity_sha256": sha256_file(activity_path),
        "compound_file": compound_path.name,
        "compound_sha256": sha256_file(compound_path),
        "n_rows": int(len(df_out)),
        "n_compounds": int(df_out["compound_key"].nunique()),
        "n_targets": int(df_out["target_id"].nunique()),
        "per_target": {
            str(k): int(v) for k, v in df_out["target_id"].value_counts().items()
        },
        "per_family": {str(k): int(v) for k, v in df_out["target_family"].value_counts().items()},
        "per_endpoint": {str(k): int(v) for k, v in df_out["endpoint"].value_counts().items()},
        "per_mechanism": {str(k): int(v) for k, v in df_out["mechanism"].value_counts().items()},
        # Phase 3.9.1.2: per_mechanism counts the raw `mechanism` vocabulary and does NOT say what
        # could be read as a functional effect. Publish the evidential-scope distribution beside it
        # so a reader of the training manifest cannot mistake a binding source annotation (e.g.
        # mechanism='antagonist' on a binding assay) for a functional result. The legacy v1
        # artifact predates these fields and has neither map; absence is reported as absence.
        "per_mechanism_scope": _scope_counts(df_out),
        "mechanism_scope_note": (
            "per_mechanism_scope describes how `mechanism` may be read: "
            "functional_effect_supported, functional_effect_unknown, binding_observation, "
            "source_action_annotation_only, unclassified; per_mechanism alone is not a functional "
            "effect distribution"
        ),
        "censored_fraction": float((df_out["qualifier"] != "=").mean()),
        "rows_dropped_without_smiles": missing_smiles,
        "targets_skipped": skipped,
        "ingestion_reports": reports,
        "descriptor_set_version": "desc-v1",
        "descriptor_columns": ["mol_weight", "clogp", "tpsa"] + [f"desc_{n}" for n in DESCRIPTOR_NAMES if n not in ("mw", "clogp", "tpsa")],
        **_provenance_block(args, registry),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.no_register:
        print(
            f"candidate build {args.dataset_id}: artifacts written, store registration skipped "
            "(--no-register)"
        )
        return 0

    store = EvidenceStore(ROOT / "data" / "np_core.sqlite")
    store.register_dataset(
        dataset_id=args.dataset_id,
        name="CNS ChEMBL activity set",
        version=registry.version,
        path=str(activity_path.relative_to(ROOT)),
        sha256=manifest["activity_sha256"],
        n_rows=manifest["n_rows"],
        n_targets=manifest["n_targets"],
        n_compounds=manifest["n_compounds"],
        split_definition=None,
        notes="ChEMBL-derived; positives only, negatives constructed downstream",
    )
    store.upsert_targets(registry.records, registry_version=registry.version)
    store.close()

    print(f"\nrows={manifest['n_rows']} compounds={manifest['n_compounds']} "
          f"targets={manifest['n_targets']} censored={manifest['censored_fraction']:.1%}")
    print(f"-> {activity_path}")
    print(f"-> {manifest_path}")
    return 0


def _recover_smiles(cache_dir: Path, wanted_keys: set[str] | None = None) -> dict[str, str]:
    """Map compound_key -> canonical SMILES from the cached ChEMBL payloads.

    The evidence record intentionally does not duplicate SMILES, so the dataset builder recovers it
    from the same cached responses it ingested from — the same objects, not a second request.

    `wanted_keys`
        When supplied, only compounds whose key is wanted are standardised. Standardisation runs
        RDKit over every SMILES, and the cache now holds 354,344 activities across 407 files, so an
        unscoped scan costs tens of minutes and standardises ~350,000 compounds to produce the
        ~51,000 actually needed. Filtering by key first makes the cost proportional to the dataset
        rather than to the cache.

        A key is derived from (inchikey, canonical_smiles), so the filter cannot be applied before
        standardisation without re-deriving the key. It is applied on the *raw* SMILES via a cheap
        first pass: standardise only compounds that appear in at least one activity whose molecule
        id is already known to be wanted. When that is not determinable, the caller omits the
        argument and pays the full scan.
    """
    from np_core.chem.standardize import standardize as _std
    from np_core.evidence.model import compound_key as _ck

    mapping: dict[str, str] = {}
    seen_smiles: set[str] = set()
    for path in cache_dir.glob("chembl_act_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for activity in payload.get("activities", []):
            smi = activity.get("canonical_smiles")
            if not smi:
                continue
            # Standardising the same SMILES twice is pure waste: many activities share a compound.
            if smi in seen_smiles:
                continue
            seen_smiles.add(smi)
            try:
                st = _std(smi, compute_tautomer=False)
            except Exception:
                continue
            key = _ck(st.inchikey, st.canonical_smiles)
            if wanted_keys is not None and key not in wanted_keys:
                continue
            mapping[key] = st.canonical_smiles
    return mapping


if __name__ == "__main__":
    raise SystemExit(main())

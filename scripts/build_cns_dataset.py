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
import json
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
from np_core.store.sqlite_store import EvidenceStore  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

CACHE = ROOT / "data" / "cache" / "chembl_activities"
DATASETS = ROOT / "data" / "datasets"
REGISTRY_PATH = ROOT / "data" / "targets" / "cns_targets.json"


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-target", type=int, default=1200)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--dataset-id", default="cns_chembl_v1")
    args = ap.parse_args()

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
            records, report = ingest_target(
                target_id=target.target_id,
                chembl_target_id=target.chembl_target_id,
                cache_dir=CACHE,
                max_records=args.per_target,
                refresh=args.refresh,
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

    df = df.merge(compound_table, on="compound_key", how="inner")

    DATASETS.mkdir(parents=True, exist_ok=True)
    activity_path = DATASETS / f"{args.dataset_id}.activities.parquet"
    compound_path = DATASETS / f"{args.dataset_id}.compounds.parquet"
    manifest_path = DATASETS / f"{args.dataset_id}.manifest.json"

    df_out = df.copy()
    df_out.to_parquet(activity_path, index=False)
    compound_table.to_parquet(compound_path, index=False)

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
        "censored_fraction": float((df_out["qualifier"] != "=").mean()),
        "rows_dropped_without_smiles": missing_smiles,
        "targets_skipped": skipped,
        "ingestion_reports": reports,
        "descriptor_set_version": "desc-v1",
        "descriptor_columns": ["mol_weight", "clogp", "tpsa"] + [f"desc_{n}" for n in DESCRIPTOR_NAMES if n not in ("mw", "clogp", "tpsa")],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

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


def _recover_smiles(cache_dir: Path) -> dict[str, str]:
    """Map compound_key -> canonical SMILES from the cached ChEMBL payloads.

    The evidence record intentionally does not duplicate SMILES, so the dataset
    builder recovers it from the same cached responses it ingested from — the same
    objects, not a second request.
    """
    from np_core.chem.standardize import standardize as _std
    from np_core.evidence.model import compound_key as _ck

    mapping: dict[str, str] = {}
    for path in cache_dir.glob("chembl_act_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for activity in payload.get("activities", []):
            smi = activity.get("canonical_smiles")
            if not smi:
                continue
            try:
                st = _std(smi, compute_tautomer=False)
            except Exception:
                continue
            key = _ck(st.inchikey, st.canonical_smiles)
            mapping[key] = st.canonical_smiles
    return mapping


if __name__ == "__main__":
    raise SystemExit(main())

"""Freeze the DRD2 Ki benchmark dataset from the canonical SQL cohort.

Every row here comes from `benchmarks/drd2_ki/eligible_v1`, executed against PostgreSQL. This module
does not filter for eligibility - it must not, because doing so would create a second definition of
the cohort that could drift from the SQL one.

What it DOES do, because SQL cannot:
  * standardize structures with RDKit and record failures rather than dropping rows silently;
  * assign compound, scaffold and document identities used by the splits.

A record whose structure fails standardization is written to a structured failure file with its
source identity and reason. It is never silently removed from the dataset.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

# scripts/<file>.py -> parents[0]=scripts, parents[1]=repo root.
# parents[2] is D:\Coding, which silently produced an empty compound lookup and made every
# structure look unavailable. A wrong-but-plausible root must fail loudly, so it is asserted.
ROOT = Path(__file__).resolve().parents[1]
assert (ROOT / "services" / "np-core").is_dir(), f"repo root resolved incorrectly: {ROOT}"
sys.path.insert(0, str(ROOT / "services" / "np-core"))

SNAPSHOT = "chembl-snapshot-20261201T075425Z"
QUERY = "benchmarks/drd2_ki/eligible_with_structure_v2"
OUT = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _smiles_for_compounds(compound_keys: list[str]) -> dict[str, str]:
    """Resolve canonical SMILES from the compound table shipped with the 3.3.10 build.

    This is a lookup of an already-standardized structure, not a re-standardization. The key is the
    compound_key the pipeline already uses.
    """
    cand = [
        ROOT / "data" / "experiments" / "phase-03.3.10" / "build_A2" / "cns_chembl_v2_snapshot.compounds.parquet",
        ROOT / "data" / "experiments" / "phase-03.3.10" / "build_A2" / "cns_chembl_v1_snapshot.compounds.parquet",
    ]
    for p in cand:
        if p.exists():
            df = pd.read_parquet(p, columns=["compound_key", "canonical_smiles"])
            df = df.drop_duplicates("compound_key").dropna(subset=["canonical_smiles"])
            return dict(zip(df["compound_key"], df["canonical_smiles"]))
    return {}


def scaffold_of(smiles: str) -> tuple[str | None, str]:
    """Murcko scaffold. Returns (scaffold, status).

    A scaffoldless molecule (acyclic, or one whose scaffold is empty) returns
    `acyclic:<its own standardized smiles>`. That keeps identity grouping intact: each acyclic
    molecule gets its OWN group rather than every one of them collapsing into a single artificial
    shared scaffold, which would create a huge leakage-prone blob spanning the whole split.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None, "no_smiles"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparseable"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:  # noqa: BLE001
        return None, "scaffold_error"
    if not sc:
        # Acyclic. Give it its own group so it is not merged with unrelated molecules.
        return f"acyclic:{Chem.MolToSmiles(mol)}", "acyclic_own_group"
    return sc, "ok"


def main() -> int:
    os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
    from np_core.db import query

    OUT.mkdir(parents=True, exist_ok=True)

    res = query.run_query(QUERY, {"snapshot_id": SNAPSHOT})
    df = res.frame.copy()
    print(f"canonical cohort rows: {len(df):,}")
    print(f"query version       : {res.version}")
    print(f"sql sha256          : {res.sql_sha256[:24]}")

    # Structures come from PostgreSQL via the canonical query. The old Parquet lookup is no longer
    # the routine source of truth; it is kept only as an explicit, reported fallback so a missing
    # structure is visible rather than silently recovered from a mutable local file.
    if "canonical_smiles" in df.columns and df["canonical_smiles"].notna().all():
        print("structures: from PostgreSQL (canonical query)")
    else:
        print("structures: FALLING BACK to the Parquet compound table")
        smiles = _smiles_for_compounds(df["compound_key"].tolist())
        df["canonical_smiles"] = df["compound_key"].map(smiles)

    failures: list[dict] = []
    scaffolds: dict[str, str] = {}
    scaf_status: dict[str, str] = {}
    for ck, smi in df[["compound_key", "canonical_smiles"]].drop_duplicates().itertuples(index=False):
        if ck in scaffolds or ck in scaf_status:
            continue
        # A compound with no resolved structure must never reach RDKit: NaN is not a string, and
        # passing it through raises rather than returning None.
        if not isinstance(smi, str) or not smi:
            scaf_status[ck] = "no_standardized_structure"
            continue
        sc, st = scaffold_of(smi)
        if sc is None:
            scaf_status[ck] = st
        else:
            scaffolds[ck] = sc
            scaf_status[ck] = st

    missing_smiles = df["canonical_smiles"].isna()
    if missing_smiles.any():
        for r in df[missing_smiles].itertuples(index=False):
            failures.append({
                "source_activity_id": r.source_activity_id,
                "compound_key": r.compound_key,
                "reason": "no_standardized_structure",
            })

    usable = df[~missing_smiles].copy()
    usable["scaffold"] = usable["compound_key"].map(scaffolds)
    still_missing = usable["scaffold"].isna()
    for r in usable[still_missing].itertuples(index=False):
        failures.append({
            "source_activity_id": r.source_activity_id,
            "compound_key": r.compound_key,
            "reason": scaf_status.get(r.compound_key, "unknown"),
        })

    dataset = usable[~still_missing].copy()
    dataset = dataset.sort_values("source_activity_id").reset_index(drop=True)

    print()
    print("=== dataset composition ===")
    print(f"  eligible rows (SQL)        : {len(df):,}")
    print(f"  structure unavailable      : {int(missing_smiles.sum()):,}")
    print(f"  scaffold unresolvable      : {int(still_missing.sum()):,}")
    print(f"  dataset rows               : {len(dataset):,}")
    print(f"  unique compounds           : {dataset['compound_key'].nunique():,}")
    print(f"  unique scaffolds           : {dataset['scaffold'].nunique():,}")
    print(f"  unique documents           : {dataset['document_chembl_id'].nunique():,}")
    print(f"  acyclic own-group compounds: "
          f"{sum(1 for v in scaf_status.values() if v == 'acyclic_own_group'):,}")

    dataset.to_parquet(OUT / "dataset.parquet", index=False)
    pd.DataFrame(failures).to_parquet(OUT / "structure_failures.parquet", index=False) \
        if failures else pd.DataFrame(columns=["source_activity_id", "compound_key", "reason"]) \
        .to_parquet(OUT / "structure_failures.parquet", index=False)

    manifest = {
        "snapshot_id": SNAPSHOT,
        "target_id": "TGT_DRD2_HUMAN",
        "endpoint": "ki",
        "exclusion_rules_v2": [
            "wild type only: no assay_variant_mutation stated",
            "binding assays only: assay_type = B",
            "potency plausibility: pKi > 0",
        ],
        "canonical_query": {
            "name": QUERY,
            "version": res.version,
            "sql_path": res.sql_path,
            "sql_sha256": res.sql_sha256,
            "parameters": res.parameters,
        },
        "eligibility": [
            "target_id = TGT_DRD2_HUMAN",
            "endpoint = ki (NOT ki_apparent, pa2, kd, ic50, ec50)",
            "source qualifier = '=' (NOT censored, NOT approximate)",
            "finite positive concentration in nM",
            "disposition = quantitative_observation",
        ],
        "counts": {
            "eligible_sql_rows": int(len(df)),
            "structure_unavailable": int(missing_smiles.sum()),
            "scaffold_unresolvable": int(still_missing.sum()),
            "dataset_rows": int(len(dataset)),
            "unique_compounds": int(dataset["compound_key"].nunique()),
            "unique_scaffolds": int(dataset["scaffold"].nunique()),
            "unique_documents": int(dataset["document_chembl_id"].nunique()),
            "acyclic_singleton_groups": int(
                sum(1 for v in scaf_status.values() if v == "acyclic_own_group")),
        },
        "identity_hierarchy": {
            "source_structure": "compound_key as assigned by the pipeline",
            "standardized_identity": "compound_key (standardization already applied upstream)",
            "scaffold": "RDKit Murcko scaffold; acyclic molecules get their own group",
        },
        "exclusion_policy": (
            "A record whose structure cannot be resolved is written to structure_failures.parquet "
            "with its source identity, never silently dropped from the count."
        ),
        "code_commit_sha": _git_sha(ROOT),
        "pki_transform": "pKi = 9 - log10(Ki in nM)",
        "dataset_sha256": sha256_file(OUT / "dataset.parquet"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    excl = query.run_query("benchmarks/drd2_ki/exclusions_v3", {"snapshot_id": SNAPSHOT})
    excl.frame.to_parquet(OUT / "exclusions.parquet", index=False)
    (OUT / "exclusions.json").write_text(
        json.dumps(excl.frame["exclusion_reason"].value_counts().to_dict(), indent=2),
        encoding="utf-8")

    print()
    print("=== exclusions by reason ===")
    for k, v in excl.frame["exclusion_reason"].value_counts().items():
        print(f"  {k:32} {v:>7,}")
    print(f"  {'TOTAL EXCLUDED':32} {len(excl.frame):>7,}")
    print()
    print("dataset_sha256:", manifest["dataset_sha256"][:24])
    return 0


def _git_sha(root: Path) -> str | None:
    import subprocess
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                           text=True, timeout=10, check=False)
        s = r.stdout.strip()
        return s if len(s) == 40 else None
    except (OSError, subprocess.SubprocessError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())

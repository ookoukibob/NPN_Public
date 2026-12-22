"""Reusable cohort builder: construct, split and audit any registered target-endpoint benchmark.

This is the Phase 3.5 demonstration that a second and third cohort need CONFIGURATION and a
scientific contract, not a copied pipeline. The registry supplies the target, endpoint and query;
everything here is target-agnostic.

Per cohort it produces:
    dataset.parquet          the frozen cohort, from the canonical SQL query
    manifest.json            hashes, query version, counts, provenance
    exclusions.parquet       the exact complement with named reasons
    splits/<kind>/           compound-identity, scaffold-disjoint, document-holdout
    split_manifest.json      seed, fractions, crossings audit

Nothing target-specific appears below. If a future target needs a different rule, it belongs in its
eligible SQL and its registry contract - not in this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

S = "chembl-snapshot-20261201T075425Z"
OUT_ROOT = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"

SEED = 20261205
FRACTIONS = (0.70, 0.15, 0.15)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scaffold_of(smiles: str) -> tuple[str | None, str]:
    """Murcko scaffold. Acyclic molecules get their own group rather than a shared blob."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None, "no_structure"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparseable"
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:  # noqa: BLE001
        return None, "scaffold_error"
    if not sc:
        return f"acyclic:{Chem.MolToSmiles(mol)}", "acyclic_own_group"
    return sc, "ok"


def assign_groups(groups: np.ndarray, seed: int) -> dict[str, str]:
    """Group-level assignment. Sorted before shuffling so row order cannot affect the split."""
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    order = uniq[rng.permutation(len(uniq))]
    n = len(order)
    n_tr, n_va = int(round(n * FRACTIONS[0])), int(round(n * FRACTIONS[1]))
    out = {}
    for i, g in enumerate(order):
        out[g] = "train" if i < n_tr else ("validation" if i < n_tr + n_va else "test")
    return out


def build_splits(df: pd.DataFrame, out: Path, cid: str) -> dict:
    manifests = {}
    for kind, col in (("compound_identity", "compound_key"),
                      ("scaffold_disjoint", "scaffold"),
                      ("document_holdout", "document_chembl_id")):
        d = out / "splits" / kind
        d.mkdir(parents=True, exist_ok=True)
        groups = df[col].astype(str).to_numpy()
        mapping = assign_groups(groups, SEED)
        a = df.copy()
        a["partition"] = [mapping[g] for g in groups]

        # Prove the primary grouping held, recomputed from the emitted assignments.
        crossing = {label: int((a.groupby(c)["partition"].nunique() > 1).sum())
                    for c, label in (("compound_key", "compounds"),
                                     ("scaffold", "scaffolds"),
                                     ("document_chembl_id", "documents"))}
        primary = {"compound_identity": "compounds", "scaffold_disjoint": "scaffolds",
                   "document_holdout": "documents"}[kind]
        if crossing[primary] != 0:
            raise RuntimeError(f"{cid}/{kind}: {crossing[primary]} {primary} cross partitions")

        audit = {
            "cohort": cid, "split_kind": kind, "group_column": col, "seed": SEED,
            "fractions": list(FRACTIONS), "n_groups": len(mapping),
            "rows": {p: int((a["partition"] == p).sum()) for p in
                     ("train", "validation", "test")},
            "compounds": {p: int(a.loc[a["partition"] == p, "compound_key"].nunique())
                          for p in ("train", "validation", "test")},
            "scaffolds": {p: int(a.loc[a["partition"] == p, "scaffold"].nunique())
                          for p in ("train", "validation", "test")},
            "documents": {p: int(a.loc[a["partition"] == p, "document_chembl_id"].nunique())
                          for p in ("train", "validation", "test")},
            "crossings": crossing,
            "primary_key_crossings": crossing[primary],
            "missing_group_identity": int(
                (df[col].isna() | (df[col].astype(str) == "")).sum()),
        }
        a.to_parquet(d / "assignments.parquet", index=False)
        (d / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        manifests[kind] = audit
    return manifests


def build_one(cid: str, spec: dict) -> dict:
    from np_core.db import query

    out = OUT_ROOT / cid
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {cid} ===")

    # A stratified contract requires the caller to choose an assay context. The registry
    # supplies the default; passing it explicitly is what makes a mixed population visible
    # rather than accidental.
    from np_core.benchmarks.patterns import cohort_params

    params = cohort_params(S, assay_context=spec.get("default_assay_context"))
    e = query.run_query(spec["canonical_query"], params)
    df = e.frame.copy()
    print(f"  eligible rows from SQL: {len(df):,}")

    # Potency column name is endpoint-specific; the contract says which.
    potency_col = "pki" if spec["endpoint"].lower() == "ki" else "pic50"
    if potency_col not in df.columns:
        raise RuntimeError(
            f"{cid}: expected potency column {potency_col!r} from the canonical query; "
            f"got {list(df.columns)}")

    # Structures arrive from SQL; a missing structure is a recorded failure, never a silent drop.
    if "canonical_smiles" not in df.columns:
        raise RuntimeError(f"{cid}: canonical query does not return canonical_smiles")

    failures = []
    if df["canonical_smiles"].isna().any():
        for r in df[df["canonical_smiles"].isna()].itertuples(index=False):
            failures.append({"source_activity_id": r.source_activity_id,
                             "compound_key": r.compound_key,
                             "reason": "no_standardized_structure"})
        df = df[df["canonical_smiles"].notna()].copy()

    scaffolds, status = {}, {}
    for ck, smi in df[["compound_key", "canonical_smiles"]].drop_duplicates().itertuples(index=False):
        if ck in scaffolds or ck in status:
            continue
        sc, st = scaffold_of(smi)
        status[ck] = st
        if sc is not None:
            scaffolds[ck] = sc
    df["scaffold"] = df["compound_key"].map(scaffolds)
    unres = df["scaffold"].isna()
    if unres.any():
        for r in df[unres].itertuples(index=False):
            failures.append({"source_activity_id": r.source_activity_id,
                             "compound_key": r.compound_key,
                             "reason": status.get(r.compound_key, "unknown")})
        df = df[~unres].copy()

    df = df.sort_values("source_activity_id").reset_index(drop=True)
    df.to_parquet(out / "dataset.parquet", index=False)
    if failures:
        pd.DataFrame(failures).to_parquet(out / "structure_failures.parquet", index=False)

    # The exclusion ledger is a stratified query too: it must receive the SAME assay context as
    # eligibility, or its complement is computed against a different population and the
    # partition stops being exact.
    x = query.run_query(spec["exclusion_query"], params)
    x.frame.to_parquet(out / "exclusions.parquet", index=False)

    # Identity audit for this cohort.
    ident = {
        "compounds": int(df["compound_key"].nunique()),
        "distinct_structures": int(df["structure_sha256"].nunique())
        if "structure_sha256" in df.columns else None,
        "scaffolds": int(df["scaffold"].nunique()),
    }
    ident["compounds_equal_structures"] = (
        ident["compounds"] == ident["distinct_structures"]
        if ident["distinct_structures"] is not None else None)

    splits = build_splits(df, out, cid)

    manifest = {
        "cohort": cid,
        "snapshot_id": S,
        "target_id": spec["target_id"],
        "endpoint": spec["endpoint"],
        "potency_column": potency_col,
        "estimand": spec.get("estimand"),
        "assay_context_selected": spec.get("default_assay_context"),
        "assay_contexts_available": spec.get("assay_contexts"),
        "accepted_assay_context": spec.get("accepted_assay_context"),
        "semantic_restrictions": spec.get("semantic_restrictions"),
        "canonical_query": {"name": spec["canonical_query"], "version": e.version,
                            "sql_sha256": e.sql_sha256, "parameters": e.parameters},
        "exclusion_query": {"name": spec["exclusion_query"], "version": x.version,
                            "sql_sha256": x.sql_sha256},
        "counts": {
            "eligible_rows": int(len(df)),
            "compounds": ident["compounds"],
            "distinct_structures": ident["distinct_structures"],
            "scaffolds": ident["scaffolds"],
            "documents": int(df["document_chembl_id"].nunique()),
            "assays": int(df["assay_chembl_id"].nunique()),
            "structure_failures": len(failures),
            "excluded": int(len(x.frame)),
        },
        "identity": ident,
        "dataset_sha256": sha256_file(out / "dataset.parquet"),
        "seed": SEED,
        "fractions": list(FRACTIONS),
        "splits": splits,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"  dataset rows       : {len(df):,}")
    print(f"  compounds          : {ident['compounds']:,}")
    print(f"  distinct structures: {ident['distinct_structures']:,}")
    print(f"  scaffolds          : {ident['scaffolds']:,}")
    print(f"  documents          : {manifest['counts']['documents']:,}")
    print(f"  excluded           : {len(x.frame):,}")
    for kind, a in splits.items():
        print(f"  split {kind:20} rows={a['rows']} primary_crossings={a['primary_key_crossings']}")
    return manifest


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    args = ap.parse_args()

    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    done = {}
    for c in reg["candidates"]:
        if args.candidate and c["candidate_id"] != args.candidate:
            continue
        if c.get("status") not in ("ready", "exploratory"):
            print(f"skipping {c['candidate_id']}: status={c.get('status')}")
            continue
        if not c.get("canonical_query"):
            print(f"skipping {c['candidate_id']}: no canonical query registered")
            continue
        done[c["candidate_id"]] = build_one(c["candidate_id"], c)

    (OUT_ROOT / "cohort_manifests.json").write_text(
        json.dumps(done, indent=2), encoding="utf-8")
    print()
    print("cohorts built:", list(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())

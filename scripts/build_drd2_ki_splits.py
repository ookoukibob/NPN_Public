"""Leakage-resistant split construction for the DRD2 Ki benchmark.

Three splits answer three different questions and are never presented as interchangeable:

  compound_identity  all measurements of one compound stay together
                     -> can a model predict for an UNSEEN COMPOUND?
  scaffold_disjoint  all molecules sharing a Murcko scaffold stay together
                     -> can it extrapolate to an UNSEEN CHEMOTYPE?
  document_holdout   all measurements from one source document stay together
                     -> does it hold up on UNSEEN LITERATURE?

Grouping is enforced by construction and then PROVEN by an audit that recomputes the overlap from
the emitted assignments. A split that cannot demonstrate zero group leakage fails.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
assert (ROOT / "services" / "np-core").is_dir(), f"repo root resolved incorrectly: {ROOT}"

DATA = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"
OUT = DATA / "splits"

#: Fixed so every split is reproducible from the manifest alone.
SEED = 20261203
#: 70/15/15 by group. A 15% test partition of 3,499 scaffolds is ~525 groups: ample for stable
#: estimates without starving training.
FRACTIONS = (0.70, 0.15, 0.15)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assign_groups(groups: np.ndarray, seed: int, fractions=FRACTIONS) -> dict[str, str]:
    """Assign whole groups to partitions. Deterministic given the seed.

    Groups are sorted before shuffling so the result depends on the SET of groups and the seed, not
    on the row order of the input frame - a shuffled input must produce the same split.
    """
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    shuffled = uniq[perm]
    n = len(shuffled)
    n_train = int(round(n * fractions[0]))
    n_val = int(round(n * fractions[1]))
    out = {}
    for i, g in enumerate(shuffled):
        if i < n_train:
            out[g] = "train"
        elif i < n_train + n_val:
            out[g] = "validation"
        else:
            out[g] = "test"
    return out


def build(kind: str, df: pd.DataFrame, group_col: str, seed: int) -> tuple[pd.DataFrame, dict]:
    groups = df[group_col].astype(str).to_numpy()
    mapping = assign_groups(groups, seed)
    assigned = df.copy()
    assigned["partition"] = [mapping[g] for g in groups]

    audit = {
        "split_kind": kind,
        "group_column": group_col,
        "seed": seed,
        "fractions": list(FRACTIONS),
        "n_groups": int(len(mapping)),
        "rows": {p: int((assigned["partition"] == p).sum()) for p in ("train", "validation", "test")},
        "compounds": {p: int(assigned.loc[assigned["partition"] == p, "compound_key"].nunique())
                      for p in ("train", "validation", "test")},
        "scaffolds": {p: int(assigned.loc[assigned["partition"] == p, "scaffold"].nunique())
                      for p in ("train", "validation", "test")},
        "documents": {p: int(assigned.loc[assigned["partition"] == p, "document_chembl_id"].nunique())
                      for p in ("train", "validation", "test")},
    }

    # Prove the grouping held. Recomputed from the emitted assignments, not from the mapping.
    leaked = {}
    for col, label in (("compound_key", "compounds"), ("scaffold", "scaffolds"),
                       ("document_chembl_id", "documents")):
        per_group = assigned.groupby(col)["partition"].nunique()
        leaked[label] = int((per_group > 1).sum())
    audit["groups_crossing_partitions"] = leaked
    audit["leak_free"] = all(v == 0 for v in leaked.values())

    # A group that legitimately defines the split cannot "leak" across itself, so for the split's own
    # grouping column the check is the definition, and for the others it is a real finding.
    primary = {"compound_identity": "compounds", "scaffold_disjoint": "scaffolds",
               "document_holdout": "documents"}[kind]
    if leaked[primary] != 0:
        raise RuntimeError(f"{kind}: {leaked[primary]} {primary} cross partitions")
    return assigned, audit


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA / "dataset.parquet")
    print(f"dataset rows: {len(df):,}")

    # Document identity must be complete for document holdout to mean anything.
    missing_doc = df["document_chembl_id"].isna() | (df["document_chembl_id"].astype(str) == "")
    if missing_doc.any():
        print(f"  WARNING: {int(missing_doc.sum()):,} rows have no document id; recorded in the audit")

    manifests = {}
    for kind, col in (
        ("compound_identity", "compound_key"),
        ("scaffold_disjoint", "scaffold"),
        ("document_holdout", "document_chembl_id"),
    ):
        d = OUT / kind
        d.mkdir(parents=True, exist_ok=True)
        assigned, audit = build(kind, df, col, SEED)
        audit["rows_missing_group_identity"] = int(
            (df[col].isna() | (df[col].astype(str) == "")).sum())
        assigned.to_parquet(d / "assignments.parquet", index=False)
        (d / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        manifests[kind] = audit

        print()
        print(f"=== {kind} (grouped by {col}) ===")
        for p in ("train", "validation", "test"):
            print(f"  {p:11} rows={audit['rows'][p]:>6,}  compounds={audit['compounds'][p]:>5,}  "
                  f"scaffolds={audit['scaffolds'][p]:>5,}  docs={audit['documents'][p]:>4,}")
        print(f"  crossing partitions: {audit['groups_crossing_partitions']}")
        print(f"  leak-free: {audit['leak_free']}")
        if not audit["leak_free"]:
            print("  NOTE: a non-primary group crossing is reported, not hidden")

    (OUT / "split_manifest.json").write_text(
        json.dumps({"seed": SEED, "fractions": list(FRACTIONS), "splits": manifests}, indent=2),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

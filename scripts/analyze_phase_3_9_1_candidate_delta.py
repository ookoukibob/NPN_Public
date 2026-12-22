"""Phase 3.9.1 machine-verifiable candidate comparison (old vs new dataset).

Reads the immutable `cns_chembl_candidate_20261215` and the remediated
`cns_chembl_candidate_20261218` parquet/manifest/pointer/declaration files and
prints a deterministic JSON summary of hashes, shapes, semantic distributions,
G-02 INHIBITOR transitions and G-03 modality/effect invariants.

Usage:
    python scripts/analyze_phase_3_9_1_candidate_delta.py [--output PATH]

No database, network or writes to candidate artifacts are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OLD_ID = "cns_chembl_candidate_20261215"
NEW_ID = "cns_chembl_candidate_20261218"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def analyze(repo: Path = REPO) -> dict:
    old_dir = repo / "data" / "candidates" / OLD_ID
    new_dir = repo / "data" / "candidates" / NEW_ID
    old_parquet = old_dir / f"{OLD_ID}.activities.parquet"
    new_parquet = new_dir / f"{NEW_ID}.activities.parquet"
    old = pd.read_parquet(old_parquet)
    new = pd.read_parquet(new_parquet)

    files = {}
    for path in (
        old_parquet, old_dir / f"{OLD_ID}.manifest.json", old_dir / "pointer.json",
        old_dir / "version_declaration.json", new_parquet,
        new_dir / f"{NEW_ID}.manifest.json", new_dir / "pointer.json",
        new_dir / "version_declaration.json",
    ):
        files[str(path.relative_to(repo)).replace("\\", "/")] = {
            "bytes": path.stat().st_size, "sha256": sha256(path),
        }

    old_mech = old["mechanism"]
    new_mech = new["mechanism"]
    sel_inh = new["source_action_type"].fillna("").str.strip().str.upper().eq("INHIBITOR")
    old_f_binding = old["assay_type"].eq("F") & old_mech.eq("binding_only")
    ic_old = old_mech.eq("binding_only") & old["endpoint"].astype(str).str.lower().isin(["ic50", "ec50"])
    old_ant = old_mech.eq("antagonist")

    result = {
        "dataset_ids": {"old": OLD_ID, "new": NEW_ID},
        "files": files,
        "shape": {"old": list(old.shape), "new": list(new.shape)},
        "new_columns": sorted(set(new.columns) - set(old.columns)),
        "old_dtypes_preserved": bool(old.dtypes.equals(new[old.columns].dtypes)),
        "common_changed_columns": [c for c in old.columns if not old[c].equals(new[c])],
        "activity_ids_same_ordered": bool(old["activity_id"].astype(str).equals(new["activity_id"].astype(str))),
        "activity_ids_unique": bool(new["activity_id"].astype(str).is_unique),
        "disposition_same": bool(old["disposition"].astype(str).equals(new["disposition"].astype(str))),
        "disposition_old": _counts(old["disposition"]),
        "disposition_new": _counts(new["disposition"]),
        "mechanism_changed_rows": int((old_mech.fillna("NULL") != new_mech.fillna("NULL")).sum()),
        "mechanism_old": _counts(old_mech),
        "mechanism_new": _counts(new_mech),
        "semantic_nulls_new": {
            c: int(new[c].isna().sum())
            for c in ("source_action_type", "target_family", "assay_modality", "functional_effect")
        },
        "target_family_new": _counts(new["target_family"]),
        "assay_modality_new": _counts(new["assay_modality"]),
        "functional_effect_new": _counts(new["functional_effect"]),
        "g02": {
            "raw_inhibitor_candidate_rows": int(sel_inh.sum()),
            "old_mechanism_of_inhibitor_rows": _counts(old.loc[sel_inh, "mechanism"]),
            "new_mechanism_of_inhibitor_rows": _counts(new.loc[sel_inh, "mechanism"]),
            "new_inhibitor_antagonist_rows": int(new.loc[sel_inh, "mechanism"].eq("antagonist").sum()),
            "old_antagonist_rows": int(old_ant.sum()),
            "old_antagonist_to_new": _counts(new.loc[old_ant, "mechanism"]),
        },
        "g03": {
            "old_f_binding_only": int(old_f_binding.sum()),
            "new_f_binding_only": int((new["assay_type"].eq("F") & new_mech.eq("binding_only")).sum()),
            "old_f_binding_only_to_new_mechanism": _counts(new.loc[old_f_binding, "mechanism"]),
            "old_lowercase_ic50_ec50_binding_only": {
                "n": int(ic_old.sum()),
                "old_assay_type": _counts(old.loc[ic_old, "assay_type"]),
                "new_assay_type": _counts(new.loc[ic_old, "assay_type"]),
                "new_mechanism": _counts(new.loc[ic_old, "mechanism"]),
                "new_modality": _counts(new.loc[ic_old, "assay_modality"]),
                "new_functional_effect": _counts(new.loc[ic_old, "functional_effect"]),
                "new_source_action": _counts(new.loc[ic_old, "source_action_type"]),
            },
            "new_binding_only_by_modality": _counts(new.loc[new_mech.eq("binding_only"), "assay_modality"]),
            "new_binding_only_by_endpoint": _counts(new.loc[new_mech.eq("binding_only"), "endpoint"]),
            "new_binding_only_by_source_action": _counts(new.loc[new_mech.eq("binding_only"), "source_action_type"]),
            "new_functional_rows_functional_effect_null": int(new.loc[new["assay_type"].eq("F"), "functional_effect"].isna().sum()),
            "new_nonfunctional_rows_functional_effect_nonnull": int(new.loc[~new["assay_type"].astype(str).eq("F"), "functional_effect"].notna().sum()),
            "new_functional_effect_unknown_rows": int(new["functional_effect"].eq("unknown").sum()),
            "new_functional_effect_explicit_rows": int(
                new["functional_effect"].notna().sum() - new["functional_effect"].eq("unknown").sum()
            ),
            "new_unknown_to_new_binding_only": int((old_mech.eq("unknown") & new_mech.eq("binding_only")).sum()),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="optional path to write the JSON (default: stdout)")
    args = parser.parse_args()
    payload = json.dumps(analyze(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

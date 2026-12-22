"""Phase 3.9.1.1 candidate delta: 20261218 (semantic 1.2.0) -> 20261219 (semantic 1.3.0).

Deterministic read-only comparison of the immutable prior candidate and the mapping-review
candidate. Prints JSON (or writes --output) with hashes, shape, changed columns/rows,
mapping-change breakdown and invariants. No artifact is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OLD_ID = "cns_chembl_candidate_20261218"
NEW_ID = "cns_chembl_candidate_20261219"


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
    changed = old["mechanism"].fillna("NULL") != new["mechanism"].fillna("NULL")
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
    return {
        "dataset_ids": {"old": OLD_ID, "new": NEW_ID},
        "files": files,
        "shape": {"old": list(old.shape), "new": list(new.shape)},
        "columns_identical": list(old.columns) == list(new.columns),
        "rows_added": int(len(new) - len(old)),
        "activity_ids_same_ordered": bool(
            old["activity_id"].astype(str).equals(new["activity_id"].astype(str))
        ),
        "activity_ids_unique": bool(new["activity_id"].astype(str).is_unique),
        "disposition_same": bool(old["disposition"].astype(str).equals(new["disposition"].astype(str))),
        "null_counts_same": bool((old.isna().sum() == new.isna().sum()).all()),
        "common_changed_columns": [c for c in old.columns if not old[c].equals(new[c])],
        "mechanism_changed_rows": int(changed.sum()),
        "changed_activity_ids": sorted(new.loc[changed, "activity_id"].astype(str).tolist()),
        "mechanism_old": _counts(old["mechanism"]),
        "mechanism_new": _counts(new["mechanism"]),
        "changed_from": _counts(old.loc[changed, "mechanism"]),
        "changed_to": _counts(new.loc[changed, "mechanism"]),
        "changed_by_action_family_modality_new_mechanism": {
            "|".join(map(str, k)): int(v)
            for k, v in new.loc[changed].groupby(
                ["source_action_type", "target_family", "assay_modality", "mechanism"]
            ).size().items()
        },
        "source_action_type_changed": int(
            (old["source_action_type"].fillna("NULL") != new["source_action_type"].fillna("NULL")).sum()
        ),
        "modality_changed": int((old["assay_modality"] != new["assay_modality"]).sum()),
        "functional_effect_changed": int(
            (old["functional_effect"].fillna("NULL") != new["functional_effect"].fillna("NULL")).sum()
        ),
        "invariants": {
            "only_mechanism_changed": (
                [c for c in old.columns if not old[c].equals(new[c])] == ["mechanism"]
            ),
            "changed_rows_82": int(changed.sum()) == 82,
            "all_changed_to_unknown": bool(new.loc[changed, "mechanism"].eq("unknown").all()),
            "no_activator_agonist": int(
                (new["source_action_type"].eq("ACTIVATOR") & new["mechanism"].eq("agonist")).sum()
            ) == 0,
            "no_receptor_channel_blocker": int(
                (
                    new["source_action_type"].eq("BLOCKER")
                    & new["target_family"].isin(["gpcr", "nuclear_receptor"])
                    & new["mechanism"].eq("channel_blocker")
                ).sum()
            ) == 0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    payload = json.dumps(analyze(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

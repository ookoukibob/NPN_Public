"""Reproducible label-integrity audit — every number in label-integrity-finding.md.

    python scripts/audit_label_integrity.py
    python scripts/audit_label_integrity.py --data-root data --json data/label_audit.json

Reads the raw ChEMBL cache and the built dataset, joins on `activity_id` (which the build stores
as `source_record_id`), and reports the contamination at corpus, target and trained-target level.

This is an **audit**: it writes no dataset and touches no artifact.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

#: Comment spellings that assert the compound did not bind. Matched case-insensitively and by
#: exact value or the `inactive at …` prefix, never by substring — `"active"` is a substring of
#: `"inactive"`, and a substring test would classify 4 201 genuine actives as inactive.
INACTIVE_COMMENTS = frozenset({"inactive", "not active"})
INACTIVE_PREFIXES = ("inactive at",)

#: Comments that must never become a positive label through a default.
NON_ACTIVE_COMMENTS = frozenset(
    {
        "not determined",
        "no data",
        "not tested",
        "inconclusive",
    }
)


def _is_inactive(comment: str) -> bool:
    low = comment.strip().lower()
    return low in INACTIVE_COMMENTS or low.startswith(INACTIVE_PREFIXES)


def scan_cache(cache: Path) -> tuple[dict[str, dict[str, Any]], Counter]:
    """Return ``{activity_id: annotation}`` for inactive records, plus the comment histogram."""
    annotated: dict[str, dict[str, Any]] = {}
    histogram: Counter = Counter()
    files = sorted(cache.rglob("chembl_act_*.json"))
    if not files:
        raise SystemExit(f"no activity cache under {cache}; pass --data-root")
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for act in payload.get("activities") or []:
            comment = (act.get("activity_comment") or "").strip()
            if not comment:
                continue
            histogram[comment] += 1
            if not _is_inactive(comment):
                continue
            aid = str(act.get("activity_id") or "")
            if not aid:
                continue
            annotated[aid] = {
                "comment": comment,
                "endpoint": act.get("standard_type"),
                "value": act.get("standard_value"),
                "relation": act.get("standard_relation"),
                "organism": act.get("target_organism"),
                "chembl_target": act.get("target_chembl_id"),
            }
    return annotated, histogram


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--json", default=None)
    ap.add_argument("--trained-model", default=None,
                    help="path to boosted_target_clf.joblib; enables the trained-target table")
    args = ap.parse_args()

    root = Path(args.data_root)
    annotated, histogram = scan_cache(root / "cache")

    print(f"inactive-like comment values : {sorted(INACTIVE_COMMENTS)} + {list(INACTIVE_PREFIXES)}")
    print(f"annotated activity_ids       : {len(annotated):,}")
    print("\ntop comment values overall:")
    for text, n in histogram.most_common(12):
        mark = "INACTIVE" if _is_inactive(text) else (
            "NON-ACTIVE" if text.strip().lower() in NON_ACTIVE_COMMENTS else ""
        )
        print(f"  {n:7,d}  {text[:64]!r:66} {mark}")

    manifest = json.loads((root / "datasets" / "cns_chembl_v1.manifest.json").read_text("utf-8"))
    acts = pd.read_parquet(root / "datasets" / manifest["activity_file"])
    acts["_aid"] = acts["source_record_id"].astype(str)
    acts["_dirty"] = acts["_aid"].isin(annotated)
    hit = acts[acts["_dirty"]]

    print(f"\n=== join on activity_id ===")
    print(f"  annotated ids                : {len(annotated):,}")
    print(f"  build rows matching          : {len(hit):,}  ({len(hit)/len(acts):.3%} of {len(acts):,})")
    print(f"  distinct targets             : {hit['target_id'].nunique()}")
    print(f"  distinct compounds           : {hit['compound_key'].nunique()}")
    print(f"  distinct (compound,target)   : {hit[['compound_key','target_id']].drop_duplicates().shape[0]}")
    print(f"  endpoint split               : {hit['endpoint'].value_counts().to_dict()}")
    print(f"  qualifier split              : {hit['qualifier'].value_counts().to_dict()}")

    trained: list[str] = []
    model_path = Path(args.trained_model) if args.trained_model else root / "models" / "boosted_target_clf.joblib"
    if model_path.exists():
        import joblib

        trained = sorted(joblib.load(model_path)["models"])

    per_target: dict[str, dict[str, Any]] = {}
    scope = trained or sorted(acts["target_id"].unique())
    for tid in scope:
        sub = acts[acts["target_id"] == tid]
        n = len(sub)
        d = int(sub["_dirty"].sum())
        per_target[tid] = {
            "rows": n,
            "contaminated_rows": d,
            "fraction": round(d / n, 6) if n else 0.0,
            "compounds": int(sub["compound_key"].nunique()),
            "contaminated_compounds": int(sub.loc[sub["_dirty"], "compound_key"].nunique()),
        }

    if trained:
        print(f"\n=== contamination of the {len(trained)} TRAINED targets ===")
        print(f"{'target':26s} {'rows':>6s} {'dirty':>6s} {'share':>8s}")
        for tid, m in sorted(per_target.items(), key=lambda kv: -kv[1]["fraction"]):
            if m["fraction"] == 0:
                continue
            print(
                f"{tid:26s} {m['rows']:6d} {m['contaminated_rows']:6d} {m['fraction']:8.2%}"
            )
        clean = sum(1 for m in per_target.values() if m["contaminated_rows"] == 0)
        print(f"\n  targets with ZERO contaminated rows: {clean} / {len(trained)}")
        total_d = sum(m["contaminated_rows"] for m in per_target.values())
        total_n = sum(m["rows"] for m in per_target.values())
        print(f"  contaminated rows among trained   : {total_d:,} of {total_n:,} "
              f"({total_d/total_n:.2%})")

    payload = {
        "inactive_comments": sorted(INACTIVE_COMMENTS),
        "annotated_activity_ids": len(annotated),
        "build_rows_affected": int(len(hit)),
        "build_rows_total": int(len(acts)),
        "fraction": round(len(hit) / len(acts), 6),
        "per_target": per_target,
        "trained_targets_scope": bool(trained),
        "comment_histogram_top": dict(histogram.most_common(30)),
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"\n-> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

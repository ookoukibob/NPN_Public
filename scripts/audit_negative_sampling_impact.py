"""Workstream D: historical negative-sampling impact.

Two separate questions, which the previous phase conflated:

1. **Does the candidate pool change?** Deterministic set arithmetic — answerable exactly.
2. **Does the actual selected sample change?** Depends on whether the draw is stable under a
   corpus change. `build_negatives` uses `candidates.sample(n, random_state=tseed)`, which selects
   row *positions*; inserting compounds into the corpus shifts every later position.

This script answers both, with a control proving the draw is deterministic so any difference is
attributable to the corpus change alone.

Read-only: touches no dataset, artifact or manifest.

    python scripts/audit_negative_sampling_impact.py --data-root data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from np_core.bench.negatives import build_negatives

INACTIVE_EXACT = frozenset({"inactive", "not active"})
INACTIVE_PREFIXES = ("inactive at",)
SEED = 0
RATIO = 1.0
SCHEME = "property_matched"


def is_inactive(comment: str) -> bool:
    low = (comment or "").strip().lower()
    return low in INACTIVE_EXACT or low.startswith(INACTIVE_PREFIXES)


def contaminated_activity_ids(cache: Path) -> set[str]:
    ids: set[str] = set()
    for p in cache.rglob("chembl_act_*.json"):
        payload = json.loads(p.read_text(encoding="utf-8"))
        for act in payload.get("activities") or []:
            if is_inactive(act.get("activity_comment")):
                aid = str(act.get("activity_id") or "")
                if aid:
                    ids.add(aid)
    return ids


def draw_keys(target_id, positives, corpus) -> set[str]:
    ns = build_negatives(
        target_id=target_id,
        positives=positives,
        corpus=corpus,
        scheme=SCHEME,
        ratio=RATIO,
        seed=SEED,
        globally_labeled=None,  # corpus is already restricted to the eligible pool
    )
    pairs = ns.pairs
    if pairs is None or len(pairs) == 0:
        return set()
    return set(pairs["compound_key"].astype(str))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default="data/scratch/negative_sample_impact.md")
    ap.add_argument("--control", type=int, default=20,
                    help="how many targets to redraw from the SAME corpus as a determinism control")
    args = ap.parse_args()

    root = Path(args.data_root)
    ann = contaminated_activity_ids(root / "cache")
    if not ann:
        raise SystemExit("no annotated activity ids found; pass --data-root")

    ds = root / "datasets"
    manifest = json.loads((ds / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8"))
    acts = pd.read_parquet(ds / manifest["activity_file"])
    cmps = pd.read_parquet(ds / manifest["compound_file"])
    acts["_aid"] = acts["source_record_id"].astype(str)
    acts["_dirty"] = acts["_aid"].isin(ann)

    universe = set(cmps["compound_key"].astype(str))
    active_any = set(acts["compound_key"].astype(str))
    latent = universe - active_any
    dirty = set(acts.loc[acts["_dirty"], "compound_key"].astype(str))
    clean = set(acts.loc[~acts["_dirty"], "compound_key"].astype(str))
    released = dirty - clean

    corpus_now = cmps[cmps["compound_key"].astype(str).isin(latent)].copy()
    corpus_fix = cmps[cmps["compound_key"].astype(str).isin(latent | released)].copy()

    pos_by = {
        t: g.drop_duplicates("compound_key")[["compound_key"]]
        for t, g in acts.groupby("target_id")
    }

    print(f"compound universe                    : {len(universe):,}")
    print(f"with >=1 activity row (excluded)     : {len(active_any):,}")
    print(f"latent pool today                    : {len(latent):,}")
    print(f"released by the label correction     : {len(released):,}")
    print(f"corrected pool                       : {len(latent | released):,}")
    print()

    print("=== CONTROL: redraw from the SAME corpus ===")
    unstable = 0
    for tid in list(pos_by)[: args.control]:
        if draw_keys(tid, pos_by[tid], corpus_now) != draw_keys(tid, pos_by[tid], corpus_now):
            unstable += 1
    print(f"targets whose two draws differ: {unstable}/{min(args.control, len(pos_by))}")
    print("=> non-zero would mean the comparison is meaningless; zero makes it causal.")
    print()

    rows = []
    for tid, g in sorted(acts.groupby("target_id")):
        a = draw_keys(tid, pos_by[tid], corpus_now)
        b = draw_keys(tid, pos_by[tid], corpus_fix)
        inter, union = a & b, a | b
        rows.append(
            {
                "target": tid,
                # Direct contamination is a property of THIS target: rows of this target
                # whose own source annotation says inactive.
                "direct_contaminated": len(
                    set(g.loc[g["_dirty"], "compound_key"].astype(str))
                ),
                "n_now": len(a),
                "n_fix": len(b),
                "shared": len(inter),
                "changed": len(a ^ b),
                "jaccard": len(inter) / len(union) if union else 1.0,
            }
        )
    df = pd.DataFrame(rows).sort_values("jaccard")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Historical negative-sampling impact (generated)",
        "",
        f"seed={SEED} ratio={RATIO} scheme={SCHEME}",
        f"corpus today={len(corpus_now):,} corrected={len(corpus_fix):,} released={len(released):,}",
        f"determinism control: {unstable} unstable of {min(args.control, len(pos_by))}",
        "",
        "| target | direct contaminated | n today | n corrected | shared | changed | jaccard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['target']} | {r['direct_contaminated']} | {r['n_now']} | {r['n_fix']} | "
            f"{r['shared']} | {r['changed']} | {r['jaccard']:.3f} |"
        )
    out.write_text("\n".join(lines), encoding="utf-8")

    zero = df[df["direct_contaminated"] == 0]
    print(f"targets compared                              : {len(df)}")
    print(f"mean Jaccard                                  : {df['jaccard'].mean():.4f}")
    print(f"targets with an identical sample              : {int((df['jaccard'] >= 0.9999).sum())}")
    print()
    print("=== targets with ZERO direct contamination ===")
    print(f"count                                          : {len(zero)}")
    print(f"mean Jaccard                                   : {zero['jaccard'].mean():.4f}")
    print(f"identical sample                               : {int((zero['jaccard'] >= 0.9999).sum())}")
    print(f"sample changed at all                          : {int((zero['changed'] > 0).sum())}")
    print()
    big = df[df["n_now"] > 100]
    if len(big):
        print(f"=== {len(big)} targets with >100 negatives (where a near-1 Jaccard would be expected "
              "if the draw were stable) ===")
        print(f"mean Jaccard {big['jaccard'].mean():.4f}  min {big['jaccard'].min():.4f}")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the structure-level leakage audit against a real evaluation's splits.

The v5 evaluation already carries the split membership (as index hashes, not indices), so
this script rebuilds the exact same partitions with the same function and the same seed,
then audits them with `np_core.bench.structure_audit`.

It also reproduces the *reported* number's provenance: the training table built by
`scripts/train_models.py` de-duplicates (target, compound) pairs, and that de-duplication is
itself a leakage surface, so the audit runs on the same pair table the model was trained on.

    python scripts/audit_leakage.py --evaluation-tag v5
    python scripts/audit_leakage.py --json > data/benchmarks/leakage_audit_v5.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.splits import audit_split, compute_scaffolds, has_fatal, make_split  # noqa: E402
from np_core.bench.structure_audit import (  # noqa: E402
    audit_homologous_targets,
    audit_publications,
    audit_structures,
    audit_target_families,
)

DATASETS = ROOT / "data" / "datasets"
BENCH = ROOT / "data" / "benchmarks"


def load_pairs(manifest: dict[str, Any], *, max_targets: int, per_target: int,
               scheme: str, seed: int) -> pd.DataFrame:
    """Rebuild the exact training table used by train_models.build_pairs.

    Imported from the training script rather than re-implemented: an audit that rebuilds
    the table differently is auditing a different experiment.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_models import build_pairs

    acts = pd.read_parquet(DATASETS / manifest["activity_file"])
    pairs, _neg_notes = build_pairs(
        acts,
        max_targets=max_targets,
        per_target=per_target,
        scheme=scheme,
        ratio=1.0,
        seed=seed,
    )
    pairs = pairs.drop_duplicates(["target_id", "compound_key"])
    meta = acts.groupby("target_id").agg(
        target_family=("target_family", "first"),
        target_subfamily=("target_subfamily", "first"),
        gene_symbol=("gene_symbol", "first"),
    )
    pairs = pairs.merge(meta, on="target_id", how="left")
    if "document_year" in acts.columns:
        years = acts.groupby("target_id")["document_year"].median()
        pairs["document_year"] = pairs["target_id"].map(years)
    if "replication_group" not in pairs.columns:
        # pair-level publication identity: the set of documents that measured this pair
        docs = (
            acts.groupby(["target_id", "compound_key"])["replication_group"]
            .apply(lambda s: "|".join(sorted({str(x) for x in s.dropna()})))
            .rename("replication_group")
            .reset_index()
        )
        pairs = pairs.merge(docs, on=["target_id", "compound_key"], how="left")
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation-tag", default="v5")
    ap.add_argument("--max-targets", type=int, default=40)
    ap.add_argument("--per-target", type=int, default=250)
    ap.add_argument("--negatives", default="property_matched")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    pairs = load_pairs(
        manifest, max_targets=args.max_targets, per_target=args.per_target,
        scheme=args.negatives, seed=args.seed,
    )
    print(f"pairs: {len(pairs)} ({int(pairs['label'].sum())} positive, "
          f"{int((pairs['label'] == 0).sum())} negative)", file=sys.stderr)

    report: dict[str, Any] = {
        "evaluation_tag": args.evaluation_tag,
        "n_pairs": int(len(pairs)),
        "n_positives": int(pairs["label"].sum()),
        "config": {
            "max_targets": args.max_targets,
            "per_target": args.per_target,
            "negatives": args.negatives,
            "seed": args.seed,
        },
        "splits": {},
    }

    for kind in ("scaffold", "drug_cold", "target_cold"):
        split = make_split(
            pairs, kind, seed=args.seed, test_frac=0.2, valid_frac=0.1,
            family_column="target_family", year_column="document_year",
        )
        legacy = audit_split(pairs, split)
        structure = audit_structures(
            pairs, train_idx=split.train_idx, test_idx=split.test_idx, split_kind=kind
        )
        publications = audit_publications(
            pairs, train_idx=split.train_idx, test_idx=split.test_idx
        )
        targets = audit_target_families(
            pairs, train_idx=split.train_idx, test_idx=split.test_idx
        )
        homology = audit_homologous_targets(
            pairs, train_idx=split.train_idx, test_idx=split.test_idx
        )

        n_test = len(split.test_idx)
        exact_test_rows = sum(x.n_test_rows for x in structure.leaks.get("exact_inchikey", []))
        skeleton_test_rows = sum(x.n_test_rows for x in structure.leaks.get("skeleton_key", []))

        report["splits"][kind] = {
            "sizes": split.sizes(),
            "manifest_hash": split.manifest_hash(),
            "legacy_audit_fatal": sum(1 for f in legacy if f.severity == "fatal"),
            "legacy_audit_checks": [f.to_dict() for f in legacy],
            "structure": {
                **structure.to_dict(),
                "exact_duplicate_test_rows": exact_test_rows,
                "exact_duplicate_fraction": round(exact_test_rows / n_test, 4) if n_test else 0.0,
                "stereoisomer_test_rows": skeleton_test_rows,
                "stereoisomer_fraction": round(skeleton_test_rows / n_test, 4) if n_test else 0.0,
            },
            "publications_shared": [p.to_dict() for p in publications[:20]],
            "n_publications_shared": len(publications),
            "targets_in_both": [t.to_dict() for t in targets[:20]],
            "n_targets_in_both": len(targets),
            "homology": homology,
        }

    # ------------------------------------------------------------ verdicts
    verdicts: list[dict[str, Any]] = []
    for kind, block in report["splits"].items():
        exact = block["structure"]["exact_duplicate_fraction"]
        scored = block["structure"]["stereoisomer_fraction"]
        if kind in ("drug_cold", "target_cold"):
            if exact > 0:
                verdicts.append({
                    "split": kind, "severity": "fatal",
                    "finding": f"{exact:.1%} of test rows share an exact InChIKey with training",
                })
        if scored > 0.05:
            verdicts.append({
                "split": kind, "severity": "warning",
                "finding": f"{scored:.1%} of test rows share an InChIKey skeleton with training "
                           "(stereoisomers) — enantiomer-resolved claims are not supported",
            })
        if block["n_publications_shared"]:
            verdicts.append({
                "split": kind, "severity": "warning",
                "finding": f"{block['n_publications_shared']} publication group(s) contribute to "
                           "both sides; those rows are not independent evidence",
            })
        if kind == "target_cold":
            hom = block["homology"]
            if hom.get("available") and hom.get("n_unseen_sharing_a_subfamily_with_train"):
                verdicts.append({
                    "split": kind, "severity": "warning",
                    "finding": f"{hom['n_unseen_sharing_a_subfamily_with_train']} of "
                               f"{hom['n_unseen_test_targets']} unseen test targets share a "
                               "subfamily with a training target — this is within-family "
                               "interpolation, not cross-family generalisation",
                })
    report["verdicts"] = verdicts

    if args.json:
        print(json.dumps(report, indent=1, default=str))
    else:
        for kind, block in report["splits"].items():
            s = block["structure"]
            print(f"\n=== {kind} ===")
            print(f"  sizes: {block['sizes']}  manifest {block['manifest_hash']}")
            print(f"  legacy fatal findings: {block['legacy_audit_fatal']}")
            print(f"  exact-InChIKey duplication in test: {s['exact_duplicate_test_rows']} rows "
                  f"({s['exact_duplicate_fraction']:.1%})")
            print(f"  shared-skeleton (stereoisomer) test rows: {s['stereoisomer_test_rows']} "
                  f"({s['stereoisomer_fraction']:.1%})")
            print(f"  publications on both sides: {block['n_publications_shared']}")
            print(f"  targets on both sides: {block['n_targets_in_both']}")
            hom = block["homology"]
            if hom.get("available"):
                print(f"  unseen test targets: {hom['n_unseen_test_targets']}, "
                      f"sharing a subfamily with train: "
                      f"{hom['n_unseen_sharing_a_subfamily_with_train']}")
        print("\n=== verdicts ===")
        if not verdicts:
            print("  none")
        for v in verdicts:
            print(f"  [{v['severity'].upper()}] {v['split']}: {v['finding']}")

    out = BENCH / f"leakage_audit_{args.evaluation_tag}.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

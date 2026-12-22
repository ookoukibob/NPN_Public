"""Attach a measured applicability domain to the shipped boosted-classifier artifact.

The model card claimed an applicability domain; the artifact had none, so serving returned
`in_domain=None` for every prediction. This script builds the reference from the training data
and rewrites the artifact with it.

It does **not** select thresholds. The domain it attaches uses the thresholds recorded in
`data/benchmarks/applicability_calibration.json`, and refuses to run if that file says the
calibration failed — an unvalidated threshold should not be baked into a served artifact.

    python scripts/attach_applicability_domain.py
    python scripts/attach_applicability_domain.py --thresholds 0.25 0.45
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.models.domain_tiers import (  # noqa: E402
    ApplicabilityDomain,
    DomainThresholds,
)

DATASETS = ROOT / "data" / "datasets"
MODELS = ROOT / "data" / "models"
BENCH = ROOT / "data" / "benchmarks"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", nargs=2, type=float, default=None,
                    metavar=("LOW", "HIGH"))
    ap.add_argument("--force", action="store_true",
                    help="attach even if the calibration file reports no valid selection")
    args = ap.parse_args()

    manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(DATASETS / manifest["activity_file"])

    artifact_path = MODELS / "boosted_target_clf.joblib"
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict) or "models" not in artifact:
        raise SystemExit(f"{artifact_path} is not the expected payload")
    target_models = artifact["models"]
    supported = set(target_models)
    print(f"artifact covers {len(supported)} targets")

    if args.thresholds:
        low, high = args.thresholds
        source = "command line (explicitly chosen)"
        print(f"thresholds from the command line: low={low} high={high}")
    else:
        calib_path = BENCH / "applicability_calibration.json"
        if not calib_path.exists():
            raise SystemExit(
                f"{calib_path} is missing. Run scripts/calibrate_applicability.py first, or "
                "pass --thresholds LOW HIGH to choose explicitly."
            )
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        selected = calib.get("selected_thresholds")
        if selected is None and not args.force:
            raise SystemExit(
                "the calibration file reports no valid threshold selection. Refusing to bake an "
                "unvalidated threshold into a served artifact. Pass --force to override, and "
                "record why in docs/validation/model-reliability-and-applicability.md."
            )
        low = selected["max_similarity_low"] if selected else 0.35
        high = selected["max_similarity_high"] if selected else 0.55
        source = (selected or {}).get("source", "fallback default")
        print(f"thresholds from the calibration file: low={low} high={high}")
        protocol = calib.get("protocol", {})
        if protocol.get("note"):
            print(f"  calibration note: {protocol['note']}")
        print(
            "  WARNING: the calibration set is confounded by the negative-construction scheme "
            "(see model-reliability-and-applicability.md §2.3). These thresholds are "
            "provisional."
        )

    thresholds = DomainThresholds(
        max_similarity_low=low,
        max_similarity_high=high,
        descriptor_z_high=3.0,
        descriptor_z_low=2.0,
        min_positives_for_reliable=50,
        source=source,
    )

    reference = frame[frame["target_id"].isin(supported)]
    print(f"building the domain reference from {reference['compound_key'].nunique():,} compounds…",
          flush=True)
    domain = ApplicabilityDomain.from_training_frame(reference, thresholds=thresholds)
    covered = len(domain._ligand_fps)
    print(f"domain reference built for {covered} / {len(supported)} targets")
    missing = sorted(supported - set(domain._ligand_fps))
    if missing:
        print(f"  targets with no ligand set (will return tier=unknown): {missing[:5]}…")

    artifact["domain"] = domain
    artifact["domain_metadata"] = {
        "thresholds": thresholds.to_dict(),
        "n_targets_with_reference": covered,
        "targets_without_reference": missing,
        "validation_status": (
            "provisional: thresholds selected on a set confounded by the negative-construction "
            "scheme; see docs/validation/model-reliability-and-applicability.md"
        ),
    }
    joblib.dump(artifact, artifact_path)
    print(f"-> wrote domain into {artifact_path}")

    # verify by loading back and predicting
    from np_core.models.boosted import BoostedTargetClassifier

    reloaded = BoostedTargetClassifier.load(artifact_path)
    probe = sorted(supported)[0]
    preds = reloaded.predict("c1ccc2[nH]ccc2c1", [probe])
    p = preds[0]
    # `uncertainty` is None by design (Phase 3.1 §7): no single component has been shown to
    # relate to held-out error, so no composite is reported. The components are printed instead.
    uncertainty_text = (
        "None (no validated per-prediction estimate)"
        if p.uncertainty is None
        else f"{p.uncertainty:.4f} ({p.uncertainty_kind})"
    )
    print(
        f"\nverify boosted: {probe}  score={p.score:.4f}  in_domain={p.in_domain}  "
        f"tier={(p.domain_detail or {}).get('tier')}  "
        f"validation_status={thresholds.validation_status}"
    )
    print(f"  uncertainty: {uncertainty_text}")
    print(f"  components:  {p.uncertainty_components}")

    # ---- SEA-lite: same thresholds, reference from its own stored ligand sets ----
    sea_path = MODELS / "sea_lite.pkl"
    if not sea_path.exists():
        print("\nsea_lite.pkl absent; skipping")
        return 0

    sea = joblib.load(sea_path)
    sea_targets = set(sea.ligand_sets)
    print(f"\nbuilding the SEA-lite domain reference for its {len(sea_targets)} targets…")
    # `TargetLigandSet` stores only the fingerprint matrix, not SMILES, so the reference has to
    # be rebuilt from the training frame for the same targets. Building it from the matrix
    # would work for similarity but leave the scaffold and descriptor axes unavailable.
    sea_reference = frame[frame["target_id"].isin(sea_targets)]
    sea_domain = ApplicabilityDomain.from_training_frame(
        sea_reference, thresholds=thresholds
    )
    covered_sea = len(sea_domain._ligand_fps)
    if covered_sea == 0:
        print("  no ligand reference could be built; leaving SEA-lite without a domain")
        return 0

    sea.domain = sea_domain
    joblib.dump(sea, sea_path)
    print(f"  domain built for {covered_sea} / {len(sea_targets)} targets -> {sea_path}")

    probe_sea = sorted(set(sea_domain._ligand_fps))[0]
    sp = sea.predict("c1ccc2[nH]ccc2c1", [probe_sea])[0]
    print(
        f"verify sea_lite: {probe_sea}  score={sp.score}  in_domain={sp.in_domain}  "
        f"tier={(sp.domain_detail or {}).get('tier')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

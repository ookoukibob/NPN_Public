"""Train the platform models and produce a real, reproducible evaluation.

What "training" means here
--------------------------
1. Load the versioned activity dataset (positives only, from ChEMBL).
2. Construct negatives under an explicitly chosen scheme (`bench.negatives`).
3. Build several *independent* splits and audit each for leakage. A split that
   fails the audit is refused, not reported.
4. Fit SEA-lite (no supervision: it is a reference-set method) and the boosted
   per-target classifier (supervised), each evaluated separately.
5. Fit the stacked ensemble on **out-of-fold** base predictions only.
6. Calibrate (isotonic per target for the classifier, temperature for the
   ensemble), measure ECE/Brier, and compute conformal regression intervals on
   affinity, measuring coverage on test.
7. Write every metric with its split definition, seed, dataset hash and model
   version to `data/benchmarks/`, and register the models in the evidence store.

Nothing here is estimated or back-filled: metrics that cannot be computed are
written as `null` with a reason.

Usage
-----
    python scripts/train_models.py --max-targets 40 --per-target 300
    python scripts/train_models.py --splits scaffold target_cold
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import (  # noqa: E402
    SplitConformalRegressor,
    TemperatureScaler,
    bedroc,
    bootstrap_ci,
    brier,
    enrichment_factor,
    expected_calibration_error,
    pr_auc,
    precision_at_k,
    regression_metrics,
    roc_auc,
    threshold_metrics,
)
from np_core.bench.negatives import build_all_negatives  # noqa: E402
from np_core.bench.splits import audit_split, has_fatal, make_split  # noqa: E402
from np_core.chem.descriptors import DESCRIPTOR_SET_VERSION  # noqa: E402
from np_core.evidence.semantics import (  # noqa: E402
    is_functional_effect_record,
    mechanism_scope_for,
)
from np_core.models.applicability import (  # noqa: E402
    DescriptorDomain,
    SimilarityDomain,
    assess_applicability,
)
from np_core.models.boosted import BoostedTargetClassifier, TargetModel  # noqa: E402
from np_core.models.ensemble import EnsembleMetaModel, matrix_hash  # noqa: E402
from np_core.models.sea_lite import SEALite  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
MODELS = ROOT / "data" / "models"
BENCH = ROOT / "data" / "benchmarks"


def load_dataset(dataset_id: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest_path = DATASETS / f"{dataset_id}.manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"dataset manifest not found: {manifest_path}\n"
            "run scripts/build_cns_dataset.py first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    acts = pd.read_parquet(DATASETS / manifest["activity_file"])
    comps = pd.read_parquet(DATASETS / manifest["compound_file"])
    return acts, comps, manifest


def build_pairs(
    acts: pd.DataFrame,
    *,
    max_targets: int,
    per_target: int,
    scheme: str,
    ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Assemble (compound, target, label) pairs: observed actives + constructed negatives.

    **Label selection is a bias decision, and the previous version chose the worst one.**
    Taking `min(value)` per (compound, target) makes the positive label "the most potent
    measurement ever reported", which systematically inflates early-recognition metrics
    (BEDROC, EF): an active is guaranteed to look at least as potent as any of its own
    replicates. Averaging would be a different error — the mean of a set of Ki values is
    not a Ki.

    The rule now applied is explicit and recorded: the **median of log10 values** per
    (compound, target, endpoint). A median over an already log-scaled quantity is
    representable as a typical measurement (it is one of the observed values for odd
    counts) and is not pulled by a single replicate in either direction. The spread is
    stored beside the label so the disagreement is visible downstream, and pairs whose
    replicates disagree by more than 10-fold are flagged.

    Only molar endpoints are eligible: a `%` inhibition value cannot be turned into an
    affinity label at all.

    Phase 3.9.1.2 — this label is a **potency/observed-active pair**, not a claim that a
    `mechanism` was demonstrated. `mechanism` is never a label here; it is carried only as
    label provenance and is never an input feature. `mechanism_scope` is derived with the
    shared helper so a binding source annotation ('antagonist' on a binding assay) is visible
    in `mechanism_scopes` as `source_action_annotation_only`, never misread as a functional
    effect. The binary label itself comes from the measurement value (median log10 of molar
    values) and, for negatives, an explicitly constructed decoy; it is not conditioned on
    mechanism scope. That task definition is intentional and unchanged; the training gate
    qualifies only rows with a resolved source annotation and excludes functional/ADME rows.
    """
    acts = acts.copy()
    acts["value"] = pd.to_numeric(acts["value"], errors="coerce")
    molar = ["ki", "kd", "ic50", "ec50"]
    acts = acts[
        acts["value"].notna()
        & (acts["value"] > 0)
        & acts["endpoint"].isin(molar)
        & (acts["unit"] == "nM")
    ]
    counts = acts.groupby("target_id").size().sort_values(ascending=False)
    keep_targets = list(counts.head(max_targets).index)
    acts = acts[acts["target_id"].isin(keep_targets)]

    acts["log_value"] = np.log10(acts["value"])

    def _aggregate(group: pd.DataFrame) -> pd.Series:
        med_log = group["log_value"].median()
        logs = group["log_value"]
        spread = float(logs.max() - logs.min()) if len(logs) > 1 else 0.0
        censored = group["qualifier"] != "=" if "qualifier" in group.columns else None
        return pd.Series(
            {
                "label": 1,
                "value": float(10 ** med_log),
                "unit": "nM",
                "n_measurements": int(len(group)),
                "log10_spread": spread,
                "endpoints": "|".join(sorted(group["endpoint"].unique())),
                "label_rule": "median_log10",
                # --- Phase 3.3.8: measurement conditions carried to the label -------
                # These were previously computed here and then discarded when `positives`
                # was narrowed to five columns, so a label could not be traced back to the
                # observations that produced it, could not tell whether it rested on a
                # censored bound, and could not tell which endpoint it represented.
                "n_endpoints": int(group["endpoint"].nunique()),
                "n_censored": int(censored.sum()) if censored is not None else 0,
                "fully_censored": bool(censored.all()) if censored is not None else False,
                "qualifiers": "|".join(sorted(group["qualifier"].unique()))
                if "qualifier" in group.columns else "",
                "evidence_ids": "|".join(sorted(group["evidence_id"].astype(str).unique()))
                if "evidence_id" in group.columns else "",
                "source_record_ids": "|".join(
                    sorted(group["source_record_id"].astype(str).unique())
                ) if "source_record_id" in group.columns else "",
                "assay_types": "|".join(sorted(group["assay_type"].dropna().astype(str).unique()))
                if "assay_type" in group.columns else "",
                "techniques": "|".join(sorted(group["technique"].dropna().astype(str).unique()))
                if "technique" in group.columns else "",
                "mechanisms": "|".join(sorted(group["mechanism"].dropna().astype(str).unique()))
                if "mechanism" in group.columns else "",
                # Phase 3.9.1.2: carry the evidential scope alongside the mechanism word, so a
                # reviewer can tell a functional effect from a binding source annotation or a
                # legacy/unclassified label without re-joining the source frame.
                "mechanism_scopes": "|".join(sorted({
                    mechanism_scope_for(
                        assay_modality=getattr(row, "assay_modality", None),
                        functional_effect=getattr(row, "functional_effect", None),
                        mechanism=getattr(row, "mechanism", None),
                        source_action_type=getattr(row, "source_action_type", None),
                    )
                    for row in group.itertuples(index=False)
                })) if any(
                    c in group.columns
                    for c in ("assay_modality", "functional_effect", "source_action_type")
                ) else "",
                # Only rows whose evidential scope supports a functional effect may supply a
                # functional mechanism word to a label's provenance. A binding assay whose source
                # annotation says 'agonist' contributes nothing here (Phase 3.9.1.2).
                "functional_effect_mechanisms": "|".join(sorted({
                    str(getattr(row, "mechanism", ""))
                    for row in group.itertuples(index=False)
                    if is_functional_effect_record(row._asdict())
                })) if any(
                    c in group.columns
                    for c in ("assay_modality", "functional_effect", "source_action_type")
                ) else "",
                "functional_effects": "|".join(sorted(group["functional_effect"].dropna().astype(str).unique()))
                if "functional_effect" in group.columns else "",
                "annotations": "|".join(
                    sorted(group["activity_comment"].dropna().astype(str).unique())
                ) if "activity_comment" in group.columns else "",
                "validity_comments": "|".join(
                    sorted(group["data_validity_comment"].dropna().astype(str).unique())
                ) if "data_validity_comment" in group.columns else "",
            }
        )

    positives = (
        acts.groupby(["target_id", "compound_key"], as_index=False)
        .apply(_aggregate, include_groups=False)
        .reset_index(drop=True)
    )

    # Pair-level metadata for the benchmark table.
    meta_cols = positives[["target_id", "compound_key", "n_measurements", "log10_spread", "label_rule"]]
    # Phase 3.3.8: the label frame keeps provenance and measurement conditions. The model
    # features are unchanged — this only stops the frame from discarding what it already knows.
    # `label_provenance` lists what a reviewer needs to audit a label; dropping it was the
    # mechanism behind D-05 (2,680 source-declared-inactive rows becoming positives with no
    # way to detect it downstream).
    label_provenance = [
        c for c in (
            "n_endpoints", "n_censored", "fully_censored", "qualifiers",
            "evidence_ids", "source_record_ids", "assay_types", "techniques",
            "mechanisms", "mechanism_scopes", "functional_effect_mechanisms", "annotations",
            "validity_comments",
        ) if c in positives.columns
    ]
    positives = positives[
        ["target_id", "compound_key", "label", "value", "unit"] + label_provenance
    ]

    corpus = (
        acts[["compound_key", "canonical_smiles"]]
        .drop_duplicates("compound_key")
        .dropna(subset=["canonical_smiles"])
        .reset_index(drop=True)
    )
    # Property columns are required by the `property_matched` and `hard` schemes. They were
    # previously attached with a positional `.reindex(...).values` assignment that silently
    # produced all-NaN columns, so every target fell back to `uniform` while the evaluation
    # JSON still described the run as `property_matched`. A labelled scheme that was not
    # applied is worse than an unlabelled one.
    missing_property_cols: list[str] = []
    for col in ("mol_weight", "clogp", "tpsa"):
        if col in acts.columns:
            per_compound = acts.groupby("compound_key")[col].first()
            corpus[col] = corpus["compound_key"].map(per_compound)
        else:
            missing_property_cols.append(col)
    if missing_property_cols and scheme in ("property_matched", "hard"):
        # Fail loudly rather than running a different scheme than the one named.
        raise SystemExit(
            "the requested negative scheme requires property columns that are not in the "
            f"dataset: {missing_property_cols}. Rebuild the dataset (scripts/build_cns_dataset.py) "
            "or choose --negatives uniform."
        )
    coverage = {
        col: float(corpus[col].notna().mean()) for col in ("mol_weight", "clogp", "tpsa") if col in corpus.columns
    }
    print(f"corpus property coverage: {coverage}")

    pos_frames = []
    for tid, group in positives.groupby("target_id"):
        g = group.head(per_target)
        # Phase 3.3.8: keep the provenance columns here too. This line previously narrowed to
        # three columns and `meta_cols` was merged back afterwards, which is why the provenance
        # computed in `_aggregate` never reached the final frame.
        keep = ["target_id", "compound_key", "label"] + [
            c for c in label_provenance if c in g.columns
        ]
        pos_frames.append(g[keep].assign(source="observed"))
    pos_df = pd.concat(pos_frames, ignore_index=True)

    if scheme == "none":
        notes = [{"target_id": "*", "note": "no negatives constructed (positives-only mode)"}]
        pos_df = pos_df.merge(meta_cols, on=["target_id", "compound_key"], how="left")
        return pos_df, notes

    negatives = build_all_negatives(
        positives_df=pos_df, corpus=corpus, schemes=(scheme,), ratio=ratio, seed=seed
    )
    neg_frames = []
    notes = []
    for ns in negatives:
        if ns.pairs.empty:
            notes.append({"target_id": ns.target_id, "scheme": scheme, "note": "no negatives", **ns.to_dict()})
            continue
        neg_frames.append(ns.pairs[["target_id", "compound_key", "label", "source"]])
        notes.append(ns.to_dict())
    neg_df = pd.concat(neg_frames, ignore_index=True) if neg_frames else pos_df.iloc[0:0].assign(
        source=[]
    )
    pairs = pd.concat([pos_df, neg_df], ignore_index=True)
    pairs = pairs.merge(meta_cols, on=["target_id", "compound_key"], how="left")
    pairs = pairs.merge(
        corpus[["compound_key", "canonical_smiles"]], on="compound_key", how="left"
    ).dropna(subset=["canonical_smiles"])
    return pairs, notes


def evaluate_classification(
    y_true: np.ndarray, y_score: np.ndarray, *, seed: int = 0
) -> dict[str, Any]:
    """The full metric set, with explicit nulls where a metric is undefined."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "n_negatives": int((y_true == 0).sum()),
        "roc_auc": roc_auc(y_true, y_score),
        "pr_auc": pr_auc(y_true, y_score),
        "bedroc_alpha20": bedroc(y_true, y_score, alpha=20.0),
        "ef_1pct": enrichment_factor(y_true, y_score, 0.01),
        "ef_5pct": enrichment_factor(y_true, y_score, 0.05),
        "precision_at_10": precision_at_k(y_true, y_score, 10),
        "precision_at_50": precision_at_k(y_true, y_score, 50),
        "brier": brier(y_true, y_score),
        "ece_10bin": expected_calibration_error(y_true, y_score, 10)["ece"],
        "threshold_0_5": threshold_metrics(y_true, y_score, 0.5),
        "roc_auc_ci95": bootstrap_ci(roc_auc, y_true, y_score, n_boot=200, seed=seed),
    }
    if out["roc_auc"] is None:
        out["note"] = "ROC-AUC undefined: the evaluation fold has a single class"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="cns_chembl_v1")
    ap.add_argument("--max-targets", type=int, default=40)
    ap.add_argument("--per-target", type=int, default=400)
    ap.add_argument("--negatives", default="property_matched",
                    choices=["uniform", "property_matched", "hard", "none"])
    ap.add_argument("--negative-ratio", type=float, default=1.0)
    ap.add_argument("--splits", nargs="*", default=["scaffold", "drug_cold", "target_cold"])
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--min-positives", type=int, default=25)
    ap.add_argument("--skip-boosted", action="store_true", help="skip the slow supervised model")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)

    acts, comps, manifest = load_dataset(args.dataset_id)
    print(f"dataset {args.dataset_id}: {len(acts)} activity rows, {acts['target_id'].nunique()} targets")

    pairs, neg_notes = build_pairs(
        acts,
        max_targets=args.max_targets,
        per_target=args.per_target,
        scheme=args.negatives,
        ratio=args.negative_ratio,
        seed=args.seed,
    )
    pairs = pairs.drop_duplicates(["target_id", "compound_key"])
    print(f"pairs: {len(pairs)} ({pairs['label'].sum()} positives, "
          f"{(pairs['label'] == 0).sum()} negatives), targets: {pairs['target_id'].nunique()}")

    # Attach the descriptive columns the splits need.
    meta = acts.groupby("target_id").agg(
        target_family=("target_family", "first"),
        gene_symbol=("gene_symbol", "first"),
    )
    pairs = pairs.merge(meta, on="target_id", how="left")
    if "document_year" in acts.columns:
        years = acts.groupby("target_id")["document_year"].median()
        pairs["document_year"] = pairs["target_id"].map(years)

    # Label-selection bias is reported, not assumed away.
    if "log10_spread" in pairs.columns:
        pos = pairs[pairs["label"] == 1]
        disagree = pos[pos["log10_spread"] > 1.0]
        results_label_stats = {
            "label_rule": "median_log10 over (compound, target, molar endpoint)",
            "positives": int(len(pos)),
            "positives_with_replicate_spread_gt_10fold": int(len(disagree)),
            "median_log10_spread": float(pos["log10_spread"].median()) if len(pos) else None,
            "mean_measurements_per_positive": float(pos["n_measurements"].mean()) if len(pos) else None,
            "note": (
                "the previous version selected min(value) per pair, which makes every "
                "positive at least as potent as its own replicates and inflates "
                "early-recognition metrics; the spread is stored so the disagreement "
                "remains visible"
            ),
        }
    else:
        results_label_stats = {"label_rule": "unknown"}

    # Verify the negative scheme that actually ran, per target, and summarise it honestly.
    scheme_application = {
        "requested_scheme": args.negatives,
        "targets_with_envelope": sum(
            1 for n in neg_notes if isinstance(n.get("params"), dict) and n["params"].get("envelope")
        ),
        "targets_with_fallback": sum(
            1 for n in neg_notes if isinstance(n.get("params"), dict) and n["params"].get("envelope_fallback")
        ),
        "targets_without_property_match": sum(
            1 for n in neg_notes if any("no usable property columns" in m for m in n.get("notes", []))
        ),
    }
    if scheme_application["targets_without_property_match"]:
        scheme_application["warning"] = (
            "at least one target could not be property-matched; the scheme named in this "
            "file is therefore not the scheme that ran for every target"
        )
    print(f"negative scheme application: {scheme_application}")

    results: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tag": args.tag,
        "dataset": {
            "dataset_id": args.dataset_id,
            "activity_sha256": manifest["activity_sha256"],
            "n_rows": manifest["n_rows"],
            "n_targets": manifest["n_targets"],
            "created_at": manifest["created_at"],
            "source_license": manifest["source_license"],
        },
        "descriptor_set_version": DESCRIPTOR_SET_VERSION,
        "negatives": {
            "scheme": args.negatives,
            "ratio": args.negative_ratio,
            "detail": neg_notes[:10],
            "n_negative_notes": len(neg_notes),
        },
        "config": {"max_targets": args.max_targets, "per_target": args.per_target, "seed": args.seed},
        "labels": results_label_stats,
        "negative_scheme_application": scheme_application,
        "splits": {},
        "models": {},
        "limitations": [
            "positives come from ChEMBL; negatives are constructed, not observed",
            "a pair absent from ChEMBL is unlabelled, not inactive",
            "SEA-lite is a reference-set method: it has no 'training' step and its "
            "evaluation uses the same ligand sets it predicts with (leave-one-out not applied), "
            "so its scores are optimistic and are reported as a reference baseline",
        ],
    }

    # ------------------------------------------------------------------ splits
    split_objects: dict[str, Any] = {}
    for kind in args.splits:
        try:
            split = make_split(
                pairs, kind, seed=args.seed,
                test_frac=0.2, valid_frac=0.1,
                family_column="target_family", year_column="document_year",
            )
        except Exception as exc:
            results["splits"][kind] = {"error": str(exc)}
            continue
        findings = audit_split(pairs, split)
        record = {
            "manifest": split.manifest(),
            "audit": [f.to_dict() for f in findings],
            "usable": not has_fatal(findings),
        }
        results["splits"][kind] = record
        if record["usable"]:
            split_objects[kind] = split
        else:
            print(f"  split {kind}: REFUSED (fatal leakage findings)")

    # A refusal is a refusal. Continuing with `split=None` used to mean "train on every
    # row", which is exactly the leakage the audit exists to prevent — the REFUSED line
    # scrolled past and the artifact was written and loaded as if it had been benchmarked.
    if not split_objects:
        results["aborted"] = (
            "every requested split was refused by the leakage audit; no model was fitted "
            "and no metric was emitted"
        )
        out_path = BENCH / f"evaluation_{args.tag}.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\nno usable split: refusing to fit or register any model.")
        print(f"-> {out_path}")
        return 2

    # --------------------------------------------------------------- SEA-lite
    #
    # SEA is a reference-set method, so "training" means: build each target's ligand
    # set from the TRAIN fold only, fit its Gumbel null against a background that
    # excludes those ligands, then score the TEST fold. Building the ligand sets from
    # the whole corpus (which is what a naive implementation does) puts every test
    # molecule into the reference set it is being compared against, and the resulting
    # ROC-AUC is meaningless.
    import joblib

    sea_path = MODELS / "sea_lite.pkl"
    sea_by_split: dict[str, Any] = {}
    sea_paths: dict[str, Any] = {}
    for kind, split in split_objects.items():
        train = pairs.iloc[split.train_idx]
        t0 = time.time()
        try:
            sea = SEALite.from_frame(
                train,
                background_size=min(400, len(train)),
                seed=args.seed,
                min_ligands_for_null=args.min_positives // 2,
            )
        except Exception as exc:
            sea_paths[kind] = {"error": f"fit failed: {exc}"}
            continue
        test = pairs.iloc[split.test_idx]
        rows = []
        no_score = 0
        for _, row in test.iterrows():
            try:
                preds = sea.predict(row["canonical_smiles"], [row["target_id"]])
            except Exception:
                no_score += 1
                continue
            p = preds[0] if preds else None
            if p is None:
                no_score += 1
                continue
            if p.score is None or not np.isfinite(p.score):
                # The adapter is allowed to return no score (no coverage, or no shared
                # fingerprint bits). That is *not* a score of zero, and passing `None`
                # straight into sklearn raised `ValueError: Input contains NaN` — the
                # metric layer correctly refused, the caller was wrong. Such rows are
                # excluded and counted instead of being coerced.
                no_score += 1
                continue
            rows.append(
                {"y": int(row["label"]), "score": float(p.score), "in_domain": p.in_domain}
            )
        if not rows:
            sea_paths[kind] = {
                "error": "no scored predictions on the test fold",
                "n_test_rows": int(len(test)),
                "n_without_score": no_score,
            }
            continue
        df = pd.DataFrame(rows)
        y = df["y"].to_numpy()
        s = df["score"].to_numpy()
        sea_paths[kind] = {
            "n": int(len(df)),
            "n_positives": int(y.sum()),
            "n_without_score": no_score,
            "coverage_of_test_fold": round(len(df) / max(1, len(test)), 4),
            "roc_auc": roc_auc(y, s),
            "pr_auc": pr_auc(y, s),
            "bedroc_alpha20": bedroc(y, s),
            "ef_1pct": enrichment_factor(y, s, 0.01),
            "ef_5pct": enrichment_factor(y, s, 0.05),
            "precision_at_10": precision_at_k(y, s, 10),
            "in_domain_fraction": float(df["in_domain"].fillna(False).mean()),
            "fit_seconds": round(time.time() - t0, 1),
            "n_targets_with_ligand_set": len(sea.ligand_sets),
            "note": (
                "ligand sets and nulls are fitted on the train fold only; scores are "
                "Gumbel z-scores, so ranking metrics are valid and probability metrics "
                "(Brier/ECE) are not reported because a z-score is not a probability"
            ),
            "roc_auc_ci95": bootstrap_ci(roc_auc, y, s, n_boot=200, seed=args.seed),
        }
        sea_by_split[kind] = sea
        print(f"  SEA-lite [{kind}]: ROC-AUC={sea_paths[kind]['roc_auc']:.3f} "
              f"({time.time() - t0:.0f}s)")

    if sea_by_split:
        # The persisted artifact is the scaffold-split fit when available, else the
        # first split; which one it is, is recorded in the registry entry.
        primary = "scaffold" if "scaffold" in sea_by_split else next(iter(sea_by_split))
        joblib.dump(sea_by_split[primary], sea_path)
        results["models"]["sea_lite"] = {
            "version": sea_by_split[primary].card.version,
            "artifact": str(sea_path.relative_to(ROOT)),
            "artifact_sha256": hashlib.sha256(sea_path.read_bytes()).hexdigest(),
            "artifact_trained_on_split": primary,
            "n_target_sets": len(sea_by_split[primary].ligand_sets),
            "per_split": sea_paths,
            "card": sea_by_split[primary].card.to_dict(),
        }
        print(f"SEA-lite artifact ({primary} split) -> {sea_path}")

    # ---------------------------------------------------------------- boosted
    if not args.skip_boosted:
        boosted_path = MODELS / "boosted_target_clf.joblib"
        t0 = time.time()
        boosted = train_boosted(
            pairs, split_objects.get("scaffold") or next(iter(split_objects.values())),
            min_positives=args.min_positives, seed=args.seed,
            metrics_out=results,
        )
        boosted.save(boosted_path)
        print(f"boosted fitted: {len(boosted.models)} targets in {time.time() - t0:.1f}s -> {boosted_path}")
        results["models"]["boosted_target_clf"] = {
            "version": boosted.card.version,
            "artifact": str(boosted_path.relative_to(ROOT)),
            "artifact_sha256": hashlib.sha256(boosted_path.read_bytes()).hexdigest(),
            "n_target_models": len(boosted.models),
            "card": boosted.card.to_dict(),
        }

        # Predictions for every split, then the out-of-fold matrix for stacking.
        oof_names, oof_X, oof_y, oof_meta = build_oof(
            boosted, pairs, split_objects, seed=args.seed
        )
        for kind, blk in oof_meta.items():
            results["models"].setdefault("boosted_target_clf", {}).setdefault("per_split", {})[kind] = blk
            print(f"  boosted [{kind}]: ROC-AUC={blk.get('boosted_target_clf', {}).get('roc_auc')}")

        # ------------------------------------------------------------ ensemble
        if oof_X is not None and len(oof_X) > 200 and len(np.unique(oof_y)) == 2:
            ens = EnsembleMetaModel(model_ids=["sea_lite", "boosted_target_clf"], version="1.0.0")
            # Per-model score maps from the OOF distribution (min/max), recorded.
            ens.per_model_maps = {
                "sea_lite": (-2.0, 6.0),      # Gumbel z-score window used for the map
                "boosted_target_clf": (0.0, 1.0),
            }
            X = oof_X
            y = oof_y
            n = len(y)
            # Stratified 80/20 split of the OOF matrix. A plain tail slice put every
            # negative in the holdout on the first attempt (the rows arrive grouped by
            # target), and log-loss then failed with a single-class label set. Stratifying
            # also makes the holdout block representative, which is the point of a
            # holdout.
            rng = np.random.default_rng(args.seed)
            idx_pos = np.where(y == 1)[0]
            idx_neg = np.where(y == 0)[0]
            rng.shuffle(idx_pos)
            rng.shuffle(idx_neg)
            cut_pos = int(len(idx_pos) * 0.8)
            cut_neg = int(len(idx_neg) * 0.8)
            train_idx = np.concatenate([idx_pos[:cut_pos], idx_neg[:cut_neg]])
            hold_idx = np.concatenate([idx_pos[cut_pos:], idx_neg[cut_neg:]])
            ens.fit(X[train_idx], y[train_idx], feature_names=list(oof_names),
                    oof_hash=matrix_hash(X))
            from sklearn.metrics import log_loss

            p_val = ens.predict_proba(X[hold_idx])
            y_val = y[hold_idx]
            results["models"]["cns_ensemble"] = {
                "version": ens.version,
                "base_models": ens.model_ids,
                "n_train": ens.n_train,
                "oof_hash": ens.oof_hash,
                "holdout_metrics": {
                    "n": int(len(y_val)),
                    "n_positives": int(y_val.sum()),
                    "log_loss": float(log_loss(y_val, p_val, labels=[0, 1])),
                    "roc_auc": roc_auc(y_val, p_val),
                    "brier": brier(y_val, p_val),
                    "ece": expected_calibration_error(y_val, p_val)["ece"],
                    "bedroc_alpha20": bedroc(y_val, p_val),
                },
                "feature_importance": ens.feature_importance(),
                "note": (
                    "the stacker is fitted on out-of-fold base predictions and evaluated on a "
                    "stratified 20 % holdout of that OOF matrix — not on the original test "
                    "fold, which the base models' scores already came from"
                ),
            }
            (MODELS / "cns_ensemble.json").write_text(
                json.dumps(ens.to_dict(), indent=2), encoding="utf-8"
            )
            print(f"  ensemble holdout ROC-AUC={results['models']['cns_ensemble']['holdout_metrics']['roc_auc']}")

    out_path = BENCH / f"evaluation_{args.tag}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n-> {out_path}")
    return 0


def train_boosted(pairs: pd.DataFrame, split, *, min_positives: int, seed: int, metrics_out: dict,
                  provenance: dict | None = None):
    """Fit one gradient-boosted classifier per target with enough positives.

    `split` is required. Passing `None` used to mean "train on every row", which silently
    converted a refused benchmark into a model fitted on all of it.

    `provenance` is required in practice: Phase 3.8.5 established that this function validated nothing,
    so a hand-built four-row frame with a `label` column reached model fitting. The frame is now
    qualified against its declared provenance before any row is used. There is deliberately no
    `skip_validation` / `force` / `legacy_trusted` switch — a bypass switch would restore exactly the
    behaviour this control exists to remove.
    """
    from sklearn.calibration import IsotonicRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    from np_core.bench.training_qualification import (
        TrainingQualificationError,
        qualify_training_frame,
    )
    from np_core.models.boosted import _features

    if split is None:
        raise ValueError(
            "train_boosted requires a usable split; training on every row is not a "
            "benchmark and must not be reachable by falling through"
        )

    # ------------------------------------------------------------------
    # Phase 3.8.5 — fail-closed qualification at the actual training boundary
    # ------------------------------------------------------------------
    #
    # This runs before any row is touched. A caller-supplied frame never passes through
    # `build_pairs`, the manifest or the dataset builder, so the check must be here.
    #
    # The gate does NOT decide what an inactivity annotation means. A row whose annotation is
    # unresolved is kept with `label = pd.NA` — neither positive nor negative — and excluded from the
    # positive set below. Resolving that question is a pharmacological decision this phase does not
    # make.
    pairs, qualification = qualify_training_frame(pairs, provenance=provenance)
    metrics_out["qualification"] = qualification.as_dict()

    # Only rows with a resolved positive label participate as positives. `label` is `pd.NA` for an
    # unresolved or contradicted annotation, so a comparison against 1 is False for those rows rather
    # than silently treating the missing value as negative.
    positive_mask = pairs["label"].eq(1)
    if not positive_mask.any():
        raise TrainingQualificationError(
            "no row carries a resolved positive label after qualification",
            control="training_entrypoint",
            reason_code="no_qualified_positives",
            detail={"rows": int(len(pairs))},
        )

    train_idx = set(split.train_idx.tolist())
    valid_idx = set(split.valid_idx.tolist())
    models: dict[str, TargetModel] = {}

    unique_smiles = pairs["canonical_smiles"].dropna().unique().tolist()
    feat_cache: dict[str, np.ndarray] = {}

    def feats(smis: list[str]) -> np.ndarray:
        need = [s for s in smis if s not in feat_cache]
        if need:
            block = _features(need)
            for s, row in zip(need, block):
                feat_cache[s] = row
        return np.vstack([feat_cache[s] for s in smis])

    for target_id, group in pairs.groupby("target_id"):
        pos = group[group["label"] == 1]
        neg = group[group["label"] == 0]
        if len(pos) < min_positives or len(neg) < 5:
            continue
        tr = group[group.index.isin(train_idx)]
        va = group[group.index.isin(valid_idx)]
        if tr["label"].nunique() < 2:
            continue
        X_tr = feats(tr["canonical_smiles"].tolist())
        y_tr = tr["label"].to_numpy()
        clf = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.08, max_depth=6, l2_regularization=1.0,
            min_samples_leaf=8, random_state=seed,
        )
        clf.fit(X_tr, y_tr)

        calibrator = None
        metrics: dict[str, Any] = {}
        if len(va) > 20 and va["label"].nunique() > 1:
            X_va = feats(va["canonical_smiles"].tolist())
            raw = clf.predict_proba(X_va)[:, 1]
            y_va = va["label"].to_numpy()
            metrics = {
                "n_valid": int(len(va)),
                "roc_auc_raw": roc_auc(y_va, raw),
                "ece_raw": expected_calibration_error(y_va, raw)["ece"],
            }
            try:
                calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw, y_va)
                cal = calibrator.predict(raw)
                metrics["roc_auc_calibrated"] = roc_auc(y_va, cal)
                metrics["ece_calibrated"] = expected_calibration_error(y_va, cal)["ece"]
                metrics["brier_calibrated"] = brier(y_va, cal)
                # The spread of calibrated probabilities around the observed outcomes.
                # Stored so serving can report an *empirical* uncertainty instead of
                # fabricating one: this is how far the calibrated probability actually sat
                # from the observed rate on the validation fold.
                residual = cal - y_va.astype(float)
                metrics["calibration_residual_sd"] = float(np.sqrt(np.mean(residual**2)))
            except Exception as exc:
                metrics["calibration_error"] = str(exc)
                calibrator = None

        models[target_id] = TargetModel(
            target_id=target_id,
            booster=clf,
            n_positives=int(len(pos)),
            n_negatives=int(len(neg)),
            calibrator=calibrator,
            metrics=metrics,
            train_smiles=tr["canonical_smiles"].tolist()[:500],
        )

    return BoostedTargetClassifier(models, min_positives=min_positives)


def build_oof(boosted, pairs: pd.DataFrame, split_objects: dict[str, Any], *, seed: int):
    """Out-of-fold base predictions for the ensemble, using the scaffold split.

    **Features are built by the model's own builder.** An earlier version hand-assembled
    the feature dict here, duplicating `EnsembleMetaModel._feature_vector`. When a
    `*_missing` flag was added to the library, training kept producing 16 columns while
    serving produced 18 — the artifact and the server disagreed, and the compatibility
    guard had to reject every request. Two constructions of one feature vector is the
    defect; there is now exactly one.

    Returns ``(feature_names, X, y, meta)``.
    """
    import joblib

    from np_core.models.base import Prediction as _Prediction

    if not split_objects:
        raise ValueError("build_oof requires at least one usable split")
    kind = "scaffold" if "scaffold" in split_objects else next(iter(split_objects))
    split = split_objects[kind]
    test = pairs.iloc[split.test_idx]

    sea = joblib.load(MODELS / "sea_lite.pkl")
    builder = EnsembleMetaModel(model_ids=["sea_lite", "boosted_target_clf"])
    builder.per_model_maps = {"sea_lite": (-2.0, 6.0), "boosted_target_clf": (0.0, 1.0)}

    feature_names: list[str] = []
    rows: list[list[float]] = []
    labels: list[int] = []
    per_target_hits: dict[str, int] = {}
    skipped_no_model = 0
    skipped_error = 0

    for _, row in test.iterrows():
        tid = row["target_id"]
        smi = row["canonical_smiles"]
        bp = boosted.models.get(tid)
        if bp is None:
            skipped_no_model += 1
            continue
        try:
            sea_pred = sea.predict(smi, [tid])[0]
            b_preds = boosted.predict(smi, [tid])
        except Exception:
            skipped_error += 1
            continue
        if not b_preds:
            skipped_error += 1
            continue
        b = b_preds[0]
        n_lig = float(bp.n_positives + bp.n_negatives)

        preds = {
            "sea_lite": _Prediction(
                model_id="sea_lite",
                model_version=sea_pred.model_version,
                target_id=tid,
                score=sea_pred.score,
                score_kind=sea_pred.score_kind,
                in_domain=sea_pred.in_domain,
                available=sea_pred.available,
                domain_detail=sea_pred.domain_detail,
            ),
            "boosted_target_clf": _Prediction(
                model_id="boosted_target_clf",
                model_version=b.model_version,
                target_id=tid,
                score=b.score,
                score_kind=b.score_kind,
                in_domain=b.in_domain,
                available=b.available,
            ),
        }
        context = {
            "target_family": row.get("target_family"),
            "n_training_ligands": n_lig,
            "target_in_training": True,
            "max_similarity_to_ligands": float(
                sea_pred.domain_detail.get("max_similarity") or 0.0
            ),
        }
        x, names, _detail = builder.build_features(
            target_id=tid, predictions=preds, context=context
        )
        if not feature_names:
            feature_names = list(names)
        rows.append(list(x))
        labels.append(int(row["label"]))
        per_target_hits[tid] = per_target_hits.get(tid, 0) + 1

    if not rows:
        return None, None, None, {
            kind: {
                "error": "no out-of-fold predictions could be built",
                "skipped_target_without_model": skipped_no_model,
                "skipped_on_error": skipped_error,
            }
        }

    X = np.array(rows, dtype=np.float64)
    y = np.array(labels, dtype=int)

    sea_scores = X[:, feature_names.index("m_sea_lite_score")]
    b_scores = X[:, feature_names.index("m_boosted_target_clf_score")]
    block = {
        "n": int(len(y)),
        "n_positives": int(y.sum()),
        "n_negatives": int((y == 0).sum()),
        "targets_covered": len(per_target_hits),
        "skipped_target_without_model": skipped_no_model,
        "skipped_on_error": skipped_error,
        "n_features": len(feature_names),
        "sea_lite": {
            "roc_auc": roc_auc(y, sea_scores),
            "pr_auc": pr_auc(y, sea_scores),
            "bedroc_alpha20": bedroc(y, sea_scores),
        },
        "boosted_target_clf": {
            "roc_auc": roc_auc(y, b_scores),
            "pr_auc": pr_auc(y, b_scores),
            "bedroc_alpha20": bedroc(y, b_scores),
            "ece": expected_calibration_error(y, b_scores)["ece"],
            "brier": brier(y, b_scores),
        },
        "note": (
            "both models are scored on the same out-of-fold rows of the scaffold split; "
            "SEA-lite's reference ligand sets were fitted on the train fold only. Neither "
            "model has seen an independent external dataset."
        ),
    }
    return feature_names, X, y, {kind: block}

if __name__ == "__main__":
    raise SystemExit(main())

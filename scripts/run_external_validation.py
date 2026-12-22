"""External validation against the PDSP Ki set.

Construction, in order, each step reversible and recorded:

1. map each source target name onto the registry **with species checked per row**;
2. keep only rows measured in the registry organism (*Homo sapiens*) — the registry models
   human proteins, and 52 % of the surviving PDSP rows are rat, mouse, bovine or frog;
3. remove every row whose compound appears in training under any of four identities;
4. remove every row that is an identical measurement to a training row;
5. split into *seen-target, new-compound* (drug-cold) and *unseen-target* (target-cold).

Evaluation
----------
**Per-target is the primary analysis.** The models are per-target with per-target
calibrators, so a pooled metric mixes 22 differently-calibrated score distributions and
partly measures calibrator offsets. The pooled number is retained as supplementary, with its
cross-target comparability stated.

Uncertainty uses a two-level cluster bootstrap (targets, then compounds), because rows within
a target share a model and rows for one compound share a structure.

Every scoring attempt is recorded in a `ScoringLedger`, so an inference error is never
reported as ordinary missingness.

    python scripts/run_external_validation.py
    python scripts/run_external_validation.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.external_overlap import (  # noqa: E402
    EXCLUSION_ORDER,
    build_training_index,
    exclusion_mask,
)
from np_core.bench.metrics import (  # noqa: E402
    bedroc,
    bedroc_chance,
    bedroc_detail,
    bootstrap_ci,
    brier,
    enrichment_factor,
    expected_calibration_error,
    pr_auc,
    precision_at_k,
    roc_auc,
)
from np_core.bench.per_target import (  # noqa: E402
    MIN_TARGET_ACTIVES,
    MIN_TARGET_ROWS,
    MIN_TARGET_WEAK,
    bootstrap_top_fraction,
    cluster_bootstrap,
    evaluate_per_target,
    macro_average,
)
from np_core.bench.scoring_ledger import Outcome, score_rows  # noqa: E402
from np_core.bench.target_mapping import (  # noqa: E402
    map_targets_with_species,
    mapping_report,
)
from np_core.targets.registry import TargetRegistry  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
MODELS = ROOT / "data" / "models"
BENCH = ROOT / "data" / "benchmarks"
CACHE = ROOT / "data" / "cache"

TARGET_COL = "target_id"
COMPOUND_COL = "compound_key"
LABEL_COL = "confirmed_active"


def load_sides() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    internal_manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    internal = pd.read_parquet(DATASETS / internal_manifest["activity_file"])
    external_manifest = json.loads(
        (DATASETS / "external_pdsp_ki.manifest.json").read_text(encoding="utf-8")
    )
    external = pd.read_parquet(DATASETS / "external_pdsp_ki.parquet")

    registry = TargetRegistry.load(ROOT / "data" / "targets" / "cns_targets.json")
    external, per_name = map_targets_with_species(external, registry)
    mapping = mapping_report(external, per_name)
    return internal, external, internal_manifest, external_manifest, mapping


def build_eval_frame(
    internal: pd.DataFrame,
    external: pd.DataFrame,
    *,
    min_activity_nM: float = 1000.0,
    species_policy: str = "registry_organism",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble the external evaluation frame with explicit, counted exclusions.

    **Labels.** PDSP records Ki with no inactive measurements, like ChEMBL. A binary metric
    therefore needs a threshold, and the threshold is a choice that must be stated: Ki <=
    `min_activity_nM` is a *confirmed active*; anything above is a *weak binder*, which is a
    different fact from an inactive.

    **Species.** `species_policy`:

    * ``registry_organism`` (default) — keep only rows whose source organism equals the
      registry organism. The models were trained on human ChEMBL data and predict human
      targets; a rat Ki is evidence about a different protein.
    * ``any`` — keep every species and report the mixture. Provided so the effect of the
      restriction can be measured rather than asserted.
    """
    ext = external[external["mapping_status"] == "resolved"].copy()
    ext["ki_nM"] = pd.to_numeric(ext["ki_nM"], errors="coerce")
    ext = ext[ext["ki_nM"] > 0].copy()

    stats: dict[str, Any] = {
        "rows_with_resolved_target": int(len(ext)),
        "species_policy": species_policy,
        "columns_note": "Ki in nM; no inactive measurements exist in PDSP",
    }

    if species_policy == "registry_organism":
        before = len(ext)
        ext = ext[ext["species_match"]].copy()
        stats["rows_removed_by_species"] = int(before - len(ext))
        stats["species_removed_counts"] = {
            str(k): int(v)
            for k, v in external.loc[external["mapping_status"] == "resolved", "species_status"]
            .value_counts()
            .items()
        }
    elif species_policy == "any":
        stats["rows_removed_by_species"] = 0
    else:
        raise ValueError(species_policy)

    stats["rows_after_species"] = int(len(ext))

    index = build_training_index(
        internal, cache_path=CACHE / "training_identity_index.json", verbose=True
    )
    keep, excluded, gate_diagnostics = exclusion_mask(
        external=ext, index=index, verbose=True
    )
    ext = ext[keep].copy()
    stats["compound_exclusions"] = {k: int(v) for k, v in excluded.items()}
    stats["compound_exclusion_order"] = list(EXCLUSION_ORDER)
    stats["inchikey_integrity"] = gate_diagnostics
    stats["rows_after_compound_exclusion"] = int(len(ext))

    # ---- identical-measurement exclusion -----------------------------------
    ext["ki_round"] = ext["ki_nM"].round(3)
    internal_keys = internal[["compound_key", "target_id"]].copy()
    internal_keys["ki_round"] = pd.to_numeric(internal["value"], errors="coerce").round(3)
    dup = ext.merge(
        internal_keys.drop_duplicates(), on=["compound_key", "target_id", "ki_round"], how="inner"
    )
    if len(dup):
        merged = ext.merge(
            dup[["compound_key", "target_id", "ki_round"]].drop_duplicates(),
            on=["compound_key", "target_id", "ki_round"],
            how="left",
            indicator=True,
        )
        ext = ext[merged["_merge"].to_numpy() == "left_only"].copy()
    stats["identical_measurements_removed"] = int(len(dup))
    stats["rows_after_record_exclusion"] = int(len(ext))

    ext[LABEL_COL] = ext["ki_nM"] <= min_activity_nM
    stats["min_activity_nM"] = min_activity_nM
    stats["rows_confirmed_active"] = int(ext[LABEL_COL].sum())
    stats["rows_weak_binder"] = int((~ext[LABEL_COL]).sum())
    stats["note_on_labels"] = (
        f"Ki <= {min_activity_nM:g} nM is a confirmed active; anything above is a weak binder, "
        "which is a different fact from an inactive. Ranking metrics compare potent against "
        "weak compounds; they are not ROC-AUC over actives and inactives."
    )
    return ext, stats


def _adapter(name: str):
    """Load an adapter, returning it plus its supported-target set."""
    if name == "sea_lite":
        model = joblib.load(MODELS / "sea_lite.pkl")
        return model, set(model.ligand_sets)
    if name == "boosted_target_clf":
        from np_core.models.boosted import BoostedTargetClassifier

        model = BoostedTargetClassifier.load(MODELS / "boosted_target_clf.joblib")
        return model, set(model.supported_targets())
    raise ValueError(name)


def evaluate_block(
    name: str,
    rows: pd.DataFrame,
    scores: np.ndarray,
    ledger_summary: dict[str, Any],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Supplementary pooled evaluation, with the cluster-aware interval."""
    finite = np.isfinite(scores)
    scored = rows[finite]
    s = scores[finite]
    y = scored[LABEL_COL].to_numpy().astype(int)
    n_act, n_all = int(y.sum()), len(y)

    block: dict[str, Any] = {
        "set": name,
        "analysis": "pooled (supplementary)",
        "n_rows": int(len(rows)),
        "n_scored": int(finite.sum()),
        "coverage": round(float(finite.mean()), 4) if len(rows) else 0.0,
        "n_confirmed_active": n_act,
        "n_weak_binder": int(n_all - n_act),
        "active_fraction": round(n_act / n_all, 4) if n_all else None,
        "n_targets": int(scored[TARGET_COL].nunique()),
        "n_compounds": int(scored[COMPOUND_COL].nunique()),
        "scoring_ledger": ledger_summary,
    }
    if n_all == 0:
        block["error"] = "no rows received a score"
        return block
    if n_act == 0 or n_act == n_all:
        block["error"] = "single class: ranking metrics undefined"
        return block

    detail = bedroc_detail(y, s)
    block.update(
        {
            "roc_auc": roc_auc(y, s),
            "pr_auc": pr_auc(y, s),
            "bedroc_alpha20": detail["bedroc"],
            "bedroc_chance": detail["chance_bedroc"],
            "bedroc_above_chance": (
                detail["bedroc"] - detail["chance_bedroc"]
                if detail["bedroc"] is not None and detail["chance_bedroc"] is not None
                else None
            ),
            "ef_1pct": enrichment_factor(y, s, 0.01),
            "ef_5pct": enrichment_factor(y, s, 0.05),
            "precision_at_10": precision_at_k(y, s, 10),
            "brier": brier(y, s) if set(np.unique(s)) > {0, 1} else None,
            "ece": expected_calibration_error(y, s)["ece"] if set(np.unique(s)) > {0, 1} else None,
            "roc_auc_ci95_independent_rows": bootstrap_ci(roc_auc, y, s, n_boot=200, seed=seed),
            "roc_auc_ci95_cluster": cluster_bootstrap(
                scored.reset_index(drop=True), s, roc_auc, n_boot=300, seed=seed,
                target_column=TARGET_COL, compound_column=COMPOUND_COL, label_column=LABEL_COL,
            ),
            "top_1pct": bootstrap_top_fraction(
                scored.reset_index(drop=True), s, fraction=0.01, n_boot=300, seed=seed,
                target_column=TARGET_COL, compound_column=COMPOUND_COL, label_column=LABEL_COL,
            ),
        }
    )
    block["note_on_comparability"] = (
        "pooled across targets whose scores come from different per-target models and "
        "calibrators. The scores are therefore not on a common scale, and part of this "
        "number reflects calibrator offsets rather than discrimination. Per-target results "
        "are the primary analysis."
    )
    return block


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-activity-nM", type=float, default=1000.0)
    ap.add_argument(
        "--species-policy",
        choices=["registry_organism", "any"],
        default="registry_organism",
        help="registry_organism keeps only Homo sapiens rows (default)",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    internal, external, internal_manifest, external_manifest, mapping = load_sides()
    frame, stats = build_eval_frame(
        internal, external,
        min_activity_nM=args.min_activity_nM,
        species_policy=args.species_policy,
    )
    print(f"\nevaluation frame: {len(frame):,} rows after all exclusions")
    for k, v in stats.items():
        if k not in ("note_on_labels", "columns_note", "species_removed_counts",
                     "inchikey_integrity"):
            print(f"  {k}: {v}")

    internal_targets = set(internal["target_id"].unique())
    seen = frame[frame[TARGET_COL].isin(internal_targets)].copy().reset_index(drop=True)
    unseen = frame[~frame[TARGET_COL].isin(internal_targets)].copy().reset_index(drop=True)
    print(f"\nseen-target rows:   {len(seen):,} ({seen[COMPOUND_COL].nunique():,} compounds)")
    print(f"unseen-target rows: {len(unseen):,} ({unseen[COMPOUND_COL].nunique():,} compounds)")

    results: dict[str, Any] = {
        "external_dataset": {
            "dataset_id": external_manifest["dataset_id"],
            "archive_md5": external_manifest["archive_md5"],
            "curation_sources": external_manifest["rows_per_curation"],
            "licence": external_manifest["licence"],
            "construction_accounting": external_manifest.get("construction_accounting"),
        },
        "internal_dataset": {
            "dataset_id": internal_manifest["dataset_id"],
            "activity_sha256": internal_manifest["activity_sha256"],
        },
        "target_mapping": {
            "names_by_status": mapping["names_by_status"],
            "rows_by_name_status": mapping["rows_by_name_status"],
            "rows_by_species_status": mapping["rows_by_species_status"],
            "mapped_targets": mapping["mapped_targets"],
            "n_ambiguous_names": len(mapping["ambiguous_names"]),
            "n_unmapped_names": mapping["n_unmapped_names"],
        },
        "construction": stats,
        "primary_analysis": {},
        "supplementary_pooled": {},
        "limitations": [
            "PDSP records Ki only; there are no confirmed inactive measurements, so a "
            "conventional actives-vs-inactives ROC-AUC cannot be computed. Weak binders are "
            "used as the comparison class and are explicitly not called inactive.",
            "BEDROC is compared against its chance baseline, which depends on the active "
            "fraction and is not zero. A BEDROC below chance_bedroc is a worse-than-chance "
            "ranking.",
            "the internal dataset carries no DOIs, so publication-level overlap with PDSP "
            "cannot be measured; record-level overlap was measured and removed instead",
            "per-target sample sizes are small; targets below the inclusion thresholds are "
            "listed rather than silently dropped",
            "the models were trained on human ChEMBL data; PDSP rows from other species are "
            "excluded from the primary analysis and their count is reported",
        ],
    }

    for adapter in ("sea_lite", "boosted_target_clf"):
        model, supported = _adapter(adapter)
        for label, rows in (("seen_target_new_compound", seen), ("unseen_target", unseen)):
            key = f"{adapter}::{label}"
            if len(rows) == 0:
                results["primary_analysis"][key] = {"set": label, "error": "no rows in this block"}
                continue
            print(f"\nscoring {adapter} on {label} ({len(rows):,} rows)…", flush=True)
            ledger = score_rows(
                model, rows, target_column=TARGET_COL, supported_targets=supported
            )
            scores = ledger.scores(len(rows))
            summary = ledger.summary(len(rows))

            per_target = evaluate_per_target(rows, scores, target_column=TARGET_COL)
            entry: dict[str, Any] = {
                "set": label,
                "analysis": "per-target (primary)",
                "scoring_ledger": summary,
                "n_rows": int(len(rows)),
                "n_scored": int(summary["n_scored"]),
                "coverage": summary["coverage"],
                "per_target": per_target,
                "macro": {
                    metric: macro_average(per_target, metric)
                    for metric in ("roc_auc", "pr_auc", "bedroc", "ef_1pct", "ef_5pct")
                },
                "inclusion_rule": (
                    f"targets with >= {MIN_TARGET_ROWS} scored rows, >= {MIN_TARGET_ACTIVES} "
                    f"confirmed actives and >= {MIN_TARGET_WEAK} weak binders"
                ),
                "n_targets_total": int(len(per_target)),
                "n_targets_eligible": int(
                    sum(1 for m in per_target.values() if m.get("eligible_for_macro"))
                ),
            }
            results["primary_analysis"][key] = entry

            if summary["n_scored"]:
                results["supplementary_pooled"][key] = evaluate_block(
                    label, rows, scores, summary
                )

    # ---- console summary ----------------------------------------------------
    print("\n=== per-target macro (primary) ===")
    for key, block in results["primary_analysis"].items():
        if "error" in block:
            print(f"{key:44s} {block['error']}")
            continue
        macro = block["macro"]["roc_auc"]
        led = block["scoring_ledger"]
        print(
            f"{key:44s} scored={block['n_scored']:4d}/{block['n_rows']:<5d} "
            f"targets={block['n_targets_eligible']:2d}/{block['n_targets_total']:<2d} "
            f"macroAUC={macro['macro_mean'] if macro['macro_mean'] is None else round(macro['macro_mean'], 3)} "
            f"fails={led['n_failures']}"
        )

    print("\n=== pooled (supplementary) ===")
    for key, block in results["supplementary_pooled"].items():
        if "error" in block:
            print(f"{key:44s} {block['error']}")
            continue
        ci = block["roc_auc_ci95_cluster"]
        print(
            f"{key:44s} AUC={block['roc_auc']:.3f} "
            f"(cluster CI {ci['low']:.3f}-{ci['high']:.3f}) "
            f"BEDROC={block['bedroc_alpha20']:.3f} "
            f"chance={block['bedroc_chance']:.3f}"
        )

    BENCH.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.species_policy == "registry_organism" else f"_{args.species_policy}"
    out = BENCH / f"external_validation{suffix}.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out}")
    if args.json:
        print(json.dumps(results, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

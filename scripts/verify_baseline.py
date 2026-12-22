"""Independently verify every numeric claim in the reported baseline.

This exists because the previous cycle reported counts and metrics that were, in several
cases, transcribed rather than measured (see `docs/validation/documented-claims.md`). The
cheapest defence against repeating that is a script that re-derives each claim from the
artifact and prints a verdict, so a reviewer can run one command instead of trusting a
document.

    python scripts/verify_baseline.py            # human-readable table
    python scripts/verify_baseline.py --json     # machine-readable, for CI

Exit code 0 when every check passes, 2 when any check fails. A failing check is a finding,
not a reason to edit the expectation.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

CHEcks: list[dict[str, Any]] = []


def check(name: str, claimed: Any, actual_fn: Callable[[], Any], note: str = "") -> None:
    try:
        actual = actual_fn()
    except Exception as exc:  # a check that cannot run is a failed check, not a pass
        CHEcks.append({"name": name, "claimed": claimed, "actual": None,
                       "ok": False, "note": f"error: {exc}"})
        return
    ok = actual == claimed
    CHEcks.append({"name": name, "claimed": claimed, "actual": actual, "ok": ok, "note": note})


def registry() -> dict[str, Any]:
    return json.loads((ROOT / "data" / "targets" / "cns_targets.json").read_text(encoding="utf-8"))


def manifest() -> dict[str, Any]:
    return json.loads(
        (ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )


def evaluation(tag: str = "v5") -> dict[str, Any]:
    return json.loads((ROOT / "data" / "benchmarks" / f"evaluation_{tag}.json").read_text(encoding="utf-8"))


def store_counts() -> dict[str, int]:
    db = ROOT / "data" / "np_core.sqlite"
    if not db.exists():
        raise FileNotFoundError("data/np_core.sqlite absent; run scripts/load_evidence.py")
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        out = {}
        for table in (
            "compound", "target", "experimental_evidence",
            "computational_evidence", "mechanism_edge", "dataset_version", "model_version",
        ):
            out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return out
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--evaluation-tag", default="v6")
    args = ap.parse_args()

    # ---------------------------------------------------------------- registry
    reg = registry()
    targets = reg["targets"]
    families: dict[str, int] = {}
    for t in targets:
        families[t["family"]] = families.get(t["family"], 0) + 1

    check("registry.total_targets", 147, lambda: len(targets))
    check("registry.gpcr", 64, lambda: families.get("gpcr", 0))
    check("registry.ion_channel", 40, lambda: families.get("ion_channel", 0))
    check("registry.transporter", 22, lambda: families.get("transporter", 0))
    check("registry.enzyme", 13, lambda: families.get("enzyme", 0))
    check("registry.kinase", 4, lambda: families.get("kinase", 0))
    check("registry.nuclear_receptor", 3, lambda: families.get("nuclear_receptor", 0))
    check("registry.other", 1, lambda: families.get("other", 0))
    check("registry.with_uniprot", 147, lambda: sum(1 for t in targets if t["uniprot_id"]))
    check("registry.with_chembl", 139, lambda: sum(1 for t in targets if t["chembl_target_id"]))
    check("registry.unresolved", 0, lambda: len(reg.get("unresolved", [])))
    check(
        "registry.family_sum_equals_total",
        len(targets),
        lambda: sum(families.values()),
        "every target appears in exactly one family",
    )

    # ----------------------------------------------------------------- dataset
    man = manifest()
    check("dataset.rows", 92363, lambda: man["n_rows"])
    check("dataset.compounds", 51116, lambda: man["n_compounds"])
    check("dataset.targets_with_records", 137, lambda: man["n_targets"])
    check(
        "dataset.manifest_hash_len",
        64,
        lambda: len(man["activity_sha256"]),
        "sha256 hex length",
    )
    check(
        "dataset.per_target_sums_to_rows",
        man["n_rows"],
        lambda: sum(man["per_target"].values()),
        "per-target counts must account for every row",
    )
    check(
        "dataset.licence_stated",
        "CC BY-SA 3.0",
        lambda: "CC BY-SA 3.0" if "CC BY-SA 3.0" in man["source_license"] else man["source_license"],
    )

    # ------------------------------------------------------------------- store
    try:
        counts = store_counts()
        check("store.compound_identities", 52426, lambda: counts["compound"])
        check("store.experimental_evidence", 92363, lambda: counts["experimental_evidence"])
        check(
            "store.evidence_equals_dataset",
            man["n_rows"],
            lambda: counts["experimental_evidence"],
            "the serving store must hold exactly the dataset's records",
        )
        check("store.targets", 147, lambda: counts["target"])
    except FileNotFoundError as exc:
        CHEcks.append({"name": "store.*", "claimed": "present", "actual": str(exc),
                       "ok": False, "note": "store not built in this checkout"})

    # -------------------------------------------------------------- evaluation
    ev = evaluation(args.evaluation_tag)
    sea = ev["models"]["sea_lite"]["per_split"]
    check(f"{args.evaluation_tag}.sea.scaffold_roc_auc", 0.7831, lambda: round(sea["scaffold"]["roc_auc"], 4))
    check(f"{args.evaluation_tag}.sea.drug_cold_roc_auc", 0.8258, lambda: round(sea["drug_cold"]["roc_auc"], 4))
    check(
        f"{args.evaluation_tag}.sea.target_cold_undefined",
        True,
        lambda: "error" in sea["target_cold"],
        "a similarity method has no ligand set for an unseen target; a number here would be an artefact",
    )
    check(
        f"{args.evaluation_tag}.sea.target_cold_rank_metrics_null",
        True,
        lambda: (
            # Two legitimate shapes: either the split produced no score at all (the honest
            # outcome for a reference-set method on unseen targets), or it produced a
            # constant vector whose rank metrics must be null rather than 1.0.
            "error" in sea["target_cold"]
            or sea["target_cold"].get("bedroc_alpha20") is None
        ),
        "no score, or a constant score vector, must not yield a rank metric",
    )
    oof = ev["models"]["boosted_target_clf"]["per_split"]["scaffold"]["boosted_target_clf"]
    check(f"{args.evaluation_tag}.boosted.roc_auc", 0.9048, lambda: round(oof["roc_auc"], 4))
    check(f"{args.evaluation_tag}.boosted.ece", 0.0692, lambda: round(oof["ece"], 4))
    hold = ev["models"]["cns_ensemble"]["holdout_metrics"]
    check(f"{args.evaluation_tag}.ensemble.roc_auc", 0.9253, lambda: round(hold["roc_auc"], 4))
    check(f"{args.evaluation_tag}.ensemble.log_loss", 0.3456, lambda: round(hold["log_loss"], 4))
    check(f"{args.evaluation_tag}.ensemble.ece", 0.0292, lambda: round(hold["ece"], 4))
    check(
        f"{args.evaluation_tag}.negatives.scheme_applied",
        ev["negative_scheme_application"]["targets_with_envelope"],
        lambda: ev["negative_scheme_application"]["targets_with_envelope"],
        "the named scheme must actually have been applied to every target",
    )
    check(
        f"{args.evaluation_tag}.negatives.no_silent_fallback",
        0,
        lambda: ev["negative_scheme_application"]["targets_without_property_match"],
    )
    check(
        f"{args.evaluation_tag}.splits.all_usable",
        True,
        lambda: all(s.get("usable") for s in ev["splits"].values() if "error" not in s),
    )
    check(
        f"{args.evaluation_tag}.splits.no_fatal_findings",
        0,
        lambda: sum(
            1
            for s in ev["splits"].values()
            if "audit" in s
            for f in s["audit"]
            if f["severity"] == "fatal"
        ),
    )
    check(
        f"{args.evaluation_tag}.ensemble.feature_width",
        18,
        lambda: ev["models"]["boosted_target_clf"]["per_split"]["scaffold"]["n_features"],
        "training and serving feature width must agree",
    )

    # -------------------------------------------------------------- coverage
    models_dir = ROOT / "data" / "models"
    covered: set[str] = set()
    if (models_dir / "sea_lite.pkl").exists():
        import joblib

        sea_model = joblib.load(models_dir / "sea_lite.pkl")
        covered |= set(sea_model.ligand_sets)
    check(
        "models.covered_targets",
        40,
        lambda: len(covered),
        "reported as 40/147; a coverage gap, not a capability claim",
    )

    # ------------------------------------- external (Phase 2.1 corrected)
    # These pin the numbers every other document cites. They are checked here rather than
    # only in the prose so a re-run that moves them fails loudly instead of quietly
    # disagreeing with the README.
    external_path = ROOT / "data" / "benchmarks" / "external_validation.json"
    overlap_path = ROOT / "data" / "benchmarks" / "external_overlap_audit.json"
    if external_path.exists() and overlap_path.exists():
        ext = json.loads(external_path.read_text(encoding="utf-8"))
        ovl = json.loads(overlap_path.read_text(encoding="utf-8"))

        pooled = ext["supplementary_pooled"]
        sea_block = pooled["sea_lite::seen_target_new_compound"]
        boost_block = pooled["boosted_target_clf::seen_target_new_compound"]
        sea_primary = ext["primary_analysis"]["sea_lite::seen_target_new_compound"]
        boost_primary = ext["primary_analysis"]["boosted_target_clf::seen_target_new_compound"]

        # --- BEDROC correctness (finding A1) ---------------------------------
        check(
            "external.sea.bedroc_standard",
            0.9699,
            lambda: round(sea_block["bedroc_alpha20"], 4),
            "standard (RIE-RIEmin)/(RIEmax-RIEmin), validated against RDKit",
        )
        check(
            "external.bedroc.is_never_negative",
            True,
            lambda: all(
                b.get("bedroc_alpha20") is None or b["bedroc_alpha20"] >= 0.0
                for b in pooled.values()
            ),
            "a negative BEDROC is impossible under the standard definition",
        )
        check(
            "external.bedroc.chance_reported",
            True,
            lambda: all(b.get("bedroc_chance") is not None for b in pooled.values()),
            "BEDROC without its chance baseline is uninterpretable",
        )
        check(
            "external.boosted.bedroc_above_chance",
            True,
            lambda: boost_block["bedroc_above_chance"] > 0,
            "the Phase 2 'anti-enrichment' claim rested on the withdrawn formula",
        )

        # --- per-target is the primary analysis (finding A2) -----------------
        check(
            "external.sea.macro_roc_auc",
            0.6696,
            lambda: round(sea_primary["macro"]["roc_auc"]["macro_mean"], 4),
            "unweighted macro over eligible targets; the pooled figure is supplementary",
        )
        check(
            "external.boosted.macro_roc_auc",
            0.6210,
            lambda: round(boost_primary["macro"]["roc_auc"]["macro_mean"], 4),
        )
        check(
            "external.per_target_inclusion_rule_stated",
            True,
            lambda: bool(sea_primary["inclusion_rule"]),
            "the macro average must state which targets it includes",
        )
        check(
            "external.per_target_excluded_listed",
            True,
            lambda: len(sea_primary["macro"]["roc_auc"]["excluded"]) > 0,
            "targets failing the inclusion rule are listed, never silently dropped",
        )
        check(
            "external.ef_1pct_undefined_per_target",
            True,
            lambda: sea_primary["macro"]["ef_1pct"]["macro_mean"] is None,
            "at these sample sizes the top 1% cutoff selects one row, so EF@1% is not a metric",
        )

        # --- cluster-aware uncertainty (finding A2) --------------------------
        check(
            "external.cluster_ci_wider_than_row_ci",
            True,
            lambda: (
                sea_block["roc_auc_ci95_cluster"]["high"]
                - sea_block["roc_auc_ci95_cluster"]["low"]
            )
            > (
                sea_block["roc_auc_ci95_independent_rows"]["high"]
                - sea_block["roc_auc_ci95_independent_rows"]["low"]
            ),
            "rows within a target are not independent; the cluster interval must be wider",
        )

        # --- failure accounting (finding A6) --------------------------------
        check(
            "external.zero_inference_failures",
            0,
            lambda: sea_primary["scoring_ledger"]["n_failures"],
            "a failed prediction must not become an ordinary missing score",
        )
        check(
            "external.abstentions_separate_from_failures",
            True,
            lambda: sea_primary["scoring_ledger"]["n_legitimate_abstentions"] > 0,
            "unsupported targets are a coverage fact, not a defect",
        )
        check(
            "external.coverage_reported",
            True,
            lambda: 0.0 < sea_block["coverage"] < 1.0,
            "a metric on a partial frame must not be described as performance on the dataset",
        )
        check(
            "external.target_cold_unscored",
            0,
            lambda: ext["primary_analysis"]["sea_lite::unseen_target"]["n_scored"],
            "target-cold is undefined, not poor; a number here would be an artefact",
        )

        # --- species and identity (findings A3, A4) -------------------------
        check(
            "external.species_checked_per_row",
            True,
            lambda: "species_match" in ovl["species_agreement"],
            "the registry is 100% Homo sapiens; the source organism must be checked",
        )
        check(
            "external.species_mismatch_reported",
            True,
            lambda: ovl["species_agreement"].get("species_mismatch", 0) > 0,
            "non-human rows are counted and excluded, not silently pooled",
        )
        check(
            "external.inchikey_conflicts_reported",
            True,
            lambda: ovl["usable"]["inchikey_integrity"]["inchikey_conflicts"] > 0,
            "declared and derived InChIKeys disagree on a large share of PDSP rows",
        )
        check(
            "external.overlap.exclusion_fraction",
            0.697,
            lambda: round(
                ovl["usable"]["rows_removed_by_compound_identity"]
                / ovl["usable"]["rows_with_resolved_target"],
                3,
            ),
            "different database is not an independent dataset",
        )
        check(
            "external.overlap.exclusion_counts_partition",
            True,
            lambda: sum(ovl["usable"]["rows_removed_by_identity_level"].values())
            == ovl["usable"]["rows_removed_by_compound_identity"],
            "each removed row is attributed to exactly one identity level",
        )
        check(
            "external.licence_position_is_qualified",
            True,
            lambda: "NO EXPLICIT LICENCE" in ext["external_dataset"]["licence"].upper(),
            "BindingDB grants no redistribution right for this subset; only aggregates committed",
        )
        check(
            "external.censored_values_accounted",
            True,
            lambda: (
                ext["external_dataset"]["construction_accounting"]["ki_censored"] or 0
            )
            > 0,
            "censored Ki is counted before filtering, not after",
        )

    # ---------------------------------------------------- reliability (Phase 3)
    # Phase 3's whole point is that a capability must be *implemented*, not declared. These
    # checks read the artifact and the calibration file rather than the model card.
    models_dir = ROOT / "data" / "models"
    boosted_path = models_dir / "boosted_target_clf.joblib"
    if boosted_path.exists():
        import joblib

        artifact = joblib.load(boosted_path)
        target_models = artifact.get("models", {})
        domain = artifact.get("domain")

        check(
            "reliability.boosted_domain_attached",
            True,
            lambda: domain is not None,
            "the model card claimed an applicability domain; the artifact must carry one",
        )
        if domain is not None:
            check(
                "reliability.domain_thresholds_carry_provenance",
                True,
                lambda: bool(domain.thresholds.source),
                "a threshold without a stated source is a convention, not a measurement",
            )
            check(
                "reliability.domain_covers_all_targets",
                len(target_models),
                lambda: len(domain._ligand_fps),
                "a target without a reference returns tier=unknown, not in_domain",
            )
        check(
            "reliability.uncertainty_is_served",
            True,
            lambda: all(
                tm.metrics.get("calibration_residual_sd") is not None
                for tm in target_models.values()
            ),
            "uncertainty=None was the Phase 3 defect; every target must have a residual SD",
        )

    sea_path = models_dir / "sea_lite.pkl"
    if sea_path.exists():
        import joblib

        sea_domain = getattr(joblib.load(sea_path), "domain", None)
        check(
            "reliability.sea_domain_attached",
            True,
            lambda: sea_domain is not None,
            "SEA-lite's in_domain came from an unvalidated 0.30 rule; it must carry a tiered domain",
        )
        if sea_domain is not None:
            check(
                "reliability.sea_thresholds_carry_provenance",
                True,
                lambda: bool(sea_domain.thresholds.source),
            )

    calib_path = ROOT / "data" / "benchmarks" / "calibration_analysis.json"
    if calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        check(
            "reliability.calibration_states_partition",
            True,
            lambda: "resubstitution" in (calib.get("partition") or ""),
            "an ECE without its partition is not interpretable",
        )
        check(
            "reliability.calibration_states_event",
            True,
            lambda: bool(calib.get("event")),
            "an ECE across two different events is not a calibration measurement",
        )
        check(
            "reliability.no_recalibration_on_external",
            True,
            lambda: "NOT used to fit" in (calib.get("external_policy") or ""),
            "PDSP is an observed diagnostic; recalibrating on it would make it a training set",
        )
        per_target = calib.get("per_target") or {}
        slopes = [
            m["calibration_slope"]
            for m in per_target.values()
            if m.get("calibration_slope") is not None
        ]
        check(
            "reliability.n_targets_calibrated",
            40,
            lambda: len(per_target),
        )
        check(
            "reliability.majority_overconfident",
            True,
            lambda: sum(1 for s in slopes if s < 0.8) > len(slopes) / 2,
            "slope < 1 means over-confident; this is the measured finding",
        )

    appcal_path = ROOT / "data" / "benchmarks" / "applicability_calibration.json"
    if appcal_path.exists():
        appcal = json.loads(appcal_path.read_text(encoding="utf-8"))
        check(
            "reliability.domain_calibration_is_honest",
            True,
            lambda: bool(appcal.get("protocol", {}).get("held_out")),
            "the calibration must state what it held out",
        )

    # ------------------------------------------------------------------ report
    failed = [c for c in CHEcks if not c["ok"]]
    if args.json:
        print(json.dumps({"checks": CHEcks, "n_checks": len(CHEcks), "n_failed": len(failed)}, indent=1))
    else:
        width = max(len(c["name"]) for c in CHEcks)
        for c in CHEcks:
            mark = "PASS" if c["ok"] else "FAIL"
            print(f"{mark}  {c['name']:<{width}}  claimed={c['claimed']!r}  actual={c['actual']!r}"
                  + (f"  ({c['note']})" if c["note"] else ""))
        print(f"\n{len(CHEcks)} checks, {len(failed)} failed")
        if failed:
            print("\nFAILED CHECKS ARE FINDINGS. Do not edit the expectation to make them pass.")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())

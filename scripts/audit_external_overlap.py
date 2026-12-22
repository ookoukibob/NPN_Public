"""External-validation overlap audit — is the external set actually independent?

A dataset from a different database is **not** automatically independent. Before any metric
is computed, five questions must be answered with numbers:

1. **Compound overlap** — how many external compounds are also in training? (identity: exact
   InChIKey declared *and* derived, skeleton, desalted, tautomer)
2. **Target overlap** — how many external targets map to a training target?
3. **Species agreement** — is the measurement from the organism the registry models?
4. **Record overlap** — is any *same measurement* present on both sides?
5. **Publication overlap** — is any *same paper* on both sides?

Only the rows surviving all of them are usable as external validation. Everything else is
reported, because a validation set that silently includes training rows measures memorisation
— and one that silently includes rat measurements of a human model measures the wrong
protein.

    python scripts/audit_external_overlap.py
    python scripts/audit_external_overlap.py --json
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

from np_core.bench.external_overlap import (  # noqa: E402
    LEVEL_TO_IDENTITY,
    build_training_index,
    exclusion_mask,
)
from np_core.bench.structure_audit import IDENTITY_LEVELS, _identity_maps  # noqa: E402
from np_core.bench.target_mapping import (  # noqa: E402
    map_targets_with_species,
    mapping_report,
)
from np_core.targets.registry import TargetRegistry  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
BENCH = ROOT / "data" / "benchmarks"
CACHE = ROOT / "data" / "cache"


def _strip_ik(key: str) -> str:
    return str(key).replace("IK:", "").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    # ---------------- load both sides -----------------------------------------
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

    print(f"internal rows: {len(internal):,}  compounds: {internal['compound_key'].nunique():,}")
    print(f"external rows: {len(external):,}  compounds: {external['compound_key'].nunique():,}")

    # ---------------- 1. compound overlap, four identity levels ---------------
    index = build_training_index(internal, cache_path=CACHE / "training_identity_index.json",
                                 verbose=True)
    ext_maps = _identity_maps(external["canonical_smiles"].astype(str).tolist())

    compound_overlap: dict[str, Any] = {}
    ext_key_series = external["compound_key"].astype(str)
    ext_values = {
        "exact": [_strip_ik(v).upper() for v in ext_key_series.tolist()],
        "skeleton": [str(v).split("-")[0] for v in ext_maps["skeleton_key"]],
        "desalted": [str(v) for v in ext_maps["desalted_smiles"]],
        "tautomer": [str(v) for v in ext_maps["tautomer"]],
    }
    # The declared key is a second claim about identity; count matches on it too.
    if "inchikey_declared" in external.columns:
        ext_values["exact_declared"] = [
            _strip_ik(v).upper() for v in external["inchikey_declared"].astype(str).tolist()
        ]

    for level in IDENTITY_LEVELS:
        short = next(k for k, v in LEVEL_TO_IDENTITY.items() if v == level)
        pool = set(index["sets"][level])
        hit = pd.Series([v in pool for v in ext_values[short]], index=external.index)
        compound_overlap[level] = {
            "external_rows": int(hit.sum()),
            "external_row_fraction": round(float(hit.mean()), 4),
            "external_compounds": int(external.loc[hit, "compound_key"].nunique()),
        }
    if "exact_declared" in ext_values:
        pool = set(index["sets"]["exact_inchikey"])
        hit = pd.Series(
            [v in pool for v in ext_values["exact_declared"]], index=external.index
        )
        compound_overlap["exact_inchikey_declared"] = {
            "external_rows": int(hit.sum()),
            "external_row_fraction": round(float(hit.mean()), 4),
            "external_compounds": int(external.loc[hit, "compound_key"].nunique()),
            "note": (
                "matches on the InChIKey the source declares rather than the one derived "
                "from its structure; the two disagree on a large fraction of PDSP rows"
            ),
        }

    print("\ncompound overlap with training (symmetric, four levels):")
    for level, stats in compound_overlap.items():
        print(f"  {level:24s} rows {stats['external_rows']:6d} "
              f"({stats['external_row_fraction']:.1%}) compounds {stats['external_compounds']:5d}")

    # ---------------- 2. target overlap ---------------------------------------
    resolved = external[external["mapping_status"] == "resolved"]
    mapped_targets = set(resolved["target_id"].dropna().unique())
    internal_targets = set(internal["target_id"].unique())
    target_overlap = {
        "external_distinct_raw_names": int(external["target_name_raw"].nunique()),
        "external_names_resolved": int((external["mapping_status"] == "resolved").sum()),
        "external_mapped_to_registry": int(len(mapped_targets)),
        "external_also_in_training": int(len(mapped_targets & internal_targets)),
        "external_targets_not_trained": int(len(mapped_targets - internal_targets)),
        "training_targets_total": int(len(internal_targets)),
        "registry_organism": "Homo sapiens (all 147 registry targets)",
    }
    print("\ntarget overlap:")
    for k, v in target_overlap.items():
        print(f"  {k:34s} {v}")

    # ---------------- 3. species agreement ------------------------------------
    species_status_counts = (
        {str(k): int(v) for k, v in external["species_status"].value_counts().items()}
        if "species_status" in external
        else {}
    )
    print("\nspecies agreement (per row):")
    for k, v in species_status_counts.items():
        print(f"  {k:22s} {v:6d}")

    # ---------------- 4. record overlap (same measurement twice) --------------
    ext_rec = resolved.copy()
    ext_rec["ki_round"] = pd.to_numeric(ext_rec["ki_nM"], errors="coerce").round(3)
    internal_rec = internal.copy()
    internal_rec["ki_round"] = pd.to_numeric(internal_rec["value"], errors="coerce").round(3)
    key = ["compound_key", "target_id", "ki_round"]
    merged = ext_rec.merge(
        internal_rec[key].drop_duplicates(), on=key, how="inner", indicator=True
    )
    record_overlap = {
        "external_rows_with_target": int(len(ext_rec)),
        "identical_measurements_in_both": int(len(merged)),
        "fraction": round(len(merged) / max(1, len(ext_rec)), 4),
    }
    print("\nrecord overlap (same compound + target + Ki to 3 dp):")
    for k, v in record_overlap.items():
        print(f"  {k:36s} {v}")

    # ---------------- 5. publication overlap ---------------------------------
    ext_doi = set(ext_rec["doi"].astype(str).str.lower().str.strip()) - {"", "nan", "none"}
    publication_overlap = {
        "external_distinct_dois": int(len(ext_doi)),
        "internal_doi_available": bool(
            "publication_doi" in internal.columns and internal["publication_doi"].notna().any()
        ),
        "note": (
            "the internal dataset does not carry DOIs (ChEMBL ingestion stored the document "
            "id as replication_group and a journal-year citation), so publication-level "
            "overlap with the external set cannot be measured directly. What can be measured "
            "is record-level overlap (above), which is the stronger test: an identical "
            "compound-target-value in both sets is the same observation regardless of how it "
            "was cited."
        ),
    }
    print("\npublication overlap:")
    print(f"  external distinct DOIs: {publication_overlap['external_distinct_dois']}")
    print(f"  internal DOIs available: {publication_overlap['internal_doi_available']}")

    # ---------------- 6. the usable external test set ------------------------
    # Usable = resolved target AND compound absent from training at all four identity
    # levels. Species is applied as a *reported stratification*, not as a silent filter:
    # the primary analysis restricts to species-matched rows and the mismatch rows are
    # counted so the cost of that restriction is visible.
    gate_input = resolved.copy()
    keep, excluded_counts, gate_diagnostics = exclusion_mask(external=gate_input, index=index)
    clean = gate_input[keep].copy()

    species_ok = clean["species_match"] if "species_match" in clean else pd.Series(True, index=clean.index)
    clean_human = clean[species_ok]
    unseen_target = clean_human[~clean_human["target_id"].isin(internal_targets)]
    seen_target = clean_human[clean_human["target_id"].isin(internal_targets)]

    usable = {
        "rows_with_resolved_target": int(len(resolved)),
        "rows_removed_by_compound_identity": int((~keep).sum()),
        "rows_removed_by_identity_level": {k: int(v) for k, v in excluded_counts.items()},
        "rows_after_compound_gate": int(len(clean)),
        "rows_after_compound_gate_species_matched": int(len(clean_human)),
        "rows_lost_to_species_mismatch": int(len(clean) - len(clean_human)),
        "rows_on_unseen_target": int(len(unseen_target)),
        "rows_on_seen_target": int(len(seen_target)),
        "compounds_on_unseen_target": int(unseen_target["compound_key"].nunique()),
        "compounds_on_seen_target": int(seen_target["compound_key"].nunique()),
        "inchikey_integrity": gate_diagnostics,
        "note": (
            "rows on a seen target with a compound never seen are a drug-cold test; rows on "
            "an unseen target are a target-cold test. Both require the compound to be absent "
            "from training at every identity level AND the measurement to come from the "
            "registry organism. This count is the evaluation frame that "
            "scripts/run_external_validation.py scores."
        ),
    }
    print("\nusable external rows:")
    for k, v in usable.items():
        if k not in ("note", "inchikey_integrity"):
            print(f"  {k:46s} {v}")

    report = {
        "internal": {
            "dataset_id": internal_manifest["dataset_id"],
            "rows": int(len(internal)),
            "compounds": int(internal["compound_key"].nunique()),
        },
        "external": {
            "dataset_id": external_manifest["dataset_id"],
            "rows": int(len(external)),
            "compounds": int(external["compound_key"].nunique()),
            "archive_md5": external_manifest["archive_md5"],
            "curation_sources": external_manifest["rows_per_curation"],
            "construction_accounting": external_manifest.get("construction_accounting"),
        },
        "compound_overlap": compound_overlap,
        "target_overlap": target_overlap,
        "species_agreement": species_status_counts,
        "record_overlap": record_overlap,
        "publication_overlap": publication_overlap,
        "target_mapping": mapping,
        "usable": usable,
        "verdict": _verdict(compound_overlap, record_overlap, usable, species_status_counts),
    }

    BENCH.mkdir(parents=True, exist_ok=True)
    out = BENCH / "external_overlap_audit.json"
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    print("\nverdict:")
    for line in report["verdict"]:
        print(f"  - {line}")
    print(f"\n-> {out}")

    if args.json:
        print(json.dumps(report, indent=1, default=str))
    return 0


def _verdict(
    compound_overlap: dict[str, Any],
    record_overlap: dict[str, Any],
    usable: dict[str, Any],
    species_counts: dict[str, int],
) -> list[str]:
    lines: list[str] = []
    exact = compound_overlap["exact_inchikey"]["external_row_fraction"]
    if exact > 0.5:
        lines.append(
            f"WARNING: {exact:.1%} of external rows are compounds already in training. This "
            "subset is largely a re-measurement set, not an independent one."
        )
    elif exact > 0.1:
        lines.append(
            f"{exact:.1%} of external rows share an exact compound with training; those rows "
            "are excluded from the validation metric."
        )
    else:
        lines.append(f"only {exact:.1%} of external rows share an exact compound with training.")

    identical = record_overlap["identical_measurements_in_both"]
    if identical:
        lines.append(
            f"{identical} external rows are an identical measurement (compound + target + Ki) "
            "to a training row: these are the same observation and must be removed."
        )
    else:
        lines.append("no identical (compound, target, Ki) measurement appears on both sides.")

    lost = usable["rows_lost_to_species_mismatch"]
    if lost:
        total = usable["rows_after_compound_gate"]
        lines.append(
            f"{lost} of {total} rows ({lost / max(1, total):.1%}) that survived the compound "
            "gate are measurements of a non-human orthologue. The registry models human "
            "proteins, so the primary analysis excludes them; they are reported rather than "
            "silently pooled."
        )

    if usable["rows_on_unseen_target"] == 0:
        lines.append(
            "no external row lands on an unseen target, so this set cannot test target-cold "
            "generalisation; it can only test drug-cold performance on the mapped targets."
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())

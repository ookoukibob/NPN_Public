"""Reproducible binding-population definitions for Phase 3.9.1 / 3.9.1.1 reports.

Reads a candidate parquet read-only and prints deterministic JSON with the exact filters:

  * binding_rows_all:
        assay_modality == "binding"
  * binding_quarantined_null_mechanism:
        assay_modality == "binding" AND mechanism IS NULL
        (these are preserved quarantined rows, measurement_present == False)
  * binding_measured_explicit_mechanism:
        assay_modality == "binding" AND measurement_present == True
        AND mechanism IS NOT NULL AND mechanism NOT IN ("unknown", "binding_only")
  * binding_mask_including_null:
        assay_modality == "binding" AND mechanism NOT IN ("unknown", "binding_only")
        OR mechanism IS NULL  -- i.e. the mask that yields 98,456 on 2026-12-18
  * binding_measured_unknown_mechanism:
        assay_modality == "binding" AND measurement_present == True
        AND mechanism == "unknown"
  * binding_measured_binding_only:
        assay_modality == "binding" AND measurement_present == True
        AND mechanism == "binding_only"

Usage:
    python scripts/analyze_phase_3_9_1_1_population.py
    python scripts/analyze_phase_3_9_1_1_population.py --dataset-id cns_chembl_candidate_20261218
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "cns_chembl_candidate_20261218"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def analyze(dataset_id: str = DEFAULT_DATASET, repo: Path = REPO) -> dict:
    d = repo / "data" / "candidates" / dataset_id
    parquet = d / f"{dataset_id}.activities.parquet"
    manifest = d / f"{dataset_id}.manifest.json"
    frame = pd.read_parquet(parquet)
    mech = frame["mechanism"]
    modality = frame["assay_modality"]
    measured = frame["measurement_present"].astype(bool)
    binding = modality.eq("binding")
    explicit_mech = mech.notna() & ~mech.isin(["unknown", "binding_only"])
    null_mech = mech.isna()
    mask_including_null = binding & (mech.isin(["unknown", "binding_only"]) == False)  # noqa: E712

    def _ids(series: pd.Series) -> list[str]:
        return sorted(series.astype(str).tolist())

    def _counts(series: pd.Series) -> dict[str, int]:
        return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}

    result = {
        "dataset_id": dataset_id,
        "parquet_sha256": sha256(parquet),
        "manifest_sha256": sha256(manifest) if manifest.exists() else None,
        "rows_total": int(len(frame)),
        "definitions": {
            "binding_rows_all": "assay_modality == 'binding'",
            "binding_quarantined_null_mechanism": (
                "assay_modality == 'binding' AND mechanism IS NULL "
                "(measurement_present == False; preserved quarantined rows)"
            ),
            "binding_measured_explicit_mechanism": (
                "assay_modality == 'binding' AND measurement_present == True "
                "AND mechanism IS NOT NULL AND mechanism NOT IN ('unknown','binding_only')"
            ),
            "binding_mask_including_null": (
                "assay_modality == 'binding' AND mechanism IS NOT IN "
                "('unknown','binding_only') (NULL mechanism satisfies NOT IN because it is "
                "not one of those values; this is the mask that yields 98,456 on 20261218)"
            ),
            "binding_measured_unknown_mechanism": (
                "assay_modality == 'binding' AND measurement_present == True "
                "AND mechanism == 'unknown'"
            ),
            "binding_measured_binding_only": (
                "assay_modality == 'binding' AND measurement_present == True "
                "AND mechanism == 'binding_only'"
            ),
        },
        "binding_rows_all": int(binding.sum()),
        "binding_quarantined_null_mechanism": int((binding & null_mech).sum()),
        "binding_quarantined_null_measurement_present": _counts(
            frame.loc[binding & null_mech, "measurement_present"]
        ),
        "binding_measured_explicit_mechanism": int(
            (binding & measured & explicit_mech).sum()
        ),
        "binding_measured_explicit_mechanism_by_mechanism": _counts(
            frame.loc[binding & measured & explicit_mech, "mechanism"]
        ),
        "binding_mask_including_null": int(mask_including_null.sum()),
        "binding_measured_unknown_mechanism": int(
            (binding & measured & mech.eq("unknown")).sum()
        ),
        "binding_measured_binding_only": int(
            (binding & measured & mech.eq("binding_only")).sum()
        ),
        "binding_measured_explicit_source_action_null": int(
            frame.loc[
                binding & measured & explicit_mech, "source_action_type"
            ].isna().sum()
        ),
        "binding_measured_explicit_functional_effect_nonnull": int(
            frame.loc[
                binding & measured & explicit_mech, "functional_effect"
            ].notna().sum()
        ),
        "binding_quarantined_null_mechanism_source_action_nonnull": int(
            frame.loc[binding & null_mech, "source_action_type"].notna().sum()
        ),
        "identity_checks": {
            "explicit_plus_quarantined_null_equals_mask": (
                int((binding & measured & explicit_mech).sum())
                + int((binding & null_mech).sum())
                == int(mask_including_null.sum())
            ),
            "partition_sum_equals_binding_all": (
                int((binding & null_mech).sum())
                + int((binding & measured & mech.eq("unknown")).sum())
                + int((binding & measured & mech.eq("binding_only")).sum())
                + int((binding & measured & explicit_mech).sum())
                == int(binding.sum())
            ),
        },
    }
    if dataset_id == "cns_chembl_candidate_20261218":
        result["historical_erratum_assertion"] = {
            "reported_98_456": 98456,
            "correct_explicit_23_165": 23165,
            "correct_quarantined_null_75_291": 75291,
            "sum": 98456,
            "matches_artifact": bool(
                int((binding & measured & explicit_mech).sum()) == 23165
                and int((binding & null_mech).sum()) == 75291
                and int(mask_including_null.sum()) == 98456
            ),
        }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default=DEFAULT_DATASET)
    args = ap.parse_args()
    print(json.dumps(analyze(args.dataset_id), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

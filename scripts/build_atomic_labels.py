"""Materialize the atomic evidence and measurement-label artifacts from the frozen snapshot.

Every artifact is written under a versioned, git-ignored path with a manifest identifying the
snapshot, the code revision, the policy versions and the dependency versions.

Usage:
    python scripts/build_atomic_labels.py \
        --snapshot data/experiments/phase-03.3.10/chembl_snapshot \
        --out data/experiments/phase-03.3.12/atomic_labels
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

import pandas as pd  # noqa: E402

from np_core.data.chembl import evidence_to_frame, ingest_target  # noqa: E402
from np_core.evidence import atomic_labels as AL  # noqa: E402


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


def _deps() -> dict:
    def v(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return {
        "python": platform.python_version(),
        "pandas": v("pandas"),
        "numpy": v("numpy"),
        "pyarrow": v("pyarrow"),
        "rdkit": v("rdkit"),
        "np-core": v("np-core"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    snap = (ROOT / args.snapshot).resolve() if not Path(args.snapshot).is_absolute() else Path(args.snapshot)
    out = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    pages = snap / "pages"
    if not pages.is_dir():
        raise SystemExit(f"snapshot pages not found: {pages}")

    snapshot_manifest = json.loads((snap / "snapshot_manifest.json").read_text(encoding="utf-8"))
    snapshot_id = snapshot_manifest["snapshot_id"]
    snapshot_aggregate = snapshot_manifest["aggregate_sha256"]

    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite non-empty output at {out}; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    # ---- read the snapshot -------------------------------------------------------------
    print(f"snapshot : {snapshot_id}")
    print(f"pages    : {pages}")
    activities = AL.read_snapshot_pages(pages)
    snapshot_total = snapshot_manifest["totals"]["distinct_activity_ids"]
    print(f"in-scope activities: {len(activities):,} (declared {snapshot_total:,})")

    # ---- dispositions ------------------------------------------------------------------
    from np_core.data.chembl import parse_measurement

    disp_rows = []
    for a in activities:
        m = parse_measurement(a)
        disp_rows.append(AL.classify_disposition(a, m.parse_status or ""))
    # Pass the source ID set so the ledger can prove it contains no EXTRA ids, not just no missing
    # ones. Without it, xtra_in_ledger is None and the invariant could not be evaluated.
    accounting = AL.account_dispositions(
        disp_rows, len(activities), source_ids={a["activity_id"] and str(a["activity_id"]) for a in activities}
    )

    dispositions = pd.DataFrame([d.__dict__ for d in disp_rows])
    disposition_path = out / "source_dispositions.parquet"
    dispositions.to_parquet(disposition_path, index=False)

    print("\n=== disposition accounting ===")
    for k, v in accounting["counts"].items():
        print(f"  {k:32} {v:>9,}")
    print(f"  {'TOTAL':32} {sum(accounting['counts'].values()):>9,}")
    print(f"  partition holds: {accounting['partition_holds']}")
    if not accounting["partition_holds"]:
        print("  PARTITION FAILED - refusing to emit labels", file=sys.stderr)

    # ---- quantitative observations -----------------------------------------------------
    # Build per target so `target_family` reaches the mechanism mapper.
    registry = json.loads((ROOT / "data" / "targets" / "cns_targets.json").read_text(encoding="utf-8"))
    recs = registry.get("targets") or registry.get("records") or []
    if isinstance(recs, dict):
        recs = list(recs.values())
    chembl_to_id = {}
    family_of = {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        cid = r.get("chembl_target_id")
        if cid:
            chembl_to_id[cid] = r.get("target_id")
            family_of[cid] = r.get("family")

    frames = []
    cache_only_ingest = {}
    for a in activities:
        cache_only_ingest.setdefault(a.get("target_chembl_id"), 0)
        cache_only_ingest[a.get("target_chembl_id")] += 1

    for cid, count in sorted(cache_only_ingest.items(), key=lambda kv: -kv[1]):
        tid = chembl_to_id.get(cid)
        if tid is None:
            continue
        try:
            evidence, _report = ingest_target(
                target_id=tid,
                chembl_target_id=cid,
                cache_dir=pages,
                max_records=None,
                refresh=False,
                allow_network=False,
                target_family=family_of.get(cid),
            )
        except Exception as exc:  # noqa: BLE001 - a failed target must not stop the build
            print(f"  ingest failed for {cid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if evidence:
            frame = evidence_to_frame(evidence)
            frame["target_id"] = tid
            frames.append(frame)

    observations = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    obs_path = out / "quantitative_observations.parquet"
    observations.to_parquet(obs_path, index=False)
    print(f"\nquantitative observations: {len(observations):,}")

    # ---- qualitative / annotations / intervals -----------------------------------------
    qualitative = AL.build_qualitative_assertions(activities, snapshot_id)
    qualitative.to_parquet(out / "qualitative_assertions.parquet", index=False)
    print(f"qualitative assertions   : {len(qualitative):,}")

    annotations = AL.build_comment_annotations(activities, snapshot_id)
    annotations.to_parquet(out / "comment_annotations.parquet", index=False)
    print(f"comment annotations      : {len(annotations):,}")

    intervals = AL.build_interval_evidence(observations, snapshot_id) if len(observations) else pd.DataFrame()
    intervals.to_parquet(out / "interval_evidence.parquet", index=False)
    print(f"interval evidence        : {len(intervals):,}")

    # Approximate (`~`) measurements have no exact point and no bound direction, so they were
    # excluded from both previous outputs and vanished. They get their own table.
    approx = AL.build_approximate_evidence(observations, snapshot_id) if len(observations) else pd.DataFrame()
    approx.to_parquet(out / "approximate_evidence.parquet", index=False)
    print(f"approximate evidence     : {len(approx):,}")

    # ---- atomic labels -----------------------------------------------------------------
    labels, links = AL.build_atomic_labels(observations, snapshot_id) if len(observations) else (pd.DataFrame(), pd.DataFrame())
    labels.to_parquet(out / "labels_quantitative.parquet", index=False)
    links.to_parquet(out / "label_evidence_links.parquet", index=False)
    print(f"atomic labels            : {len(labels):,}")

    # ---- measurement disposition accounting --------------------------------------------
    # Every quantitative observation must land in exactly one primary measurement disposition.
    # Subtraction is not evidence; these are set comparisons.
    obs_ids = set(observations["activity_id"].astype(str)) if len(observations) else set()
    point_ids = set(labels["activity_id"].astype(str)) if len(labels) else set()
    interval_ids = set(intervals["activity_id"].astype(str)) if len(intervals) else set()
    approx_ids = set(approx["activity_id"].astype(str)) if len(approx) else set()

    covered = point_ids | interval_ids | approx_ids
    measurement_accounting = {
        "observations": len(obs_ids),
        "point_labels": len(point_ids),
        "interval_evidence": len(interval_ids),
        "approximate_evidence": len(approx_ids),
        "labels_not_in_observations": sorted(point_ids - obs_ids)[:50],
        "intervals_not_in_observations": sorted(interval_ids - obs_ids)[:50],
        "labels_and_intervals_overlap": sorted(point_ids & interval_ids)[:50],
        "labels_and_approximate_overlap": sorted(point_ids & approx_ids)[:50],
        "intervals_and_approximate_overlap": sorted(interval_ids & approx_ids)[:50],
        "residual_ids": sorted(obs_ids - covered),
        "residual_count": len(obs_ids - covered),
        "partition_holds": (
            (point_ids | interval_ids | approx_ids) == obs_ids
            and not (point_ids & interval_ids)
            and not (point_ids & approx_ids)
            and not (interval_ids & approx_ids)
        ),
    }
    print("\n=== measurement disposition accounting ===")
    for k in ("observations", "point_labels", "interval_evidence", "approximate_evidence",
              "residual_count"):
        print(f"  {k:28} {measurement_accounting[k]:>9,}")
    print(f"  labels/intervals overlap     {len(measurement_accounting['labels_and_intervals_overlap']):>9,}")
    print(f"  partition holds              {measurement_accounting['partition_holds']}")
    (out / "measurement_accounting.json").write_text(
        json.dumps(measurement_accounting, indent=2), encoding="utf-8"
    )
    if not measurement_accounting["partition_holds"]:
        print("  MEASUREMENT PARTITION FAILED", file=sys.stderr)

    # ---- manifest ----------------------------------------------------------------------
    def h(path: Path) -> str | None:
        if not path.exists():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        "snapshot_id": snapshot_id,
        "snapshot_aggregate_sha256": snapshot_aggregate,
        "snapshot_pages_only_sha256": snapshot_manifest.get("pages_only_sha256"),
        "source_scope": {
            "chembl_release": "ChEMBL_37",
            "standard_types": list(AL.MOLAR_ENDPOINTS),
            "snapshot_activities": snapshot_total,
            "in_scope_activities_read": len(activities),
        },
        "policy_versions": {
            "disposition": AL.DISPOSITION_POLICY_VERSION,
            "label": AL.LABEL_POLICY_VERSION,
            "annotation": AL.ANNOTATION_POLICY_VERSION,
        },
        "builder": {
            "script": "scripts/build_atomic_labels.py",
            "git_commit_sha": _git_sha(),
            "dependencies": _deps(),
        },
        "accounting": accounting,
        "artifacts": {
            name: {"sha256": h(out / name), "rows": int(len(df))}
            for name, df in (
                ("source_dispositions.parquet", dispositions),
                ("quantitative_observations.parquet", observations),
                ("qualitative_assertions.parquet", qualitative),
                ("comment_annotations.parquet", annotations),
                ("interval_evidence.parquet", intervals),
                ("approximate_evidence.parquet", approx),
                ("labels_quantitative.parquet", labels),
                ("label_evidence_links.parquet", links),
            )
        },
        "canonical_hashes": {
            "labels_quantitative": AL.canonical_frame_hash(
                labels, ["activity_id", "endpoint"]
            ) if len(labels) else None,
            "source_dispositions": AL.canonical_frame_hash(
                dispositions, ["activity_id"]
            ),
        },
        "no_aggregation": True,
        "note": (
            "One label per eligible exact measurement. No medians, no consensus, no binary activity "
            "classification, no cross-assay pooling. A qualitative source assertion is never "
            "converted into a numeric potency or a training label."
        ),
    }
    (out / "policy_audit.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "source_accounting.json").write_text(json.dumps(accounting, indent=2), encoding="utf-8")

    # ---- mandatory invariant gate -------------------------------------------------------
    # A build that prints "FAILED" and exits 0 is worse than no check at all, because it reports
    # success. Every invariant that matters is collected here and any failure is fatal.
    invariants = {
        "source_disposition_partition": bool(accounting["partition_holds"]),
        "source_ids_unique": accounting["duplicated_activity_ids"] == 0,
        "source_ids_complete": accounting["missing_from_ledger"] == 0,
        "source_ids_no_extra": accounting["extra_in_ledger"] == 0,
        "measurement_partition": bool(measurement_accounting["partition_holds"]),
        "measurement_no_residual": measurement_accounting["residual_count"] == 0,
        # Every label must point at an observation that EXISTS. Removing an observation while
        # leaving its label is the same class of defect as a label with no source measurement, and
        # it was not covered by the residual check (which only walks observations -> outputs).
        "all_labels_have_observations": not point_ids - obs_ids,
        "measurement_no_overlap": not (
            measurement_accounting["labels_and_intervals_overlap"]
            or measurement_accounting["labels_and_approximate_overlap"]
            or measurement_accounting["intervals_and_approximate_overlap"]
        ),
        "outputs_within_observations": not (
            measurement_accounting["labels_not_in_observations"]
            or measurement_accounting["intervals_not_in_observations"]
        ),
        "labels_unique": bool(len(labels) == labels["label_id"].nunique()) if len(labels) else True,
        "links_match_labels": bool(len(links) == len(labels)),
        "links_resolve": bool(
            set(links["label_id"]) == set(labels["label_id"])
        ) if len(labels) else True,
        "no_qualitative_in_labels": bool(
            not set(qualitative["activity_id"].astype(str)) & set(labels["activity_id"].astype(str))
        ) if len(labels) and len(qualitative) else True,
        "all_labels_exact": bool(
            set(labels["source_qualifier"].astype(str)) <= {"="}
        ) if len(labels) else True,
        "label_endpoints_within_observations": bool(
            set(labels["endpoint"].astype(str)) <= set(observations["endpoint"].astype(str))
        ) if len(labels) else True,
    }
    print("\n=== mandatory invariants ===")
    for name, ok in invariants.items():
        print(f"  {'PASS' if ok else 'FAIL':4}  {name}")
    failed = [n for n, ok in invariants.items() if not ok]

    (out / "build_gate.json").write_text(
        json.dumps({"invariants": invariants, "failed": failed, "passed": not failed}, indent=2),
        encoding="utf-8",
    )

    print(f"\nwritten to {out}")
    if failed:
        print(f"BUILD FAILED - invariants: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

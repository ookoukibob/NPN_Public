"""Work Package C3: the reproducibility manifest.

One experiment must be fully determined by a single record: inputs, configuration, outputs. This script
writes that record for each frozen benchmark and the DRD2 regression, computing every hash from the actual
files and database rather than transcribing from a report.

The record is written to data/experiments/phase-03.8/manifests/ (git-ignored, like the data it describes).
A small index that lists what exists is committed, so a reader can see the shape without the binaries.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

import psycopg
import yaml

SNAP = "chembl-snapshot-20261201T075425Z"
OUT = REPO / "data" / "experiments" / "phase-03.8" / "manifests"
BENCH = REPO / "data" / "experiments" / "phase-03.5" / "benchmarks"
QUAL = REPO / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression"


def sha256_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", check=False)
    return r.stdout.strip()


def sql_hash(rel: str) -> dict:
    """Hash the SQL *with line endings normalised*, matching how the loaders read it.

    A CRLF checkout and an LF checkout must produce the same hash, otherwise the manifest depends on the
    platform rather than on the query.

    `exists` is always present. An earlier version omitted it on the success path, so a reader could not
    distinguish "the file was found and hashed" from "the field was never written".
    """
    p = REPO / "services" / "np-core" / "sql" / "queries" / rel
    if not p.exists():
        return {"path": rel, "exists": False, "sha256": None}
    text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    return {
        "path": rel,
        "exists": True,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "bytes_lf_normalised": len(text.encode()),
    }


def env_block() -> dict:
    import rdkit
    import numpy
    import pandas
    import sklearn

    with psycopg.connect(os.environ["NPN_DATABASE_URL"], connect_timeout=5) as c, c.cursor() as cur:
        cur.execute("SHOW server_version")
        pg = cur.fetchone()[0]
        cur.execute("SELECT version FROM npn.schema_version ORDER BY applied_at DESC LIMIT 1")
        row = cur.fetchone()
        schema = row[0] if row else None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "rdkit": rdkit.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "postgresql": pg,
        "schema_version": schema,
        "node": subprocess.run(["node", "--version"], capture_output=True, text=True,
                               check=False).stdout.strip(),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    commit = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    env = env_block()

    print(f"commit {commit[:12]} on {branch}")
    print(f"environment: {env}\n")

    written = []

    # ---------------- the three frozen classification cohorts ----------------
    reg = yaml.safe_load(
        (REPO / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
        .read_text(encoding="utf-8"))

    for cid in ("kcnh2_ic50", "ache_ic50", "oprm1_ki"):
        c = next(x for x in reg["candidates"] if x["candidate_id"] == cid)
        d = BENCH / cid
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        rec = {
            "manifest_version": "npn-repro-1.0.0",
            "kind": "frozen_benchmark",
            "cohort": cid,
            "registered_target": c.get("target_id") or c.get("target"),
            "registered_endpoint": c.get("endpoint"),
            "assay_context": c.get("default_assay_context"),
            "snapshot_id": SNAP,
            "git": {"commit": commit, "branch": branch},
            "dataset": {
                "dataset_id": manifest.get("dataset_id"),
                # The frozen cohorts do persist a parquet; the schema requires this to be stated.
                "persisted_dataset": (d / "dataset.parquet").exists(),
                "dataset_sha256": sha256_file(d / "dataset.parquet"),
                "rows": manifest.get("counts", {}).get("eligible_rows"),
                "compounds": manifest.get("counts", {}).get("compounds"),
                "excluded": manifest.get("counts", {}).get("excluded"),
                "manifest_sha256": sha256_file(d / "manifest.json"),
            },
            # Hash the query the registry declares LIVE, never a hardcoded version. The first version of
            # this script assumed eligible_v2/exclusions_v3 for every cohort; KCNH2 actually runs
            # eligible_v3/exclusions_v4 and OPRM1 exclusions_v4, so the manifests hashed historical files --
            # one of which (kcnh2_ic50/eligible_v2) does not even execute on PostgreSQL 18.
            "sql": {
                "eligible": sql_hash(c["canonical_query"] + ".sql"),
                "exclusions": sql_hash(c["exclusion_query"] + ".sql"),
                "resolved_from": "candidate_registry.yaml (canonical_query / exclusion_query)",
            },
            "feature_set_version": "ecfp4-2048+desc-v1",
            "environment": env,
        }
        p = OUT / f"{cid}.repro.json"
        p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        written.append(p.name)
        print(f"  {cid:12} rows={rec['dataset']['rows']:,}  "
              f"dataset={str(rec['dataset']['dataset_sha256'])[:12]}")

    # ---------------- the DRD2 regression ----------------
    ev = json.loads((QUAL / "evaluation.json").read_text(encoding="utf-8"))
    art = REPO / "data" / "models" / "drd2_ki_regressor.joblib"
    rec = {
        "manifest_version": "npn-repro-1.0.0",
        "kind": "regression_model",
        "model_id": "drd2_ki_regressor",
        "target_id": ev["target_id"],
        "endpoint": ev["endpoint"],
        "label_scale": ev["label"],
        "snapshot_id": SNAP,
        "git": {"commit": commit, "branch": branch},
        "dataset": {
            "eligible_population": ev.get("eligible_population"),
            # The regression does not persist a frozen dataset parquet: the cohort is re-derived from the
            # canonical SQL on demand, and only evaluation.json is written. Recording `dataset_sha256: null`
            # would look like a failed field; this states the situation instead.
            "persisted_dataset": False,
            "dataset_sha256": None,
            "dataset_note": (
                "no frozen parquet exists for the regression; the population is reproducible from "
                "benchmarks/drd2_ki/eligible_v2.sql plus the recorded split configuration, and the "
                "evaluation output is hashed under evaluation_json_sha256"),
            # The SERVING split is scaffold-disjoint. The top-level `split` block in evaluation.json describes
            # the structure-disjoint protocol, so the serving fold sizes must come from the scaffold block —
            # reading the top-level one would label a structure split as the served configuration.
            "split_kind": ev["evaluation_scaffold_disjoint"]["split"]["kind"],
            "split_group": ev["evaluation_scaffold_disjoint"]["split"]["group"],
            "seed": ev["split"]["seed"],
            "rows": ev["evaluation_scaffold_disjoint"]["split"]["rows"],
            "structures": (ev["evaluation_scaffold_disjoint"]["split"].get("structures")
                           or ev.get("structures")),
            "reference_evaluation": {
                "kind": ev["split"]["kind"],
                "group": ev["split"]["group"],
                "rows": ev["split"]["rows"],
                "note": "reported for comparison only; not the served configuration",
            },
        },
        "sql": {"eligible": sql_hash("benchmarks/drd2_ki/eligible_v2.sql")},
        "features": ev["features"],
        "artifact": {
            "path": str(art.relative_to(REPO)),
            "sha256": sha256_file(art),
            "committed_to_git": False,
            "regenerate_with": "scripts/train_drd2_affinity_regressor.py",
        },
        "serving_split": "scaffold_disjoint",
        "metrics": {
            "scaffold_disjoint": ev["evaluation_scaffold_disjoint"]["model"],
            "structure_disjoint_reference": ev["evaluation_structure_disjoint"]["model"],
        },
        "coverage": {
            "nominal": ev["evaluation_scaffold_disjoint"]["coverage"]["nominal_coverage"],
            "observed": ev["evaluation_scaffold_disjoint"]["coverage"]["observed_test_coverage"],
        },
        "evaluation_json_sha256": sha256_file(QUAL / "evaluation.json"),
        "environment": env,
    }
    p = OUT / "drd2_ki_regression.repro.json"
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    written.append(p.name)
    print(f"  drd2_ki_regression artifact={str(rec['artifact']['sha256'])[:12]}  "
          f"rows={rec['dataset']['rows']}")

    # ---------------- a committed index ----------------
    index = {
        "note": ("Manifests record the exact inputs, configuration and outputs of one experiment. The "
                 "manifests themselves live under data/ (git-ignored, beside the datasets they hash); this "
                 "index is committed so a reader can see what exists and how to regenerate it."),
        "manifests": written,
        "generated_by": "scripts/write_repro_manifests.py",
        "manifest_version": "npn-repro-1.0.0",
        "commit_at_generation": commit,
    }
    (REPO / "docs" / "validation" / "reproducibility-index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8")
    print(f"\nwrote {len(written)} manifests to {OUT.relative_to(REPO)}")
    print("committed index: docs/validation/reproducibility-index.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

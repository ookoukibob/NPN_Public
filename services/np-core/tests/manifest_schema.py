"""Manifest schema validation without a new dependency.

`jsonschema` is not installed and adding it for one file is disproportionate. But the schema must actually be
enforced, or it is decoration. This module validates the specific structure the schema declares:

  * required keys present
  * no unknown keys
  * enum / const values
  * SHA-256 fields are 64 lowercase hex, or explicitly null where the schema allows it
  * conditional rules: a benchmark manifest carries a real dataset hash; a regression manifest that leaves
    dataset_sha256 null must set persisted_dataset=false and explain itself

It reads the schema file rather than duplicating the rules, so editing the schema changes behaviour.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "reproducibility-manifest.schema.json"
HEX64 = re.compile(r"^[a-f0-9]{64}$")


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _check_sha(value: Any, field: str, errors: list[str]) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not HEX64.match(value):
        errors.append(f"{field}: expected 64 lowercase hex chars, got {value!r}")


def _check_required(obj: dict, required: list[str], where: str, errors: list[str]) -> None:
    for key in required:
        if key not in obj:
            errors.append(f"{where}: missing required key {key!r}")


def _check_no_extra(obj: dict, allowed: set[str], where: str, errors: list[str]) -> None:
    extra = set(obj) - allowed
    if extra:
        errors.append(f"{where}: undeclared keys {sorted(extra)}")


def validate_manifest(m: dict) -> list[str]:
    """Return a list of violations; empty means valid."""
    schema = load_schema()
    errors: list[str] = []

    props = schema["properties"]
    _check_required(m, schema["required"], "manifest", errors)
    _check_no_extra(m, set(props), "manifest", errors)

    if m.get("manifest_version") != props["manifest_version"]["const"]:
        errors.append(f"manifest_version must be {props['manifest_version']['const']!r}")

    kind = m.get("kind")
    if kind not in props["kind"]["enum"]:
        errors.append(f"kind must be one of {props['kind']['enum']}, got {kind!r}")

    # git
    git = m.get("git", {})
    if isinstance(git, dict):
        _check_required(git, props["git"]["required"], "git", errors)
        commit = git.get("commit", "")
        if not (isinstance(commit, str) and re.match(r"^[a-f0-9]{40}$", commit)):
            errors.append(f"git.commit must be a full 40-char SHA, got {commit!r}")

    # dataset
    ds = m.get("dataset", {})
    if isinstance(ds, dict):
        _check_required(ds, ["persisted_dataset", "dataset_sha256"], "dataset", errors)
        _check_sha(ds.get("dataset_sha256"), "dataset.dataset_sha256", errors)
        if not isinstance(ds.get("persisted_dataset"), bool):
            errors.append("dataset.persisted_dataset must be a boolean")
        if ds.get("dataset_sha256") is None and ds.get("persisted_dataset") is True:
            errors.append("dataset: persisted_dataset=true requires a dataset_sha256")
        if ds.get("dataset_sha256") is None and not ds.get("dataset_note"):
            errors.append("dataset: a null dataset_sha256 requires a dataset_note explaining it")

    # sql
    sql = m.get("sql", {})
    if not isinstance(sql, dict) or not sql:
        errors.append("sql: at least one query must be recorded")
    else:
        for name, entry in sql.items():
            if isinstance(entry, dict):
                _check_required(entry, ["path", "exists", "sha256"], f"sql.{name}", errors)
                if not isinstance(entry.get("exists"), bool):
                    errors.append(f"sql.{name}.exists must be a boolean")
                if entry.get("exists") and not entry.get("sha256"):
                    errors.append(f"sql.{name}: exists=true requires a sha256")
                _check_sha(entry.get("sha256"), f"sql.{name}.sha256", errors)

    # artifact
    art = m.get("artifact")
    if art is not None:
        _check_required(art, props["artifact"]["required"], "artifact", errors)
        _check_sha(art.get("sha256"), "artifact.sha256", errors)
        if art.get("committed_to_git") is not False:
            errors.append("artifact.committed_to_git must be false: generated binaries are not committed")
        if not str(art.get("regenerate_with", "")).endswith(".py"):
            errors.append("artifact.regenerate_with must name a .py script")

    # environment
    env = m.get("environment", {})
    if isinstance(env, dict):
        _check_required(env, props["environment"]["required"], "environment", errors)
        _check_no_extra(env, set(props["environment"]["properties"]), "environment", errors)
        sv = env.get("schema_version")
        if not isinstance(sv, int) or sv < 1:
            errors.append(f"environment.schema_version must be a positive integer, got {sv!r}")

    # ---- conditional rules ----
    if kind == "frozen_benchmark":
        if not m.get("cohort"):
            errors.append("frozen_benchmark: cohort is required")
        if ds.get("persisted_dataset") is not True:
            errors.append("frozen_benchmark: persisted_dataset must be true")
        if not ds.get("dataset_sha256"):
            errors.append("frozen_benchmark: a real dataset_sha256 is required")

    if kind == "regression_model":
        for key in ("model_id", "target_id", "endpoint", "serving_split", "artifact"):
            if not m.get(key):
                errors.append(f"regression_model: {key} is required")
        for key in ("split_kind", "seed", "rows"):
            if key not in ds:
                errors.append(f"regression_model: dataset.{key} is required")

    return errors

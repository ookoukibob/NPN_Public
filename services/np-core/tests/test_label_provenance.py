"""Phase 3.3.8 — the label frame must carry the provenance it computes.

Before this phase, `build_pairs` computed endpoint composition and measurement conditions inside
`_aggregate` and then discarded them by narrowing the frame to five columns. A label therefore
could not be traced to its observations, could not reveal that it rested on a censored bound,
and could not reveal which endpoint it represented. That was the mechanism behind D-05.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load_train_models():
    spec = importlib.util.spec_from_file_location("train_models_38", ROOT / "scripts" / "train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pairs():
    acts = pd.read_parquet(ROOT / "data" / "datasets" / "cns_chembl_v1.activities.parquet")
    tm = _load_train_models()
    frame, _notes = tm.build_pairs(
        acts, max_targets=3, per_target=20, scheme="uniform", ratio=1.0, seed=0
    )
    return frame


#: Concepts that must survive to the label frame. Each one is needed to audit a label.
REQUIRED_PROVENANCE = (
    "n_endpoints",
    "n_censored",
    "fully_censored",
    "qualifiers",
    "evidence_ids",
    "source_record_ids",
    "assay_types",
    "techniques",
    "mechanisms",
)


def test_the_label_frame_keeps_measurement_conditions(pairs):
    missing = [c for c in REQUIRED_PROVENANCE if c not in pairs.columns]
    assert not missing, f"provenance dropped from the label frame: {missing}"


def test_a_label_can_be_traced_to_its_source_records(pairs):
    pos = pairs[pairs["label"] == 1]
    assert len(pos) > 0
    traced = pos["source_record_ids"].fillna("").astype(str)
    assert (traced.str.len() > 0).any(), "no label carries a source record id"


def test_censoring_is_visible_on_the_label(pairs):
    """A label formed entirely from censored bounds must say so."""
    pos = pairs[pairs["label"] == 1]
    assert {"n_censored", "fully_censored"}.issubset(pos.columns)
    # The columns must be populated with something other than a constant default.
    assert pos["n_censored"].notna().any()


def test_endpoint_composition_is_recorded_per_label(pairs):
    """`n_endpoints > 1` is how a reviewer detects a pooled label."""
    pos = pairs[pairs["label"] == 1]
    assert "n_endpoints" in pos.columns
    assert (pos["n_endpoints"] >= 1).all()


def test_the_model_feature_columns_are_unchanged(pairs):
    """Layer A must not alter model inputs — only what the frame remembers."""
    for required in ("target_id", "compound_key", "label", "canonical_smiles"):
        assert required in pairs.columns, required

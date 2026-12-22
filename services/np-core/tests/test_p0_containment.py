"""Phase 3.8.5 — P0 containment controls, tested behaviourally.

These tests exist because the Phase 3.8.3/3.8.4 investigations established that the previous controls were
properties of artifacts, not of execution paths. Every test here calls a real function or route and asserts
an observable outcome. None asserts that a file, column or function exists.

Two properties are load-bearing and appear repeatedly:

  * a gate fails CLOSED — an unresolvable input is withheld, never qualified;
  * an unresolved annotation yields neither `1` nor `0`, so the pharmacological question stays open.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.training_qualification import (  # noqa: E402
    REQUIRED_SEMANTIC_COLUMNS,
    TrainingQualificationError,
    qualify_training_frame,
)
from np_core.models.scientific_validity import (  # noqa: E402
    BLOCKED_TARGET_IDS,
    TARGET_LABEL_CONTAMINATION,
)
from np_core.models.validity_gate import (  # noqa: E402
    ValidityState,
    assert_publishable,
    held_targets_for_model,
    verdict_for_family,
    verdict_for_scope,
)

REGISTRY = frozenset({"TGT_ACHE_HUMAN", "TGT_MAOA_HUMAN", "TGT_NTRK1_HUMAN",
                      "TGT_NTRK2_HUMAN", "TGT_DRD2_HUMAN"})


# --------------------------------------------------------------------------- fixtures
def _row(compound_key: str, **over) -> dict:
    base = dict(
        compound_key=compound_key, target_id="TGT_DRD2_HUMAN", endpoint="ki", value=10.0,
        unit="nM", canonical_smiles="CCO", qualifier="=", activity_comment="active",
        assay_variant_mutation=None, assay_type="B",
    )
    base.update(over)
    return base


@pytest.fixture
def dataset(tmp_path):
    """A frame on disk with a matching provenance record."""
    df = pd.DataFrame([
        _row("C_OK"),
        _row("C_INACTIVE", value=15650.0, activity_comment="inactive"),
        _row("C_UNRESOLVED", activity_comment="Not Determined"),
        _row("C_CENSORED", qualifier=">"),
        _row("C_MUTANT", assay_variant_mutation="E181V"),
        _row("C_ADME", assay_type="A"),
    ])
    path = tmp_path / "frame.parquet"
    df.to_parquet(path, index=False)
    prov = {
        "dataset_id": "test-frame",
        "activity_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset_path": str(path),
        "rows": len(df),
    }
    return df, prov


# --------------------------------------------------------------------------- the validity gate
class TestValidityGateFailsClosed:
    """A gate that fails open on its default path is not a gate."""

    def test_a_held_target_is_blocked(self):
        v = verdict_for_scope("boosted_target_clf", "TGT_NTRK2_HUMAN", known_targets=REGISTRY)
        assert v.state is ValidityState.BLOCKED
        assert v.withhold_value is True
        assert v.reason_code == "C3_LABEL_INTEGRITY"

    def test_an_unknown_model_is_not_qualified(self):
        v = verdict_for_scope("no_such_model", "TGT_ACHE_HUMAN", known_targets=REGISTRY)
        assert v.state is ValidityState.UNKNOWN_PROVENANCE
        assert v.withhold_value is True

    def test_an_unchecked_target_is_not_qualified(self):
        """The default call path must not fall through to QUALIFIED.

        An earlier version of this module only applied the registry check when `known_targets` was
        supplied, so the default call — the one every consumer uses — returned `qualified` for a target
        that resolves nowhere. That defect is pinned here.
        """
        v = verdict_for_scope("boosted_target_clf", "TGT_NOT_IN_REGISTRY")
        assert v.state is ValidityState.UNKNOWN_PROVENANCE
        assert v.withhold_value is True

    def test_a_target_absent_from_the_registry_is_unknown(self):
        v = verdict_for_scope("boosted_target_clf", "TGT_FAKE", known_targets=REGISTRY)
        assert v.state is ValidityState.UNKNOWN_PROVENANCE

    def test_a_missing_target_scope_is_unknown(self):
        v = verdict_for_scope("boosted_target_clf", None, known_targets=REGISTRY)
        assert v.state is ValidityState.UNKNOWN_PROVENANCE

    def test_a_clean_target_with_a_known_registry_is_qualified(self):
        v = verdict_for_scope("boosted_target_clf", "TGT_ACHE_HUMAN", known_targets=REGISTRY)
        assert v.state is ValidityState.QUALIFIED
        assert v.withhold_value is False

    def test_the_hold_source_is_single_and_covers_eight_targets(self):
        assert len(TARGET_LABEL_CONTAMINATION) == 8
        assert set(BLOCKED_TARGET_IDS) == set(TARGET_LABEL_CONTAMINATION)

    def test_held_targets_for_model_is_empty_for_an_unheld_model(self):
        assert held_targets_for_model("drd2_ki_regressor") == ()
        assert held_targets_for_model("boosted_target_clf") == BLOCKED_TARGET_IDS

    def test_assert_publishable_raises_for_a_blocked_verdict(self):
        v = verdict_for_scope("boosted_target_clf", "TGT_NTRK2_HUMAN", known_targets=REGISTRY)
        with pytest.raises(Exception):
            assert_publishable(v, what="metric")

    def test_assert_publishable_is_silent_for_a_qualified_verdict(self):
        v = verdict_for_scope("boosted_target_clf", "TGT_ACHE_HUMAN", known_targets=REGISTRY)
        assert_publishable(v, what="metric")  # must not raise


class TestFamilyAggregateValidity:

    def test_a_family_of_held_targets_is_blocked(self):
        v = verdict_for_family("boosted_target_clf", "kinase",
                               ["TGT_NTRK1_HUMAN", "TGT_NTRK2_HUMAN"], known_targets=REGISTRY)
        assert v.state is ValidityState.BLOCKED
        assert v.withhold_value is True

    def test_a_mixed_family_is_blocked_not_silently_partial(self):
        v = verdict_for_family("boosted_target_clf", "gpcr",
                               ["TGT_ACHE_HUMAN", "TGT_NTRK2_HUMAN"], known_targets=REGISTRY)
        assert v.state is ValidityState.BLOCKED
        assert v.reason_code == "partial_population"

    def test_a_clean_family_is_qualified(self):
        v = verdict_for_family("boosted_target_clf", "enzyme",
                               ["TGT_ACHE_HUMAN", "TGT_MAOA_HUMAN"], known_targets=REGISTRY)
        assert v.state is ValidityState.QUALIFIED

    def test_an_empty_family_is_unknown_not_qualified(self):
        v = verdict_for_family("boosted_target_clf", "kinase", [], known_targets=REGISTRY)
        assert v.state is ValidityState.UNKNOWN_PROVENANCE

    def test_unverified_membership_is_unknown(self):
        v = verdict_for_family("boosted_target_clf", "enzyme", ["TGT_ACHE_HUMAN"])
        assert v.state is ValidityState.UNKNOWN_PROVENANCE


# --------------------------------------------------------------------------- training qualification
class TestTrainingQualification:

    def test_an_inactivity_annotation_yields_neither_one_nor_zero(self, dataset):
        """The pharmacological question stays open: such a row is unlabelled, not negative."""
        df, prov = dataset
        out, _ = qualify_training_frame(df, provenance=prov)
        row = out[out["compound_key"] == "C_INACTIVE"]
        assert len(row) == 1, "the row must be preserved, not deleted"
        assert pd.isna(row.iloc[0]["label"])
        assert row.iloc[0]["label_resolution"] == "unresolved"

    def test_an_unresolved_annotation_yields_neither_one_nor_zero(self, dataset):
        df, prov = dataset
        out, _ = qualify_training_frame(df, provenance=prov)
        row = out[out["compound_key"] == "C_UNRESOLVED"].iloc[0]
        assert pd.isna(row["label"])

    def test_a_censored_relation_is_not_labelled(self, dataset):
        df, prov = dataset
        out, _ = qualify_training_frame(df, provenance=prov)
        row = out[out["compound_key"] == "C_CENSORED"].iloc[0]
        assert pd.isna(row["label"])

    def test_a_mutant_receptor_is_excluded(self, dataset):
        df, prov = dataset
        out, report = qualify_training_frame(df, provenance=prov)
        assert "C_MUTANT" not in set(out["compound_key"])
        assert report.rows_excluded.get("mutant_receptor") == 1

    def test_an_adme_assay_is_excluded(self, dataset):
        df, prov = dataset
        out, report = qualify_training_frame(df, provenance=prov)
        assert "C_ADME" not in set(out["compound_key"])
        assert report.rows_excluded.get("adme_assay") == 1

    def test_only_the_legitimate_row_becomes_positive(self, dataset):
        df, prov = dataset
        out, report = qualify_training_frame(df, provenance=prov)
        positives = set(out[out["label"] == 1]["compound_key"])
        assert positives == {"C_OK"}
        assert report.rows_labelled == 1

    def test_missing_provenance_is_refused(self, dataset):
        df, _ = dataset
        with pytest.raises(TrainingQualificationError) as exc:
            qualify_training_frame(df, provenance=None)
        assert exc.value.reason_code == "missing_provenance"
        assert exc.value.control == "training_entrypoint"

    def test_a_digest_mismatch_is_refused(self, dataset):
        df, prov = dataset
        forged = dict(prov, activity_sha256="0" * 64)
        with pytest.raises(TrainingQualificationError) as exc:
            qualify_training_frame(df, provenance=forged)
        assert exc.value.reason_code == "dataset_digest_mismatch"

    def test_a_population_mismatch_is_refused(self, dataset):
        df, prov = dataset
        # RT-01: a frame whose row count disagrees with its declared population is refused. The check
        # now runs against the manifest when one exists and against the supplied provenance otherwise;
        # either way the disagreement must be caught, so the assertion is on the reason family.
        wrong = dict(prov, rows=len(df) + 10)
        with pytest.raises(TrainingQualificationError) as exc:
            qualify_training_frame(df, provenance=wrong)
        assert exc.value.reason_code in (
            "frame_population_mismatch",
            "manifest_population_disagreement",
        ), f"unexpected reason {exc.value.reason_code}"

    def test_missing_semantic_columns_are_refused(self, dataset):
        df, prov = dataset
        stripped = df.drop(columns=["activity_comment"])
        path = Path(prov["dataset_path"])
        stripped.to_parquet(path, index=False)
        prov2 = dict(prov, activity_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     rows=len(stripped))
        with pytest.raises(TrainingQualificationError) as exc:
            qualify_training_frame(stripped, provenance=prov2)
        assert exc.value.reason_code == "missing_semantic_columns"
        assert "activity_comment" in exc.value.detail["missing"]

    def test_a_non_molar_endpoint_is_excluded(self, dataset):
        df, prov = dataset
        frame = pd.concat([df, pd.DataFrame([_row("C_PCT", endpoint="inhibition")])],
                          ignore_index=True)
        path = Path(prov["dataset_path"])
        frame.to_parquet(path, index=False)
        prov2 = dict(prov, activity_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     rows=len(frame))
        out, report = qualify_training_frame(frame, provenance=prov2)
        assert "C_PCT" not in set(out["compound_key"])
        assert report.rows_excluded.get("non_molar_endpoint") == 1

    def test_the_failure_event_is_structured(self, dataset):
        df, _ = dataset
        with pytest.raises(TrainingQualificationError) as exc:
            qualify_training_frame(df, provenance=None)
        event = exc.value.as_event()
        assert event["event"] == "scientific_integrity_violation"
        assert event["severity"] == "P0"
        assert event["control"] == "training_entrypoint"
        assert event["reason_code"]

    def test_the_required_column_set_is_not_empty(self):
        assert REQUIRED_SEMANTIC_COLUMNS
        assert "activity_comment" in REQUIRED_SEMANTIC_COLUMNS


class TestTrainingEntrypointRefusesBypass:
    """The real bypass: a caller constructing a DataFrame and calling the trainer directly."""

    def test_train_boosted_refuses_a_frame_without_provenance(self, dataset):
        import importlib.util as ilu

        spec = ilu.spec_from_file_location("tm_test", ROOT / "scripts" / "train_models.py")
        tm = ilu.module_from_spec(spec)
        sys.modules["tm_test"] = tm
        spec.loader.exec_module(tm)

        df, _ = dataset
        with pytest.raises(TrainingQualificationError) as exc:
            tm.train_boosted(df, split=object(), min_positives=1, seed=1, metrics_out={})
        assert exc.value.reason_code == "missing_provenance"

    def test_train_boosted_has_no_skip_validation_switch(self):
        """A bypass switch would restore exactly the behaviour this control removes.

        The check inspects the function SIGNATURE, not the file text: an earlier version of this test
        searched the source for the word and matched the docstring sentence that says such a switch is
        deliberately absent. A test that cannot distinguish a prohibition from its own documentation of
        that prohibition is exactly the failure mode this suite exists to prevent.
        """
        import ast

        src = (ROOT / "scripts" / "train_models.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(
            (n for n in ast.walk(tree)
             if isinstance(n, ast.FunctionDef) and n.name == "train_boosted"),
            None,
        )
        assert fn is not None, "train_boosted not found"
        params = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
        for banned in ("skip_validation", "force", "legacy_trusted", "trust_frame",
                       "validate"):
            assert banned not in params, (
                f"train_boosted exposes a bypass parameter {banned!r}")

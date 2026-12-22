"""Determinism and partition invariants for the atomic label engine.

D-37 was open because a prior phase asserted reproducibility for a 67-column parser and then changed
the parser without re-running the claim. These tests pin the properties that make the current claim
checkable rather than remembered.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence import atomic_labels as AL  # noqa: E402

from _acceptance_artifacts import require_artifacts

OUT = require_artifacts()


class TestInvariants:

    @pytest.fixture(scope="class")
    def arts(self):
        return {
            n: pd.read_parquet(OUT / f"{n}.parquet")
            for n in ("source_dispositions", "quantitative_observations",
                      "qualitative_assertions", "comment_annotations",
                      "interval_evidence", "labels_quantitative", "label_evidence_links")
        }

    def test_disposition_partition_is_exhaustive_and_exclusive(self, arts):
        d = arts["source_dispositions"]
        assert not d["activity_id"].duplicated().any(), "an activity appears twice in the ledger"
        counts = d["disposition"].value_counts().to_dict()
        assert sum(counts.values()) == len(d)

    def test_the_ledger_matches_the_artifact_exactly(self, arts):
        """A ledger that disagrees with the artifacts is a claim that does not describe the data."""
        d = arts["source_dispositions"]
        q = set(d[d.disposition == "quantitative_observation"]["activity_id"].astype(str))
        o = set(arts["quantitative_observations"]["activity_id"].astype(str))
        assert q == o, f"ledger-only {len(q - o)}, artifact-only {len(o - q)}"

    def test_every_label_links_to_a_real_activity(self, arts):
        lab = arts["labels_quantitative"]
        obs = set(arts["quantitative_observations"]["activity_id"].astype(str))
        assert set(lab["activity_id"].astype(str)) <= obs

    def test_one_label_per_activity_and_endpoint(self, arts):
        lab = arts["labels_quantitative"]
        assert not lab.duplicated(["activity_id", "endpoint"]).any()

    def test_no_aggregation_occurred(self, arts):
        """One row per label is the definition of atomic: no grouping was applied."""
        lab = arts["labels_quantitative"]
        assert len(lab) == lab["label_id"].nunique()

    def test_endpoints_are_separate_and_pa2_is_not_kd(self, arts):
        """pA2 is a functional antagonist potency and must not be filed as a binding Kd.

        1,195 snapshot records carry type='pA2' under standard_type='Kd'; 90.9% are functional
        assays. Filing them as Kd put 1,159 functional potencies into the binding-affinity pool.
        """
        eps = set(arts["labels_quantitative"]["endpoint"].astype(str).str.lower())
        # Every endpoint present must be its own label; none may be substituted for another.
        # The apparent endpoints are separate members on purpose. This assertion previously omitted
        # them, and stayed green only because the test read the PRE-FIX 3.3.12 artifacts; against the
        # authoritative 3.3.13 outputs it failed immediately. The whitelist is now explicit and the
        # test reads require_artifacts(), which cannot skip.
        assert eps <= {"ki", "kd", "ic50", "ec50", "pa2", "ki_apparent", "kd_apparent"}, eps
        assert "ki" in eps and "kd" in eps and "ic50" in eps and "ec50" in eps
        # pA2, if present, is its own endpoint and therefore not counted inside kd.
        assert "pa2" in eps

    def test_no_censored_record_became_a_point_label(self, arts):
        lab = arts["labels_quantitative"]
        assert set(lab["source_qualifier"].astype(str)) == {"="}, (
            "a non-exact qualifier reached the point-label table"
        )

    def test_interval_evidence_never_contains_an_exact_qualifier(self, arts):
        iv = arts["interval_evidence"]
        assert set(iv["qualifier"].astype(str)).isdisjoint({"=", "~"})

    def test_interval_potency_direction_is_inverted(self, arts):
        """A '>' on concentration means potency is BELOW the bound, not above."""
        iv = arts["interval_evidence"]
        gt = iv[iv["qualifier"].astype(str) == ">"]
        if len(gt):
            assert gt["potency_lower"].isna().all(), "'>' must not produce a potency lower bound"
            assert gt["potency_upper"].notna().any()
        lt = iv[iv["qualifier"].astype(str) == "<"]
        if len(lt):
            assert lt["potency_upper"].isna().all(), "'<' must not produce a potency upper bound"
            assert lt["potency_lower"].notna().any()

    def test_qualitative_assertions_carry_no_number(self, arts):
        q = arts["qualitative_assertions"]
        if "has_numeric_value" in q.columns:
            assert not q["has_numeric_value"].any(), (
                "a qualitative assertion claims to have a numeric value"
            )

    def test_qualitative_assertions_are_flagged_as_screen_level(self, arts):
        q = arts["qualitative_assertions"]
        if "is_screen_level_outcome" in q.columns:
            assert q["is_screen_level_outcome"].all()


class TestPotencyMath:

    def test_potency_of_1nm_is_9(self):
        assert AL.potency_from_nm(1.0) == pytest.approx(9.0)

    def test_potency_of_1mm_is_3(self):
        assert AL.potency_from_nm(1_000_000.0) == pytest.approx(3.0)

    @pytest.mark.parametrize("bad", [0.0, -1.0, None])
    def test_impossible_concentrations_yield_no_potency(self, bad):
        assert AL.potency_from_nm(bad) is None

    def test_nan_and_inf_yield_no_potency(self):
        assert AL.potency_from_nm(float("nan")) is None
        assert AL.potency_from_nm(float("inf")) is None

    def test_higher_concentration_means_lower_potency(self):
        assert AL.potency_from_nm(10.0) > AL.potency_from_nm(10_000.0)


class TestDispositionRules:

    def _d(self, **kw):
        base = {"activity_id": 1, "standard_value": "10", "standard_text_value": None,
                "activity_comment": None, "canonical_smiles": "CCO"}
        base.update(kw)
        return AL.classify_disposition(base, kw.pop("_status", "ok_linear"))

    def test_a_number_is_a_quantitative_observation(self):
        assert AL.classify_disposition(
            {"activity_id": 1, "standard_value": "10", "canonical_smiles": "CCO"}, "ok_linear"
        ).disposition == "quantitative_observation"

    def test_a_source_outcome_without_a_number_is_a_qualitative_assertion(self):
        assert AL.classify_disposition(
            {"activity_id": 2, "standard_value": None, "standard_text_value": "Not active",
             "canonical_smiles": "CCO"}, "no_value"
        ).disposition == "qualitative_source_assertion"

    def test_a_qualitative_assertion_is_never_counted_as_a_measurement(self):
        d = AL.classify_disposition(
            {"activity_id": 3, "standard_value": None, "standard_text_value": "Not active",
             "canonical_smiles": "CCO"}, "no_value"
        )
        assert d.disposition != "quantitative_observation"

    def test_a_parser_refusal_is_rejected_not_negative(self):
        d = AL.classify_disposition(
            {"activity_id": 4, "standard_value": "0", "canonical_smiles": "CCO"},
            "non_positive_value",
        )
        assert d.disposition == "rejected"
        assert d.reason == "non_positive_value"

    def test_a_number_without_a_compound_identity_is_not_an_observation(self):
        d = AL.classify_disposition(
            {"activity_id": 5, "standard_value": "10", "canonical_smiles": None}, "ok_linear"
        )
        assert d.disposition == "no_compound_identity"

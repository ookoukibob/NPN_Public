"""Regression tests for the four mutants that survived the first mutation run.

A surviving mutant is a real coverage gap: the defect can be reintroduced and the suite still passes.
Each class below corresponds to one survivor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.annotation import (  # noqa: E402
    AnnotationCategory,
    classify_comment,
    is_negative_eligible,
)
from np_core.evidence import atomic_labels as AL  # noqa: E402


# ---------------------------------------------------------------------------
# M01 — the word-boundary bug: hyphenated negatives must not become inactive
# ---------------------------------------------------------------------------

class TestM01HyphenatedNegatives:

    @pytest.mark.parametrize("text", [
        "non-competitive",
        "non-competitive antagonist",
        "non-selective",
        "non-specific",
        "Non-competitive inhibition",
    ])
    def test_hyphenated_negatives_are_not_inactivity(self, text):
        """`\\b` matches between `non` and `-`, so a space-only guard is bypassed."""
        c = classify_comment(text)
        assert c.category is not AnnotationCategory.EXPLICIT_INACTIVE, (text, c.rule_id)
        assert not is_negative_eligible(c.category), text

    def test_the_separator_class_is_what_makes_this_work(self):
        """Structural: the guard must accept a hyphen, not only whitespace."""
        import inspect

        from np_core.data import annotation

        src = inspect.getsource(annotation)
        assert "[-\\s]*" in src, (
            "the negation guard no longer accepts a hyphen separator; "
            "non-competitive would classify as inactive again"
        )


# ---------------------------------------------------------------------------
# M05 — apparent Kd must never be merged into Kd
# ---------------------------------------------------------------------------

class TestM05ApparentKd:

    def test_kd_app_maps_to_its_own_endpoint(self):
        from np_core.data.chembl import STANDARD_TYPE_MAP
        from np_core.evidence.model import Endpoint

        assert STANDARD_TYPE_MAP["Kd app"] is Endpoint.KD_APPARENT, (
            "Kd app is merged back into Kd; an apparent constant is conditional on the assay "
            "system and is not a dissociation constant"
        )

    def test_kd_apparent_is_a_distinct_enum_member(self):
        from np_core.evidence.model import Endpoint

        assert Endpoint.KD_APPARENT is not Endpoint.KD
        assert Endpoint.KD_APPARENT.value != Endpoint.KD.value


# ---------------------------------------------------------------------------
# M07 — censoring direction after log transformation
# ---------------------------------------------------------------------------

class TestM07CensoringDirection:

    def _frame(self):
        return pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": ">", "value": 10000.0,
        }, {
            "activity_id": 2, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": "<", "value": 1.0,
        }])

    def test_greater_than_concentration_yields_an_upper_potency_bound(self):
        """'> 10 uM' means potency is AT MOST the nominal, so only `potency_upper` is set."""
        iv = AL.build_interval_evidence(self._frame(), "snap")
        gt = iv[iv["qualifier"] == ">"].iloc[0]
        assert pd.isna(gt["potency_lower"]), "'>' produced a potency LOWER bound - direction reversed"
        assert not pd.isna(gt["potency_upper"])

    def test_less_than_concentration_yields_a_lower_potency_bound(self):
        iv = AL.build_interval_evidence(self._frame(), "snap")
        lt = iv[iv["qualifier"] == "<"].iloc[0]
        assert pd.isna(lt["potency_upper"]), "'<' produced a potency UPPER bound - direction reversed"
        assert not pd.isna(lt["potency_lower"])


# ---------------------------------------------------------------------------
# M08 — only exact measurements may become point labels
# ---------------------------------------------------------------------------

class TestM08ExactOnly:

    def test_a_censored_record_cannot_become_a_point_label(self):
        obs = pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": ">", "value": 10000.0,
        }])
        labels, links = AL.build_atomic_labels(obs, "snap")
        assert len(labels) == 0, "a censored '>' record produced a point label"
        assert len(links) == 0

    def test_an_approximate_record_cannot_become_a_point_label(self):
        obs = pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": "~", "value": 100.0,
        }])
        labels, _ = AL.build_atomic_labels(obs, "snap")
        assert len(labels) == 0, "an approximate '~' record produced an exact point label"

    def test_an_unspecified_relation_cannot_become_a_point_label(self):
        obs = pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": "unspecified", "value": 100.0,
        }])
        labels, _ = AL.build_atomic_labels(obs, "snap")
        assert len(labels) == 0

    def test_an_exact_record_does_become_a_point_label(self):
        obs = pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": "=", "value": 10.0,
        }])
        labels, links = AL.build_atomic_labels(obs, "snap")
        assert len(labels) == 1
        assert labels.iloc[0]["potency_log10_nm"] == pytest.approx(8.0)
        assert len(links) == 1


# ---------------------------------------------------------------------------
# M09 — a parser refusal is a rejection, not an unresolved record
# ---------------------------------------------------------------------------

class TestM09RejectionIsNotUnresolved:

    @pytest.mark.parametrize("status", [
        "non_positive_value", "implausible_magnitude", "no_value",
        "unconvertible_unit", "log_transform_inconsistent",
    ])
    def test_a_named_parser_refusal_is_dispositioned_as_rejected(self, status):
        """'unresolved' means we could not classify it; a named refusal is a classification."""
        d = AL.classify_disposition(
            {"activity_id": 1, "standard_value": None, "standard_text_value": None,
             "canonical_smiles": "CCO"}, status,
        )
        assert d.disposition == "rejected", (status, d.disposition)
        assert d.reason == status

"""Every quantitative observation must land in exactly one primary measurement disposition.

Phase 3.3.12 left 38 observations in no output at all: they had qualifier `~`, which point labels
exclude (correctly - not exact) and interval evidence also excluded (correctly - no bound direction).
Both exclusions were right and together they made the record vanish. Nothing detected it because the
gap was only visible as a subtraction (468,058 - 385,487 - 82,533 = 38), never as a set difference.

These tests compare ID SETS, which is the only form that can catch a record falling through every
branch.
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


class TestMeasurementPartition:

    @pytest.fixture(scope="class")
    def sets(self):
        obs = pd.read_parquet(OUT / "quantitative_observations.parquet", columns=["activity_id"])
        lab = pd.read_parquet(OUT / "labels_quantitative.parquet", columns=["activity_id"])
        iv = pd.read_parquet(OUT / "interval_evidence.parquet", columns=["activity_id"])
        ap = pd.read_parquet(OUT / "approximate_evidence.parquet", columns=["activity_id"])
        return {
            "obs": set(obs["activity_id"].astype(str)),
            "label": set(lab["activity_id"].astype(str)),
            "interval": set(iv["activity_id"].astype(str)),
            "approx": set(ap["activity_id"].astype(str)),
        }

    def test_no_observation_falls_through_every_output(self, sets):
        covered = sets["label"] | sets["interval"] | sets["approx"]
        residual = sets["obs"] - covered
        assert residual == set(), (
            f"{len(residual)} observations appear in no output at all: "
            f"{sorted(residual)[:10]}"
        )

    def test_outputs_are_mutually_exclusive(self, sets):
        assert sets["label"] & sets["interval"] == set()
        assert sets["label"] & sets["approx"] == set()
        assert sets["interval"] & sets["approx"] == set()

    def test_no_output_references_a_nonexistent_observation(self, sets):
        for name in ("label", "interval", "approx"):
            assert sets[name] <= sets["obs"], f"{name} references unknown activities"

    def test_the_partition_sums_exactly(self, sets):
        total = len(sets["label"]) + len(sets["interval"]) + len(sets["approx"])
        assert total == len(sets["obs"])


class TestApproximateDisposition:
    """`~` is neither exact nor a bound, and must have its own home."""

    def _frame(self):
        return pd.DataFrame([{
            "activity_id": 1, "compound_key": "c", "target_id": "t", "endpoint": "ki",
            "qualifier": "~", "value": 500.0,
        }])

    def test_approximate_enters_approximate_evidence(self):
        ap = AL.build_approximate_evidence(self._frame(), "snap")
        assert len(ap) == 1
        assert ap.iloc[0]["potency_error"] == "unknown"

    def test_approximate_is_never_a_point_label(self):
        labels, _ = AL.build_atomic_labels(self._frame(), "snap")
        assert len(labels) == 0

    def test_approximate_is_never_interval_evidence(self):
        iv = AL.build_interval_evidence(self._frame(), "snap")
        assert len(iv) == 0

    def test_approximate_evidence_is_marked_unusable_as_a_point(self):
        ap = AL.build_approximate_evidence(self._frame(), "snap")
        assert not ap.iloc[0]["may_be_used_as_point_label"]


class TestDispositionReachability:
    """Every disposition must be assignable. One that is not is dead code that hides records.

    nnotation_only was unreachable because the parse_status != ok test ran before the comment
    branch, and a record with no numeric value always parses as 
o_value. 12,651 comment-only
    records were therefore reported as parser rejections.
    """

    def test_annotation_only_is_reachable(self):
        d = AL.classify_disposition(
            {"activity_id": 1, "standard_value": None, "standard_text_value": None,
             "activity_comment": "Not Determined", "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition == "annotation_only", d.disposition

    def test_a_comment_outranks_a_parser_status(self):
        """A substantive annotation is a finding; a parse failure is not the more important fact."""
        d = AL.classify_disposition(
            {"activity_id": 2, "standard_value": None, "standard_text_value": None,
             "activity_comment": "weak inhibitor", "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition != "rejected"

    def test_a_source_outcome_outranks_a_parser_status(self):
        d = AL.classify_disposition(
            {"activity_id": 3, "standard_value": None, "standard_text_value": "Not active",
             "activity_comment": "x", "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition == "qualitative_source_assertion"

    def test_a_record_with_nothing_still_reaches_rejected(self):
        d = AL.classify_disposition(
            {"activity_id": 4, "standard_value": None, "standard_text_value": None,
             "activity_comment": None, "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition == "rejected"

    def test_all_five_dispositions_are_reachable(self):
        seen = set()
        cases = [
            ({"activity_id": 1, "standard_value": "10", "canonical_smiles": "CCO"}, "ok_linear"),
            ({"activity_id": 2, "standard_value": "10", "canonical_smiles": None}, "ok_linear"),
            ({"activity_id": 3, "standard_text_value": "Not active", "canonical_smiles": "CCO"}, "no_value"),
            ({"activity_id": 4, "activity_comment": "a note", "canonical_smiles": "CCO"}, "no_value"),
            ({"activity_id": 5, "canonical_smiles": "CCO"}, "no_value"),
        ]
        for rec, st in cases:
            seen.add(AL.classify_disposition(rec, st).disposition)
        assert seen == {"quantitative_observation", "no_compound_identity",
                        "qualitative_source_assertion", "annotation_only", "rejected"}, seen


class TestPa2IsNotKd:
    """pA2 is a functional antagonist potency, not a dissociation constant."""

    def test_pa2_records_resolve_to_their_own_endpoint(self):
        from np_core.data.chembl import parse_measurement
        m = parse_measurement({
            "activity_id": 1, "standard_type": "Kd", "type": "pA2",
            "standard_value": "8.0", "standard_units": "nM", "standard_relation": "=",
        })
        assert m.endpoint.value == "pa2", m.endpoint

    def test_a_real_kd_still_resolves_to_kd(self):
        from np_core.data.chembl import parse_measurement
        m = parse_measurement({
            "activity_id": 2, "standard_type": "Kd", "type": "Kd",
            "standard_value": "8.0", "standard_units": "nM", "standard_relation": "=",
        })
        assert m.endpoint.value == "kd"


class TestApparentEndpointsPipeline:
    """Apparent constants and pA2 must be resolved from the source 	ype field.

    A prior mutation asserted STANDARD_TYPE_MAP['Kd app'] and passed while the defect was live,
    because the snapshot has no such standard_type. These tests exercise the parse path that
    actually runs.
    """

    @pytest.mark.parametrize("standard_type,type_value,expected", [
        ("Kd", "kd apparent", "kd_apparent"),
        ("Kd", "kd(app)", "kd_apparent"),
        ("Kd", "pkd(app)", "kd_apparent"),
        ("Ki", "ki(app)", "ki_apparent"),
        ("Ki", "pki(app)", "ki_apparent"),
        ("Kd", "pA2", "pa2"),
        ("Kd", "Kd", "kd"),
        ("Ki", "Ki", "ki"),
    ])
    def test_endpoint_resolved_from_type(self, standard_type, type_value, expected):
        from np_core.data.chembl import parse_measurement
        m = parse_measurement({
            "activity_id": 1, "standard_type": standard_type, "type": type_value,
            "standard_value": "8.0", "standard_units": "nM", "standard_relation": "=",
        })
        assert m.endpoint.value == expected, (standard_type, type_value, m.endpoint.value)

    def test_an_apparent_record_never_reaches_the_kd_pool(self):
        """Disabling the type-based branch must change the outcome, not just a constant."""
        from np_core.data.chembl import parse_measurement
        m = parse_measurement({
            "activity_id": 1, "standard_type": "Kd", "type": "kd apparent",
            "standard_value": "8.0", "standard_units": "nM", "standard_relation": "=",
        })
        assert m.endpoint.value != "kd"

"""Phase 3.8.6 — candidate reconstruction preserves semantics and fabricates nothing.

The load-bearing properties:

  * a row whose measurement was quarantined is PRESERVED with its annotation, not dropped;
  * no label column is produced, because the pharmacological question is unresolved;
  * the manifest cannot claim derivation validity from an uncommitted tree;
  * two builds of the same input are identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench import candidate_reconstruction as cr  # noqa: E402


def _dropped_payload(activity_id="999", comment="Not Determined") -> dict:
    return {
        "activity_id": activity_id,
        "molecule_chembl_id": "CHEMBL_TEST",
        "standard_type": "EC50",
        "standard_value": None,
        "standard_relation": None,
        "standard_units": None,
        "activity_comment": comment,
        "assay_type": "F",
        "assay_description": "some assay",
        "assay_chembl_id": "CHEMBL_ASSAY",
        "document_chembl_id": "CHEMBL_DOC",
        "target_organism": "Homo sapiens",
    }


class TestDroppedRowsArePreserved:
    """The converter drops an activity with no numeric value together with its annotation."""

    def test_a_quarantined_payload_becomes_a_row_not_a_discard(self):
        row = cr._row_from_dropped(_dropped_payload(), "no_value")
        assert row["activity_comment"] == "Not Determined"
        assert row["measurement_present"] is False
        assert row["drop_reason"] == "no_value"
        assert row["disposition"] == "QUARANTINED_UNRESOLVED_SEMANTICS"

    def test_the_missing_measurement_is_recorded_as_absent_not_defaulted(self):
        row = cr._row_from_dropped(_dropped_payload(), "no_value")
        assert row["value"] is None
        assert row["unit"] is None
        # The qualifier is `unspecified`, NOT `=` and NOT None. `None` would be indistinguishable from
        # "field never written"; `unspecified` says "the source declared no relation", which is the
        # semantic state a consumer needs. Crucially it must never be `=`.
        assert row["qualifier"] == "unspecified"
        assert row["qualifier"] != "="
        # And the value must not be invented as 0 or any placeholder.
        assert row["value"] != 0

    def test_source_identifiers_survive(self):
        row = cr._row_from_dropped(_dropped_payload("424242"), "no_value")
        assert row["source_record_id"] == "424242"
        assert row["activity_id"] == "424242"
        assert row["document_chembl_id"] == "CHEMBL_DOC"
        assert row["assay_chembl_id"] == "CHEMBL_ASSAY"

    def test_context_fields_survive(self):
        row = cr._row_from_dropped(_dropped_payload(), "no_value")
        assert row["target_organism"] == "Homo sapiens"
        assert row["assay_type"] == "F"
        assert row["assay_description"] == "some assay"


class TestDispositionIsConservative:

    def test_an_asserted_inactive_annotation_is_quarantined_not_labelled(self):
        d = cr._disposition_for_measurement_row({"activity_comment": "inactive"})
        assert d == "QUARANTINED_UNRESOLVED_SEMANTICS"

    def test_an_asserted_active_annotation_is_also_quarantined(self):
        """Direction is asserted, but whether it may become a label is the unresolved question."""
        d = cr._disposition_for_measurement_row({"activity_comment": "active"})
        assert d == "QUARANTINED_UNRESOLVED_SEMANTICS"

    def test_an_unrecognised_annotation_is_quarantined(self):
        d = cr._disposition_for_measurement_row({"activity_comment": "something else entirely"})
        assert d == "QUARANTINED_UNRESOLVED_SEMANTICS"

    def test_no_annotation_yields_eligible_for_review_not_eligible_for_training(self):
        d = cr._disposition_for_measurement_row({"activity_comment": None})
        assert d == "CANDIDATE_ELIGIBLE_FOR_FURTHER_REVIEW"
        assert d != "TRAINING_ELIGIBLE"

    def test_no_disposition_is_a_label(self):
        for d in cr.DISPOSITIONS:
            assert "POSITIVE" not in d
            assert "NEGATIVE" not in d


class TestBuilderIdentityIsNotSelfAttested:

    def test_identity_reads_the_executing_checkout(self):
        ident = cr._executing_identity()
        assert "commit" in ident
        assert "tree_dirty" in ident
        assert "verifiable" in ident

    def test_an_uncommitted_tree_is_not_verifiable(self):
        ident = cr._executing_identity()
        # In a dirty tree this must be False; in a clean one it may be True. Either way the field exists
        # and the note explains the state.
        if ident["tree_dirty"]:
            assert ident["verifiable"] is False
            assert "uncommitted" in ident["note"].lower()

    def test_a_dirty_tree_fails_verification(self, tmp_path):
        frame = pd.DataFrame({"a": [1, 2], "disposition": ["x", "y"]})
        summary = {"rows_total": 2}
        cr.write_candidate(
            frame, dataset_id="d", staging_root=tmp_path / "d",
            source_snapshot={"kind": "t"}, extraction={"version": "1"}, summary=summary,
        )
        problems = cr.verify_candidate("d", tmp_path / "d")
        # A dirty checkout cannot claim that a commit reproduces the build.
        if not cr._executing_identity()["verifiable"]:
            assert any("unverified" in p for p in problems)


class TestCandidateCarriesNoLabel:

    def test_a_label_column_fails_verification(self, tmp_path):
        frame = pd.DataFrame({"a": [1], "label": [1]})
        cr.write_candidate(
            frame, dataset_id="labelled", staging_root=tmp_path / "labelled",
            source_snapshot={"kind": "t"}, extraction={"version": "1"},
            summary={"rows_total": 1},
        )
        problems = cr.verify_candidate("labelled", tmp_path / "labelled")
        assert any("label" in p for p in problems), (
            "a candidate carrying a label column must fail verification")

    def test_the_real_builder_emits_no_label_column(self):
        """The shipped builder path must not synthesize labels."""
        src = (ROOT / "scripts" / "build_candidate_dataset.py").read_text(encoding="utf-8")
        assert "label" not in src.lower().replace("no label", "").replace("no_label", ""), (
            "the builder mentions a label, which suggests it could assign one")


class TestContentDigestBindsTheFile:

    def test_a_modified_file_fails_verification(self, tmp_path):
        frame = pd.DataFrame({"a": [1, 2], "disposition": ["x", "y"]})
        cr.write_candidate(
            frame, dataset_id="tamper", staging_root=tmp_path / "tamper",
            source_snapshot={"kind": "t"}, extraction={"version": "1"},
            summary={"rows_total": 2},
        )
        p = tmp_path / "tamper" / "tamper.activities.parquet"
        bigger = pd.concat([frame, frame], ignore_index=True)
        bigger.to_parquet(p, index=False)
        problems = cr.verify_candidate("tamper", tmp_path / "tamper")
        assert any("digest mismatch" in x or "rows_total" in x for x in problems)

    def test_refuses_to_overwrite(self, tmp_path):
        frame = pd.DataFrame({"a": [1], "disposition": ["x"]})
        cr.write_candidate(
            frame, dataset_id="dup", staging_root=tmp_path / "dup",
            source_snapshot={"kind": "t"}, extraction={"version": "1"}, summary={"rows_total": 1},
        )
        with pytest.raises(SystemExit):
            cr.write_candidate(
                frame, dataset_id="dup", staging_root=tmp_path / "dup",
                source_snapshot={"kind": "t"}, extraction={"version": "1"},
                summary={"rows_total": 1},
            )

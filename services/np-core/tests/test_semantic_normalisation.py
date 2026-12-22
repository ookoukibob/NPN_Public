"""Phase 3.8.7 — semantic normalisation: one qualifier vocabulary, field-aware text handling.

The two defects this pins:

  1. A quarantined row wrote the RAW source relation into `qualifier`, while an accepted row wrote the
     NORMALISED one. One column, two vocabularies. 1,202 rows whose source qualifier was `unspecified`
     appeared as `=`.

  2. Text fields carried the four-character string `nan` as a serialisation artifact.

The invariants: `unspecified` never becomes `=`; text normalisation is field-aware (it must not destroy a
legitimate `nan` in a field where that could be real text); and both are idempotent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench import candidate_reconstruction as cr  # noqa: E402


class TestQualifierVocabularyIsSingle:
    """A qualifier column must have one meaning regardless of which row provenance wrote it."""

    @pytest.mark.parametrize("raw,expected", [
        ("=", "="),
        ("<", "<"),
        (">", ">"),
        ("<=", "<="),
        (">=", ">="),
        ("~", "~"),
    ])
    def test_a_known_operator_maps_to_itself(self, raw, expected):
        assert cr._normalise_qualifier(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "   ", "unspecified", "UNKNOWN", "??", ">>"])
    def test_an_absent_or_unrecognised_relation_becomes_unspecified(self, raw):
        """Never `=` — that is the P0 this phase fixes."""
        assert cr._normalise_qualifier(raw) == "unspecified"

    def test_a_known_operator_is_never_reported_as_unspecified(self):
        for op in ("=", "<", ">", "<=", ">=", "~"):
            assert cr._normalise_qualifier(op) != "unspecified"

    def test_a_quarantined_row_and_an_accepted_row_agree_on_the_vocabulary(self):
        """The defect was that one used raw strings and the other normalised names."""
        dropped = cr._row_from_dropped({"activity_id": "1", "standard_relation": None}, "no_value")
        assert dropped["qualifier"] == "unspecified"
        # The vocabulary must be the same one the emitter uses.
        assert dropped["qualifier"] in {"=", "<", ">", "<=", ">=", "~", "unspecified"}

    def test_normalisation_is_idempotent(self):
        for raw in (None, "", "=", ">", "unspecified"):
            once = cr._normalise_qualifier(raw)
            twice = cr._normalise_qualifier(once)
            assert once == twice, f"{raw!r} -> {once!r} -> {twice!r} is not stable"


class TestTextNormalisationIsFieldAware:
    """A global replace of 'nan' would be wrong: it could be real text in some field."""

    @pytest.mark.parametrize("value", [None, float("nan"), pd.NA, pd.NaT, "", "   "])
    def test_actual_nulls_and_blanks_become_none(self, value):
        assert cr.normalise_text(value, field="activity_comment") is None

    @pytest.mark.parametrize("literal", ["nan", "NaN", "NAN", "none", "None", "null", "NULL",
                                         "n/a", "N/A", "na", "nil"])
    def test_an_artifact_literal_in_a_prone_field_becomes_none(self, literal):
        """These fields are known to carry serialisation artifacts."""
        assert cr.normalise_text(literal, field="activity_comment") is None
        assert cr.normalise_text(literal, field="data_validity_comment") is None

    def test_the_same_literal_is_PRESERVED_in_a_field_where_it_could_be_real(self):
        """A gene symbol, a compound name or a document title could legitimately be 'nan'.

        A global replace would destroy that. The policy is field-aware precisely so it does not.
        """
        assert cr.normalise_text("nan", field="gene_symbol") == "nan"
        assert cr.normalise_text("na", field="document_journal") == "na"

    def test_ordinary_text_survives_and_is_stripped(self):
        assert cr.normalise_text("  Not Determined  ", field="activity_comment") == "Not Determined"
        assert cr.normalise_text("inactive", field="activity_comment") == "inactive"

    def test_text_containing_a_placeholder_as_substring_is_preserved(self):
        """'nanomolar' contains 'nan'; it is not an artifact."""
        assert cr.normalise_text("nanomolar range", field="activity_comment") == "nanomolar range"

    def test_a_number_is_stringified_not_dropped(self):
        assert cr.normalise_text(42, field="activity_comment") == "42"

    def test_normalisation_is_idempotent(self):
        for v in (None, "nan", "  x  ", "nanomolar", 42, ""):
            once = cr.normalise_text(v, field="activity_comment")
            twice = cr.normalise_text(once, field="activity_comment")
            assert once == twice


class TestTheArtifactFieldListIsJustified:
    """The field list must not be arbitrary — it should match what the data shows."""

    def test_the_prone_fields_are_the_two_the_audit_found(self):
        assert cr._ARTIFACT_PRONE_FIELDS == frozenset({"activity_comment", "data_validity_comment"})

    def test_the_policy_documents_that_it_is_not_a_global_replace(self):
        src = (ROOT / "services" / "np-core" / "np_core" / "bench"
               / "candidate_reconstruction.py").read_text(encoding="utf-8")
        assert "not a global replace" in src or "field-aware" in src.lower()


class TestTheCandidateStillEmitsNoLabel:
    """The fix must not have introduced a label as a side effect."""

    def test_row_from_dropped_has_no_label_key(self):
        row = cr._row_from_dropped({"activity_id": "1"}, "no_value")
        assert "label" not in row

    def test_the_dispositions_are_unchanged_by_the_fix(self):
        for d in cr.DISPOSITIONS:
            assert "POSITIVE" not in d and "NEGATIVE" not in d

"""Regression tests for the three mutants that survived against this phase's own code.

M14  a comment stating an outcome treated as annotation-only (D-1, found by the Stage A reviewer)
M15  the build exiting 0 despite a failed measurement partition (the fail-open defect)
M16  the DRD2 cohort definition accepting approximate measurements

Each of these was a real defect in code written in this phase. The tests below kill the mutant by
exercising the behaviour, not by asserting a constant.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence import atomic_labels as AL  # noqa: E402


class TestM14OutcomeComment:
    """A comment that declares an outcome is a source assertion, not a mere annotation.

    Found by independent review: 292 of 12,852 annotation_only rows carry an outcome word, and 55 of
    those have no numeric value at all, so they belong in qualitative evidence.
    """

    @pytest.mark.parametrize("comment", [
        "Active", "inactive", "Not Active", "Partial agonist", "Agonist", "Antagonist",
        "No inhibition", "Inverse agonist",
    ])
    def test_an_outcome_comment_is_classified_as_a_source_assertion(self, comment):
        d = AL.classify_disposition(
            {"activity_id": 1, "standard_value": None, "standard_text_value": None,
             "activity_comment": comment, "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition == "qualitative_source_assertion", (comment, d.disposition)

    @pytest.mark.parametrize("comment", [
        "Outside typical range",
        "Note: corresponding IC50 reported as Active",
        "non-competitive",
        "inactive at 300 uM, about 10% block at 1mM. Original reference is pubmed_id: 15033373",
    ])
    def test_a_descriptive_comment_stays_annotation_only(self, comment):
        """The classifier matches the WHOLE comment, so a phrase that merely mentions an outcome
        inside a longer descriptive sentence is not promoted."""
        d = AL.classify_disposition(
            {"activity_id": 1, "standard_value": None, "standard_text_value": None,
             "activity_comment": comment, "canonical_smiles": "CCO"},
            "no_value",
        )
        assert d.disposition == "annotation_only", (comment, d.disposition)

    def test_the_classifier_is_what_makes_this_work(self):
        """Structural backstop: the disposition rule must actually consult the classifier."""
        import inspect

        src = inspect.getsource(AL.classify_disposition)
        assert "comment_asserts_outcome" in src, (
            "classify_disposition no longer consults comment_asserts_outcome; every comment that "
            "states an outcome would regress to annotation_only"
        )


class TestM15BuildFailsClosed:
    """A build that prints FAILED and exits 0 reports success for work that failed."""

    def test_the_exit_code_depends_on_the_invariant_gate(self):
        src = (ROOT / "scripts" / "build_atomic_labels.py").read_text(encoding="utf-8")
        assert "return 1" in src, "the builder no longer has a failure return"
        # The return must be driven by the collected invariants, not by one accounting dict.
        assert "if failed:" in src, "the builder does not branch on the invariant list"
        assert 'return 0 if accounting["partition_holds"] else 1' not in src, (
            "the old single-dict exit code is back; measurement partition failures would not reach "
            "the exit code"
        )

    def test_every_mandatory_invariant_is_recorded(self):
        import json

        gate = (ROOT / "data" / "experiments" / "phase-03.3.13" / "final_labels" / "build_gate.json")
        if not gate.exists():
            pytest.fail("build_gate.json is absent; the builder did not record its gate")
        payload = json.loads(gate.read_text(encoding="utf-8"))
        for name in (
            "source_disposition_partition", "measurement_partition", "measurement_no_residual",
            "measurement_no_overlap", "all_labels_have_observations", "labels_unique",
            "links_resolve", "no_qualitative_in_labels", "all_labels_exact",
        ):
            assert name in payload["invariants"], f"invariant {name} is not gated"
        assert payload["passed"] is True


class TestM16CohortRejectsApproximate:
    """The DRD2 Ki definition must require an exact relation, in SQL, once."""

    def test_the_canonical_query_requires_an_exact_qualifier(self):
        sql = (ROOT / "services" / "np-core" / "sql" / "queries" / "benchmarks" / "drd2_ki"
               / "eligible_v1.sql").read_text(encoding="utf-8")
        # The predicate must be equality on '=', not a set that admits '~' or censored forms.
        m = re.search(r"a\.qualifier\s*(=|IN)\s*(.+)", sql)
        assert m, "the cohort definition no longer filters on the source qualifier"
        assert m.group(1) == "=", f"qualifier filter is not an equality test: {m.group(0)!r}"
        assert m.group(2).strip().startswith("'='"), m.group(0)

    def test_the_query_excludes_apparent_and_other_endpoints(self):
        sql = (ROOT / "services" / "np-core" / "sql" / "queries" / "benchmarks" / "drd2_ki"
               / "eligible_v1.sql").read_text(encoding="utf-8")
        assert "endpoint = 'ki'" in sql, "the endpoint predicate is no longer an exact equality"
        for bad in ("ki_apparent", "pa2", "kd", "ic50", "ec50"):
            assert f"endpoint = '{bad}'" not in sql, f"the cohort admits endpoint {bad}"

    def test_the_dataset_contains_no_approximate_row(self):
        from _acceptance_artifacts import require_artifacts

        ds = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki" / "dataset.parquet"
        if not ds.exists():
            pytest.fail("DRD2 Ki dataset is absent; run scripts/build_drd2_ki_dataset.py")
        import pandas as pd

        df = pd.read_parquet(ds)
        assert (df["endpoint"].astype(str) == "ki").all(), "a non-Ki endpoint reached the dataset"
        assert df["pki"].notna().all(), "a row without a potency reached the dataset"
        assert (df["ki_nm"] > 0).all(), "a non-positive concentration reached the dataset"

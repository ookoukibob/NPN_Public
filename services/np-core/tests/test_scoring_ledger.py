"""Explicit failure accounting.

Phase 2.1 finding A6. The evaluation scored rows with a bare `except Exception: append(NaN)`,
so an inference error, an unparseable structure, an unsupported target and a deliberate
abstention all became the same `NaN` and were reported as one "coverage" number.

A failed prediction must never quietly become an ordinary missing score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.bench.scoring_ledger import (
    Outcome,
    ScoringLedger,
    score_rows,
)


class _Card:
    model_id = "fake_model"
    version = "0.0.1"


class _Pred:
    def __init__(self, score, *, available=True, notes=None, in_domain=None):
        self.score = score
        self.available = available
        self.notes = notes
        self.in_domain = in_domain
        self.score_kind = "probability"
        self.domain_detail = {}


class FakeModel:
    """Adapter whose behaviour per SMILES is scripted by the test."""

    card = _Card()

    def __init__(self, behaviour, supported=None):
        self.behaviour = behaviour
        self._supported = supported

    def is_available(self):
        return True, ""

    def supported_targets(self):
        return list(self._supported or [])

    def predict(self, smiles, target_ids):
        action = self.behaviour.get(smiles)
        if action is None:
            return [_Pred(0.5)]
        if isinstance(action, Exception):
            raise action
        if action == "empty":
            return []
        if action == "abstain":
            return [_Pred(None, available=False, notes="no score exists")]
        if action == "none_score":
            return [_Pred(None, available=True)]
        if action == "nan":
            return [_Pred(float("nan"))]
        return [_Pred(action)]


def frame(smiles_list, target="T1"):
    return pd.DataFrame(
        {"canonical_smiles": smiles_list, "target_id": [target] * len(smiles_list)}
    )


# ---------------------------------------------------------------------------
# 1. Every outcome is distinguishable
# ---------------------------------------------------------------------------


def test_scored_rows_are_counted_as_scored():
    f = frame(["CCO", "CCC"])
    model = FakeModel({})
    ledger = score_rows(model, f)
    assert ledger.counts()[Outcome.SCORED.value] == 2
    assert np.allclose(ledger.scores(2), [0.5, 0.5])


def test_unsupported_target_is_not_an_error():
    f = frame(["CCO"])
    model = FakeModel({}, supported={"T_OTHER"})
    ledger = score_rows(model, f, supported_targets={"T_OTHER"})
    counts = ledger.counts()
    assert counts[Outcome.UNSUPPORTED_TARGET.value] == 1
    assert counts[Outcome.INFERENCE_ERROR.value] == 0
    summary = ledger.summary(1)
    assert summary["n_failures"] == 0
    assert summary["n_legitimate_abstentions"] == 1


def test_inference_error_is_counted_as_a_failure_not_a_missing_score():
    """The defect this module exists for: an exception must not become ordinary NaN."""
    f = frame(["BOOM"])
    model = FakeModel({"BOOM": RuntimeError("model exploded")})
    ledger = score_rows(model, f)
    counts = ledger.counts()
    assert counts[Outcome.INFERENCE_ERROR.value] == 1
    summary = ledger.summary(1)
    assert summary["n_failures"] == 1
    assert summary["n_scored"] == 0
    # and the failure is not silently filed under abstention
    assert summary["n_legitimate_abstentions"] == 0


def test_error_detail_records_the_exception_type_and_message():
    f = frame(["BOOM"])
    model = FakeModel({"BOOM": ValueError("bad tensor shape")})
    ledger = score_rows(model, f)
    example = ledger.summary(1)["examples"]["inference_error"][0]
    assert "ValueError" in example
    assert "bad tensor shape" in example


def test_abstention_is_not_a_failure():
    f = frame(["ABS"])
    model = FakeModel({"ABS": "abstain"})
    ledger = score_rows(model, f)
    summary = ledger.summary(1)
    assert summary["counts"][Outcome.ABSTAINED.value] == 1
    assert summary["n_failures"] == 0


def test_none_score_on_an_available_prediction_is_an_abstention():
    f = frame(["NS"])
    model = FakeModel({"NS": "none_score"})
    ledger = score_rows(model, f)
    assert ledger.counts()[Outcome.ABSTAINED.value] == 1


def test_empty_prediction_list_is_a_contract_violation():
    f = frame(["E"])
    model = FakeModel({"E": "empty"})
    ledger = score_rows(model, f)
    counts = ledger.counts()
    assert counts[Outcome.NO_PREDICTION_RETURNED.value] == 1
    assert ledger.summary(1)["n_failures"] == 1


def test_non_finite_score_is_a_failure():
    f = frame(["N"])
    model = FakeModel({"N": "nan"})
    ledger = score_rows(model, f)
    counts = ledger.counts()
    assert counts[Outcome.NON_FINITE_SCORE.value] == 1
    assert ledger.summary(1)["n_failures"] == 1


def test_unavailable_model_is_recorded_for_every_row():
    class Down(FakeModel):
        def is_available(self):
            return False, "artifact missing"

    f = frame(["CCO", "CCC"])
    ledger = score_rows(Down({}), f)
    counts = ledger.counts()
    assert counts[Outcome.MODEL_UNAVAILABLE.value] == 2
    assert "artifact missing" in ledger.summary(2)["examples"]["model_unavailable"][0]


# ---------------------------------------------------------------------------
# 2. The outcomes partition the attempted rows
# ---------------------------------------------------------------------------


def test_every_row_lands_in_exactly_one_outcome():
    f = frame(["OK", "BOOM", "ABS", "E", "N"])
    model = FakeModel(
        {
            "BOOM": RuntimeError("x"),
            "ABS": "abstain",
            "E": "empty",
            "N": "nan",
        }
    )
    ledger = score_rows(model, f)
    counts = ledger.counts()
    assert sum(counts.values()) == len(f)
    assert len(ledger.rows) == len(f)


def test_counts_cover_all_outcomes_even_at_zero():
    ledger = score_rows(FakeModel({}), frame(["CCO"]))
    counts = ledger.counts()
    assert set(counts) == {o.value for o in Outcome}


def test_coverage_counts_only_scored_rows():
    f = frame(["OK", "OK", "BOOM", "ABS"])
    model = FakeModel({"BOOM": RuntimeError("x"), "ABS": "abstain"})
    summary = score_rows(model, f).summary(len(f))
    assert summary["n_scored"] == 2
    assert summary["coverage"] == 0.5


def test_summary_never_conflates_abstention_with_failure():
    """The two must be separately readable, because they call for different responses:
    an abstention is a documented limitation, a failure is a defect."""
    f = frame(["BOOM", "ABS"])
    model = FakeModel({"BOOM": RuntimeError("x"), "ABS": "abstain"})
    summary = score_rows(model, f).summary(2)
    assert summary["n_failures"] == 1
    assert summary["n_legitimate_abstentions"] == 1
    assert "must not be reported as ordinary missingness" in summary["interpretation"]


# ---------------------------------------------------------------------------
# 3. Score vector alignment
# ---------------------------------------------------------------------------


def test_scores_are_aligned_to_input_positions():
    f = frame(["A", "BOOM", "B"])
    model = FakeModel({"A": 0.1, "B": 0.9, "BOOM": RuntimeError("x")})
    scores = score_rows(model, f).scores(3)
    assert scores[0] == pytest.approx(0.1)
    assert np.isnan(scores[1])
    assert scores[2] == pytest.approx(0.9)


def test_unsupported_targets_are_skipped_without_calling_the_adapter():
    calls = []

    class Counting(FakeModel):
        def predict(self, smiles, target_ids):
            calls.append(smiles)
            return [_Pred(0.5)]

    f = frame(["A", "B"], target="T_NOT_SUPPORTED")
    score_rows(Counting({}), f, supported_targets={"T1"})
    assert calls == []


def test_ledger_records_in_domain_diagnostics():
    class DomainModel(FakeModel):
        def predict(self, smiles, target_ids):
            return [_Pred(0.4, in_domain=False)]

    f = frame(["A"])
    ledger = score_rows(DomainModel({}), f)
    row = ledger.rows[0]
    assert row.outcome is Outcome.SCORED
    assert row.diagnostics["in_domain"] is False

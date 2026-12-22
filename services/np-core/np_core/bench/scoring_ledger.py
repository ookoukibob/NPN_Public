"""Explicit accounting for every row a scoring run could not turn into a prediction.

Why this exists
---------------
The Phase 2 evaluation scored rows with::

    try:
        preds = model.predict(smiles, [target_id])
    except Exception:
        out.append(np.nan)
        continue

Every way a prediction can fail collapsed into one `NaN`, which then became "not scored" and
was reported as a single coverage percentage. That conflates at least six different facts:

* the target has no fitted model (a **coverage** fact, expected and documented);
* the compound is unparseable (an **input** fact, a data-quality problem);
* the model raised (an **execution** fact, a bug);
* the model returned a prediction object with `score=None` (an **abstention**, by design);
* the model returned nothing at all for the requested target (an **adapter contract**
  violation);
* the row was never attempted because an earlier gate removed it.

A run that reports "37 % coverage" without separating these cannot be debugged, and — worse
— a genuine inference error is indistinguishable from a legitimate abstention. This module
makes each outcome a named, counted state.

The rule: **a failed prediction must never quietly become an ordinary missing score.**
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np

__all__ = [
    "Outcome",
    "ScoredRow",
    "ScoringLedger",
    "score_rows",
]


class Outcome(str, Enum):
    """Why a row did or did not receive a score.

    These are mutually exclusive and exhaustive: every attempted row lands in exactly one.
    """

    #: A score was produced.
    SCORED = "scored"
    #: The model has no coverage for this target. Expected, documented, not an error.
    UNSUPPORTED_TARGET = "unsupported_target"
    #: The model returned a prediction object but with `score=None` and `available=False`.
    #: A deliberate abstention, which must be distinguished from a failure.
    ABSTAINED = "abstained"
    #: The compound could not be parsed or standardised.
    INVALID_INPUT = "invalid_input"
    #: The adapter raised while scoring. A defect, counted separately from abstention.
    INFERENCE_ERROR = "inference_error"
    #: The adapter returned no prediction object for a requested target — a contract
    #: violation, not a legitimate absence.
    NO_PREDICTION_RETURNED = "no_prediction_returned"
    #: The model returned a score that is not a finite number.
    NON_FINITE_SCORE = "non_finite_score"
    #: The adapter declined to run at all (`is_available()` false).
    MODEL_UNAVAILABLE = "model_unavailable"


@dataclass
class ScoredRow:
    """One row's scoring attempt."""

    index: int
    outcome: Outcome
    score: float | None = None
    detail: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ScoringLedger:
    """Collects per-row outcomes and reports them as named counts."""

    def __init__(self, model_id: str, model_version: str | None = None) -> None:
        self.model_id = model_id
        self.model_version = model_version
        self.rows: list[ScoredRow] = []
        self._examples: dict[str, list[str]] = {}

    def add(self, row: ScoredRow) -> None:
        self.rows.append(row)
        if row.outcome is not Outcome.SCORED and row.detail:
            bucket = self._examples.setdefault(row.outcome.value, [])
            if len(bucket) < 5:
                bucket.append(row.detail)

    def counts(self) -> dict[str, int]:
        out = {o.value: 0 for o in Outcome}
        for row in self.rows:
            out[row.outcome.value] += 1
        return out

    def scores(self, n_rows: int) -> np.ndarray:
        """Dense score vector aligned to the input frame, NaN where unscored."""
        out = np.full(n_rows, np.nan, dtype=float)
        for row in self.rows:
            if row.outcome is Outcome.SCORED and row.score is not None:
                out[row.index] = row.score
        return out

    def summary(self, n_rows: int) -> dict[str, Any]:
        counts = self.counts()
        scored = counts[Outcome.SCORED.value]
        failures = (
            counts[Outcome.INFERENCE_ERROR.value]
            + counts[Outcome.NO_PREDICTION_RETURNED.value]
            + counts[Outcome.NON_FINITE_SCORE.value]
        )
        abstentions = counts[Outcome.ABSTAINED.value] + counts[Outcome.UNSUPPORTED_TARGET.value]
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "n_rows_attempted": int(n_rows),
            "counts": counts,
            "n_scored": scored,
            "coverage": round(scored / n_rows, 4) if n_rows else 0.0,
            # The distinction the Phase 2 code erased: these are not the same thing and
            # must never be added together into a single "missing" number.
            "n_legitimate_abstentions": abstentions,
            "n_failures": failures,
            "n_invalid_input": counts[Outcome.INVALID_INPUT.value],
            "failure_rate_of_attempted": round(failures / n_rows, 6) if n_rows else 0.0,
            "examples": dict(self._examples),
            "interpretation": (
                "coverage counts only rows that received a score. A row counted under "
                "unsupported_target or abstained is a documented limitation; a row counted "
                "under inference_error, no_prediction_returned or non_finite_score is a "
                "defect and must not be reported as ordinary missingness."
            ),
        }


def score_rows(
    model: Any,
    frame: Any,
    *,
    smiles_column: str = "canonical_smiles",
    target_column: str = "target_id",
    supported_targets: set[str] | None = None,
    model_id: str | None = None,
) -> ScoringLedger:
    """Score every row of `frame`, recording the outcome of each attempt explicitly.

    A `supported_targets` set lets an unsupported target be recognised *before* calling the
    adapter, so it is recorded as the coverage fact it is rather than as whatever exception
    the adapter happens to raise.
    """
    ledger = ScoringLedger(
        model_id=model_id or getattr(getattr(model, "card", None), "model_id", "unknown"),
        model_version=getattr(getattr(model, "card", None), "version", None),
    )

    available, reason = (True, "")
    if hasattr(model, "is_available"):
        available, reason = model.is_available()
    if not available:
        for i in range(len(frame)):
            ledger.add(
                ScoredRow(index=i, outcome=Outcome.MODEL_UNAVAILABLE, detail=reason or "unavailable")
            )
        return ledger

    for i, (_, row) in enumerate(frame.iterrows()):
        smiles = str(row[smiles_column])
        target_id = str(row[target_column])

        if supported_targets is not None and target_id not in supported_targets:
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.UNSUPPORTED_TARGET,
                    detail=f"{target_id}: not in the model's supported target set",
                )
            )
            continue

        try:
            preds = model.predict(smiles, [target_id])
        except Exception as exc:  # noqa: BLE001 — recorded, not swallowed
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.INFERENCE_ERROR,
                    detail=f"{target_id} / {smiles[:40]}: {type(exc).__name__}: {exc}",
                    diagnostics={"traceback": traceback.format_exc(limit=3)},
                )
            )
            continue

        if not preds:
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.NO_PREDICTION_RETURNED,
                    detail=f"{target_id}: adapter returned an empty prediction list",
                )
            )
            continue

        pred = preds[0]
        if not getattr(pred, "available", True):
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.ABSTAINED,
                    detail=f"{target_id}: {getattr(pred, 'notes', None) or 'available=False'}",
                    diagnostics={"domain_detail": dict(getattr(pred, "domain_detail", {}) or {})},
                )
            )
            continue
        if pred.score is None:
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.ABSTAINED,
                    detail=f"{target_id}: score is None (no score exists for this pair)",
                )
            )
            continue

        value = float(pred.score)
        if not np.isfinite(value):
            ledger.add(
                ScoredRow(
                    index=i,
                    outcome=Outcome.NON_FINITE_SCORE,
                    detail=f"{target_id}: score was {pred.score!r}",
                )
            )
            continue

        ledger.add(
            ScoredRow(
                index=i,
                outcome=Outcome.SCORED,
                score=value,
                diagnostics={
                    "in_domain": getattr(pred, "in_domain", None),
                    "domain_detail": dict(getattr(pred, "domain_detail", {}) or {}),
                    "score_kind": getattr(pred, "score_kind", None),
                },
            )
        )
    return ledger

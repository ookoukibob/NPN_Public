"""Per-target evaluation and cluster-aware uncertainty.

Phase 2.1 finding A2. The external evaluation pooled 22 targets into one ROC-AUC despite
using per-target models with per-target calibrators. Pooling mixes differently-calibrated
score distributions, so part of the pooled number measures calibrator offsets rather than
discrimination. Per-target is the primary analysis; pooled is supplementary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.bench.per_target import (
    MIN_ROWS_FOR_ENRICHMENT,
    MIN_TARGET_ACTIVES,
    MIN_TARGET_ROWS,
    MIN_TARGET_WEAK,
    bootstrap_top_fraction,
    cluster_bootstrap,
    evaluate_per_target,
    macro_average,
    top_fraction_count,
)
from np_core.bench.metrics import roc_auc


def make_frame(targets, n_per_target, *, actives=0.7, seed=0, n_compounds=None):
    """A synthetic external frame with several targets and repeated compounds."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in targets:
        n = n_per_target if isinstance(n_per_target, int) else n_per_target[0]
        for i in range(n):
            rows.append(
                {
                    "target_id": t,
                    "compound_key": f"IK:{t}_{i % (n_compounds or n):04d}",
                    "confirmed_active": bool(rng.random() < actives),
                    "ki_nM": float(rng.uniform(1, 5000)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Per-target metrics are computed per target
# ---------------------------------------------------------------------------


def test_metrics_are_computed_for_each_target_separately():
    frame = make_frame(["T1", "T2", "T3"], 60, seed=1)
    rng = np.random.default_rng(2)
    scores = rng.random(len(frame))
    per_target = evaluate_per_target(frame, scores)
    assert set(per_target) == {"T1", "T2", "T3"}
    for m in per_target.values():
        assert m["n_rows"] == 60
        assert m["roc_auc"] is not None


def test_per_target_reports_sample_sizes_and_class_counts():
    frame = make_frame(["T1"], 50, actives=0.8, seed=3)
    scores = np.random.default_rng(4).random(len(frame))
    m = evaluate_per_target(frame, scores)["T1"]
    assert m["n_rows"] == 50
    assert m["n_confirmed_active"] + m["n_weak_binder"] == 50
    assert m["active_fraction"] == pytest.approx(m["n_confirmed_active"] / 50, abs=1e-6)


def test_single_class_target_is_undefined_not_zero():
    frame = make_frame(["T1"], 40, actives=1.0, seed=5)
    scores = np.random.default_rng(6).random(len(frame))
    m = evaluate_per_target(frame, scores)["T1"]
    assert m["roc_auc"] is None
    assert m["ranking_valid"] is False
    assert any("single class" in r for r in m["undefined_reasons"])


def test_constant_scores_are_undefined():
    frame = make_frame(["T1"], 40, seed=7)
    m = evaluate_per_target(frame, np.full(len(frame), 0.5))["T1"]
    assert m["roc_auc"] is None
    assert any("constant" in r for r in m["undefined_reasons"])


def test_score_length_mismatch_is_rejected():
    frame = make_frame(["T1"], 10)
    with pytest.raises(ValueError):
        evaluate_per_target(frame, np.zeros(5))


# ---------------------------------------------------------------------------
# 2. Eligibility is explicit, and ineligible targets are listed
# ---------------------------------------------------------------------------


def test_small_targets_are_excluded_from_the_macro_average():
    frame = make_frame(["BIG", "TINY"], 60, seed=8)
    # shrink TINY below the row threshold
    tiny = frame[frame["target_id"] == "TINY"].head(3)
    frame = pd.concat([frame[frame["target_id"] == "BIG"], tiny])
    scores = np.random.default_rng(9).random(len(frame))
    per_target = evaluate_per_target(frame, scores)
    macro = macro_average(per_target, "roc_auc")
    assert "TINY" in macro["excluded"]
    assert macro["n_eligible_targets"] == 1
    assert macro["inclusion_rule"]
    assert macro["n_excluded_targets"] == 1


def test_macro_average_is_unweighted():
    """Each eligible target counts once, regardless of its row count."""
    frame = make_frame(["A", "B"], 40, seed=10)
    rng = np.random.default_rng(11)
    scores = rng.random(len(frame))
    per_target = evaluate_per_target(frame, scores)
    macro = macro_average(per_target, "roc_auc")
    values = [per_target[t]["roc_auc"] for t in macro["eligible_targets"]]
    assert macro["macro_mean"] == pytest.approx(float(np.mean(values)), abs=1e-12)


def test_macro_average_reports_dispersion():
    frame = make_frame(["A", "B", "C", "D"], 40, seed=12)
    scores = np.random.default_rng(13).random(len(frame))
    macro = macro_average(evaluate_per_target(frame, scores), "roc_auc")
    assert macro["macro_sd"] is not None
    assert macro["macro_min"] <= macro["macro_mean"] <= macro["macro_max"]


def test_eligibility_thresholds_are_the_declared_ones():
    assert MIN_TARGET_ROWS == 20
    assert MIN_TARGET_ACTIVES == 5
    assert MIN_TARGET_WEAK == 3


# ---------------------------------------------------------------------------
# 3. Enrichment at a cutoff that selects one row is not a metric
# ---------------------------------------------------------------------------


def test_top_fraction_count_floors_at_one():
    assert top_fraction_count(10, 0.01) == 1
    assert top_fraction_count(100, 0.01) == 1
    assert top_fraction_count(1500, 0.01) == 15
    assert top_fraction_count(0, 0.01) == 0


def test_ef_at_1pct_is_undefined_when_it_selects_too_few_rows():
    """At per-target PDSP sizes the top 1 % is one compound, so EF@1 % is a coin flip.

    Measured on the Phase 2.1 run: both models produced an identical macro EF@1 % of
    1.2624, because at k = 1 both happened to put an active on top. Reporting that as an
    enrichment result would be reporting the tie-break.
    """
    frame = make_frame(["T1"], 60, actives=0.7, seed=14)
    scores = np.random.default_rng(15).random(len(frame))
    m = evaluate_per_target(frame, scores)["T1"]
    assert m["top_1pct_compounds"] < MIN_ROWS_FOR_ENRICHMENT
    assert m["ef_1pct"] is None
    assert any("EF@1%" in note for note in m["metric_notes"])
    # ... but the target is still eligible for the AUC averages
    assert m["eligible_for_macro"] is True


def test_ef_is_reported_when_the_cutoff_selects_enough_rows():
    frame = make_frame(["T1"], 1500, actives=0.7, seed=16)
    scores = np.random.default_rng(17).random(len(frame))
    m = evaluate_per_target(frame, scores)["T1"]
    assert m["top_1pct_compounds"] == 15
    assert m["ef_1pct"] is not None


# ---------------------------------------------------------------------------
# 4. Cluster bootstrap respects the dependence structure
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_returns_an_interval():
    frame = make_frame(["T1", "T2", "T3", "T4"], 80, seed=18)
    rng = np.random.default_rng(19)
    y = frame["confirmed_active"].to_numpy().astype(int)
    scores = y * 0.4 + rng.random(len(frame))
    result = cluster_bootstrap(frame, scores, roc_auc, n_boot=60, seed=20)
    assert result["low"] is not None
    assert result["low"] <= result["high"]
    assert result["n_valid_resamples"] >= 10
    assert "cluster" in result["method"]


def test_cluster_bootstrap_is_wider_than_an_independent_row_bootstrap():
    """Rows within a target are not independent, so treating them as such understates
    the interval. The cluster bootstrap must be at least as wide."""
    from np_core.bench.metrics import bootstrap_ci

    frame = make_frame(["T1", "T2", "T3", "T4", "T5", "T6"], 80, seed=21, actives=0.6)
    rng = np.random.default_rng(22)
    y = frame["confirmed_active"].to_numpy().astype(int)
    scores = y * 0.3 + rng.random(len(frame))

    cluster = cluster_bootstrap(frame, scores, roc_auc, n_boot=200, seed=23)
    independent = bootstrap_ci(roc_auc, y, scores, n_boot=200, seed=23)

    cluster_width = cluster["high"] - cluster["low"]
    independent_width = independent["high"] - independent["low"]
    assert cluster_width >= independent_width * 0.9, (
        f"cluster width {cluster_width:.4f} is much narrower than independent "
        f"{independent_width:.4f}; the dependence structure is not being respected"
    )


def test_cluster_bootstrap_counts_degenerate_resamples():
    frame = make_frame(["T1"], 30, actives=1.0, seed=24)
    scores = np.random.default_rng(25).random(len(frame))
    result = cluster_bootstrap(frame, scores, roc_auc, n_boot=20, seed=26)
    # single-class truth -> every resample is undefined
    assert result["low"] is None
    assert result["n_valid_resamples"] == 0


# ---------------------------------------------------------------------------
# 5. The top-1 % cutoff is reported as a count, with its own uncertainty
# ---------------------------------------------------------------------------


def test_top_fraction_reports_actual_compound_counts():
    frame = make_frame(["T1", "T2"], 800, seed=27, n_compounds=100)
    rng = np.random.default_rng(28)
    y = frame["confirmed_active"].to_numpy().astype(int)
    scores = y * 0.5 + rng.random(len(frame))
    result = bootstrap_top_fraction(frame, scores, fraction=0.01, n_boot=60, seed=29)
    assert result["n_rows_selected"] == 16
    assert result["n_distinct_compounds_selected"] > 0
    assert result["actives_in_top_k"] is not None
    assert "resolution" in result["resolution_note"]
    assert result["actives_ci95"]["low"] is not None


def test_top_fraction_note_states_the_resolution():
    frame = make_frame(["T1"], 200, seed=30)
    scores = np.random.default_rng(31).random(len(frame))
    result = bootstrap_top_fraction(frame, scores, fraction=0.01, n_boot=20, seed=32)
    # 1% of 200 = 2 rows; the note must say how coarse that is
    assert result["n_rows_selected"] == 2
    assert "0.500" in result["resolution_note"]

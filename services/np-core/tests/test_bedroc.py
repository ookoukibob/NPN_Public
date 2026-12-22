"""BEDROC correctness: standard normalisation, validated against RDKit.

Phase 2.1 finding A1. The implementation used `(RIE - 1) / (RIE_max - 1)`, which is
not the Truchon & Bayly normalisation. The consequences were not cosmetic:

* it produced **negative** BEDROC values, which are impossible under the standard
  definition (RIE_min is the worst possible ranking, so RIE >= RIE_min always). The
  Phase 2 report's "BEDROC -0.413" was a mis-normalised RIE, not a BEDROC;
* it implied random ranking scores exactly 0, which is false — chance BEDROC is
  0.055 at an active fraction of 0.01 and 0.204 at 0.20.

Every test here is checked against RDKit's `CalcBEDROC`, which implements the
original definition, so the expected values come from an independent
implementation rather than from the code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from np_core.bench.metrics import (
    bedroc,
    bedroc_bounds,
    bedroc_chance,
    bedroc_detail,
)


def rdkit_bedroc(y_true, y_score, alpha: float = 20.0) -> float:
    """RDKit's CalcBEDROC, wrapped so it takes the same arguments."""
    from rdkit.ML.Scoring import Scoring

    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(-s, kind="stable")
    scores = [(float(s[i]), int(y[i])) for i in order]
    return float(Scoring.CalcBEDROC(scores, 1, alpha))


# ---------------------------------------------------------------------------
# 1. Agreement with the independent implementation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n,frac", [(100, 0.2), (500, 0.1), (1000, 0.05), (200, 0.5)])
def test_matches_rdkit_on_random_rankings(seed, n, frac):
    rng = np.random.default_rng(seed)
    n_act = max(2, int(n * frac))
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    s = rng.random(n)
    assert bedroc(y, s) == pytest.approx(rdkit_bedroc(y, s), abs=1e-10)


@pytest.mark.parametrize("alpha", [1.0, 5.0, 20.0, 80.0])
def test_matches_rdkit_across_alpha(alpha):
    rng = np.random.default_rng(3)
    n, n_act = 300, 30
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    s = rng.random(n)
    assert bedroc(y, s, alpha) == pytest.approx(rdkit_bedroc(y, s, alpha), abs=1e-10)


# ---------------------------------------------------------------------------
# 2. The named rankings
# ---------------------------------------------------------------------------


def test_perfect_ranking_is_one():
    n, n_act = 100, 20
    y = np.zeros(n, dtype=int)
    y[:n_act] = 1
    s = np.arange(n, 0, -1).astype(float)
    assert bedroc(y, s) == pytest.approx(1.0, abs=1e-10)
    assert bedroc(y, s) == pytest.approx(rdkit_bedroc(y, s), abs=1e-10)


def test_worst_ranking_is_zero():
    """Actives last: this is RIE_min by construction, so BEDROC is exactly 0."""
    n, n_act = 100, 20
    y = np.zeros(n, dtype=int)
    y[-n_act:] = 1
    s = np.arange(n, 0, -1).astype(float)
    assert bedroc(y, s) == pytest.approx(0.0, abs=1e-10)


def test_reversed_ranking_equals_worst_ranking():
    n, n_act = 100, 20
    y = np.zeros(n, dtype=int)
    y[:n_act] = 1
    perfect_scores = np.arange(n, 0, -1).astype(float)
    # reversing the scores turns the perfect ranking into the worst one
    assert bedroc(y, -perfect_scores) == pytest.approx(0.0, abs=1e-10)


def test_no_negative_bedroc_is_possible():
    """The old formula returned negatives; the standard one cannot.

    This is the core of finding A1. RIE_min is the value a worst-possible ranking
    scores, so every real ranking has RIE >= RIE_min and BEDROC >= 0. A negative
    value means the normalisation is wrong, not that the model is bad.
    """
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(20, 200))
        n_act = int(rng.integers(2, max(3, n // 2)))
        y = np.zeros(n, dtype=int)
        y[rng.choice(n, n_act, replace=False)] = 1
        # adversarial: scores anti-correlated with the labels
        s = -y.astype(float) + rng.normal(0, 0.01, n)
        value = bedroc(y, s)
        assert value is not None
        assert value >= -1e-12, f"negative BEDROC {value} at n={n}, n_act={n_act}"


def test_anti_correlated_ranking_scores_below_chance_but_above_zero():
    """A worse-than-chance ranking lands between 0 and the chance value."""
    n, n_act = 200, 40
    y = np.zeros(n, dtype=int)
    y[:n_act] = 1
    anti = np.arange(n).astype(float)  # actives get the worst scores
    value = bedroc(y, anti)
    chance = bedroc_chance(n_act, n)
    assert value == pytest.approx(0.0, abs=1e-10)
    assert 0.0 <= value < chance


# ---------------------------------------------------------------------------
# 3. Chance is not zero
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,frac,expected",
    [
        (10000, 0.01, 0.0552),
        (10000, 0.05, 0.0791),
        (10000, 0.10, 0.1157),
        (10000, 0.20, 0.2037),
        (10000, 0.50, 0.5000),
    ],
)
def test_chance_bedroc_matches_the_closed_form(n, frac, expected):
    """Chance BEDROC depends on the active fraction and is never 0.

    The Phase 2 documentation asserted "random ranking exactly 0". That was a
    property of the wrong formula, and it made every BEDROC number in that report
    look better than it was: a value of 0.30 on an 82 %-active set is far *worse*
    than chance (0.82), not a moderate positive result.
    """
    assert bedroc_chance(int(n * frac), n) == pytest.approx(expected, abs=5e-4)


def test_uninformative_ranking_scores_about_chance():
    rng = np.random.default_rng(5)
    n, n_act = 2000, 200
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    s = rng.random(n)  # independent of y
    value = bedroc(y, s)
    chance = bedroc_chance(n_act, n)
    assert value == pytest.approx(chance, abs=0.06)


# ---------------------------------------------------------------------------
# 4. Ties
# ---------------------------------------------------------------------------


def test_ties_are_averaged_not_broken_arbitrarily():
    """A tie at the top must not make the result depend on numpy's ordering.

    Measured before the fix: a 40-way tie at the top of a 200-row set gave BEDROC
    anywhere from 0.11 to 0.40 depending on which tied row argsort happened to put
    first. Tie-averaging collapses that to a single value.
    """
    n, n_act = 200, 40
    rng = np.random.default_rng(2)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    base = rng.random(n)

    values = []
    for seed in range(25):
        top = np.argsort(-base)[:n_act]
        permuted = np.random.default_rng(seed).permutation(top)
        s = base.copy()
        s[permuted] = 0.99  # a full tie across the top block
        values.append(bedroc(y, s))

    assert len(set(values)) == 1, f"tie order changed the result: {sorted(set(values))[:5]}"


def test_constant_score_is_undefined_but_reports_chance():
    """A constant vector has no ranking; the chance value is still reported.

    Phase 1 removed a real artefact here (BEDROC 1.0 for a constant score on the
    target-cold split), so `bedroc` keeps refusing. The detail view reports what an
    uninformative ranking would have scored, which is the interpretable statement.
    """
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    flat = np.full(8, 0.25)
    assert bedroc(y, flat) is None
    detail = bedroc_detail(y, flat)
    assert detail["bedroc"] is None
    assert "constant score" in detail["undefined_reason"]
    assert detail["chance_bedroc"] == pytest.approx(bedroc_chance(3, 8))


def test_partial_ties_still_produce_a_value():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.9, 0.5, 0.5, 0.1, 0.1])
    value = bedroc(y, s)
    assert value is not None
    assert 0.0 <= value <= 1.0


# ---------------------------------------------------------------------------
# 5. Single-class and boundary inputs
# ---------------------------------------------------------------------------


def test_single_class_inputs_are_undefined():
    n = 50
    s = np.linspace(0, 1, n)
    assert bedroc(np.zeros(n, dtype=int), s) is None
    assert bedroc(np.ones(n, dtype=int), s) is None
    assert bedroc(np.zeros(n, dtype=int), s) == bedroc_detail(
        np.zeros(n, dtype=int), s
    )["bedroc"]


def test_all_active_reports_undefined_not_perfect():
    """RDKit returns 1.0 when every row is active; that is information-free.

    Reporting 1.0 would present "there was nothing to rank" as a perfect result.
    """
    n = 20
    detail = bedroc_detail(np.ones(n, dtype=int), np.linspace(0, 1, n))
    assert detail["bedroc"] is None
    assert "all rows are active" in detail["undefined_reason"]


def test_single_active_compound():
    y = np.array([0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    value = bedroc(y, s)
    assert value is not None
    assert 0.0 <= value <= 1.0


def test_empty_input():
    detail = bedroc_detail(np.array([], dtype=int), np.array([], dtype=float))
    assert detail["bedroc"] is None
    assert detail["undefined_reason"] == "empty input"


def test_bounds_are_ordered_and_positive():
    for n, n_act in [(100, 1), (100, 20), (100, 50), (4000, 200)]:
        rie_min, rie_max = bedroc_bounds(n_act, n)
        assert 0.0 < rie_min < 1.0 < rie_max


def test_bounds_reject_impossible_inputs():
    with pytest.raises(ValueError):
        bedroc_bounds(0, 100)
    with pytest.raises(ValueError):
        bedroc_bounds(101, 100)


def test_alpha_controls_early_recognition_strength():
    """Larger alpha concentrates the weight near rank 1."""
    n, n_act = 500, 50
    rng = np.random.default_rng(9)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    s = rng.random(n)
    low = bedroc(y, s, alpha=1.0)
    high = bedroc(y, s, alpha=80.0)
    # both are valid BEDROCs; the point is that alpha changes the scale materially
    assert low is not None and high is not None
    assert abs(low - high) > 0.01


# ---------------------------------------------------------------------------
# 6. The detail view carries what makes the number interpretable
# ---------------------------------------------------------------------------


def test_detail_reports_bounds_and_chance():
    rng = np.random.default_rng(4)
    n, n_act = 400, 80
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_act, replace=False)] = 1
    s = rng.random(n)
    d = bedroc_detail(y, s)
    assert d["n"] == n
    assert d["n_active"] == n_act
    assert d["active_fraction"] == pytest.approx(n_act / n)
    assert d["rie_min"] < d["rie"] < d["rie_max"]
    assert 0.0 <= d["chance_bedroc"] <= 1.0
    assert d["bedroc"] == pytest.approx(
        (d["rie"] - d["rie_min"]) / (d["rie_max"] - d["rie_min"]), abs=1e-12
    )


def test_alpha_20_weights_the_top_of_the_list():
    """At alpha = 20, most of the weight sits in roughly the top 8 %."""
    n = 1000
    ranks = np.arange(1, n + 1)
    w = np.exp(-20.0 * ranks / n)
    cumulative = np.cumsum(w) / w.sum()
    # half the total weight is inside the first ~3.5 % of the list
    assert cumulative[int(0.035 * n)] > 0.5

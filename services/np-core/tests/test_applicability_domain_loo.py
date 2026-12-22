"""Small-reference LOO boundary tests with hand-checkable numbers.

The defect: `loo_scores` set the diagonal to -1 then called `topk_scores(sim, k)` which selected
min(k, N) columns — counting the -1 placeholder as a usable neighbour. At N=2 with k=5 that produced
(s - 1)/2, and at N=1 it returned -1 as a similarity.

These tests use constructed fingerprints whose Tanimoto values are known exactly, so the assertions are on
real numbers rather than "less than 1".
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
sys.path.insert(0, str(ROOT / "scripts"))


def _load_v2():
    import importlib.util as ilu

    spec = ilu.spec_from_file_location("_ad_v2b", ROOT / "scripts"
                                       / "evaluate_drd2_applicability_domain_v2.py")
    mod = ilu.module_from_spec(spec)
    sys.modules["_ad_v2b"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def v2():
    return _load_v2()


def _bitset(*on: int, n: int = 16) -> np.ndarray:
    """A one-row fingerprint with the given bits set, so Tanimoto is exactly computable."""
    row = np.zeros(n, dtype=np.uint8)
    for i in on:
        row[i] = 1
    return row.reshape(1, -1)


class TestHandComputedSimilarity:
    """Establish the arithmetic first; the LOO assertions depend on it."""

    def test_overlap_one_of_three_gives_one_third(self, v2):
        a = _bitset(0, 1, 2)
        b = _bitset(0, 3, 4)
        sim = v2.tanimoto_block(a, b)
        assert sim[0, 0] == pytest.approx(1 / 5)   # intersection 1, union 5

    def test_identical_sets_give_one(self, v2):
        a = _bitset(0, 1, 2)
        assert v2.tanimoto_block(a, a)[0, 0] == pytest.approx(1.0)


class TestLooSmallReference:

    def test_n_zero_is_handled_without_nan_arithmetic(self, v2):
        """No reference structures: no LOO score exists, and none is fabricated."""
        empty = np.zeros((0, 16), dtype=np.uint8)
        out = v2.loo_scores(empty, 1)
        assert out.shape == (0,)

    def test_n_one_returns_nan_not_a_similarity(self, v2):
        """A single structure has no 'other' molecule; -1 must never be reported as a score."""
        one = _bitset(0, 1, 2)
        for k in (1, 3, 5):
            out = v2.loo_scores(one, k)
            assert out.shape == (1,)
            assert np.isnan(out[0]), (
                f"k={k}: a lone reference produced {out[0]!r}; with no neighbour the value must be NaN, "
                f"not the -1 placeholder and not a fabricated similarity")

    def test_n_two_with_k_five_uses_exactly_one_neighbour(self, v2):
        """N=2 means one usable neighbour regardless of k, and the -1 must not be averaged in.

        Bits chosen so Tanimoto(a,b) = 1/5 exactly: intersection 1, union 5.
        """
        a = _bitset(0, 1, 2)
        b = _bitset(0, 3, 4)
        ref = np.vstack([a, b])
        expected = 1 / 5
        for k in (1, 3, 5):
            out = v2.loo_scores(ref, k)
            assert out[0] == pytest.approx(expected), (
                f"k={k}: LOO over 2 structures gave {out[0]}, expected {expected}. Averaging the -1 "
                f"placeholder would give {(expected - 1) / 2:.4f}")
            assert out[1] == pytest.approx(expected)

    def test_n_three_with_k_five_uses_two_neighbours(self, v2):
        """N=3 -> k_eff = min(5, 2) = 2, so the mean is over the two real neighbours."""
        # c shares 0 bits with a and b, so sim(a,c)=sim(b,c)=0.
        a = _bitset(0, 1)
        b = _bitset(0, 2)      # sim(a,b) = 1/3
        c = _bitset(6, 7)      # disjoint from a and b
        ref = np.vstack([a, b, c])

        out = v2.loo_scores(ref, 5)
        # For a: neighbours are b (1/3) and c (0) -> mean 1/6
        assert out[0] == pytest.approx((1 / 3 + 0.0) / 2), f"got {out[0]}"
        # For c: neighbours a and b, both 0 -> 0
        assert out[2] == pytest.approx(0.0)

    def test_normal_reference_set_uses_k_real_neighbours(self, v2):
        """With N >> k, k_eff == k and the mean is over the k largest genuine values."""
        bits = [
            (0, 1, 2, 3),
            (0, 1, 2, 4),
            (0, 1, 5, 6),
            (0, 7, 8, 9),
            (10, 11, 12, 13),
        ]
        ref = np.vstack([_bitset(*b) for b in bits])

        for k in (1, 3, 5):
            out = v2.loo_scores(ref, k)
            # Recompute by hand for row 0, ignoring itself.
            sim_row0 = v2.tanimoto_block(ref[:1], ref)[0]
            others = np.delete(sim_row0, 0)
            expected = np.sort(others)[-min(k, len(others)):].mean()
            assert out[0] == pytest.approx(expected), (
                f"k={k}: got {out[0]}, hand-computed {expected}")

    def test_self_match_never_enters_any_mean(self, v2):
        """The -1 placeholder is a sentinel, never a value: every score must be >= the smallest real one."""
        ref = np.vstack([_bitset(0, 1), _bitset(0, 2), _bitset(3, 4), _bitset(0, 1)])
        for k in (1, 2, 3, 5):
            out = v2.loo_scores(ref, k)
            assert np.all(out >= 0.0), (
                f"k={k}: a negative score appeared, so the -1 placeholder entered the mean: {out}")

    def test_k_larger_than_available_does_not_raise(self, v2):
        ref = np.vstack([_bitset(0, 1), _bitset(0, 2), _bitset(3, 4)])
        out = v2.loo_scores(ref, 50)
        assert out.shape == (3,)
        assert np.all(np.isfinite(out))


class TestQueryTopKUnaffected:
    """Query-to-reference selection keeps min(k, N): every column is a real reference."""

    def test_query_k_uses_all_columns_up_to_k(self, v2):
        q = _bitset(0, 1)
        ref = np.vstack([_bitset(0, 1), _bitset(0, 2), _bitset(0, 3)])
        sim = v2.tanimoto_block(q, ref)
        top2 = v2.topk_scores(sim, 2)[0]
        hand = np.sort(sim[0])[-2:].mean()
        assert top2 == pytest.approx(hand)

    def test_query_with_single_reference_works(self, v2):
        q = _bitset(0, 1)
        ref = _bitset(0, 1)
        sim = v2.tanimoto_block(q, ref)
        assert v2.topk_scores(sim, 5)[0] == pytest.approx(1.0), (
            "a query against one reference must use that reference, not treat it as a self placeholder")

    def test_exclude_self_rejects_an_uncleared_diagonal(self, v2):
        """Asking for leave-one-out without clearing the diagonal must fail loudly.

        A molecule is 1.0 similar to itself. If the caller forgets to clear it, the self entry could be
        selected as the top neighbour and the score inflated. An earlier guard tested for a negative
        placeholder and could never fire, because the placeholder is the smallest value and min(k, N-1)
        excludes it by construction.
        """
        sim = np.array([[1.0, 0.4, 0.2]])
        with pytest.raises(ValueError, match="self-similarity"):
            v2.topk_scores(sim, 2, exclude_self=True)

    def test_exclude_self_accepts_a_cleared_diagonal(self, v2):
        """The cleared case must pass and average only the real neighbours."""
        sim = np.array([[-1.0, 0.4, 0.2]])
        out = v2.topk_scores(sim, 2, exclude_self=True)
        assert out[0] == pytest.approx((0.4 + 0.2) / 2)

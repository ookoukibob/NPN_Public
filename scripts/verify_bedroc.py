"""Independent cross-check of the BEDROC implementation against RDKit.

**Why this file exists in its current form.** The previous version brute-forced
"the Truchon & Bayly definition" by transcribing it from the shipped implementation's
own docstring — including the wrong normalisation, `(RIE - 1) / (RIE_max - 1)`. It
therefore agreed with the bug and reported `abs difference: 0.000e+00`, which was read
as confirmation. A cross-check that re-derives the same formula is not a cross-check;
it is a second copy of the mistake.

This version compares against **RDKit's `CalcBEDROC`**, an independently maintained
implementation of the original definition, and prints the quantity that makes the
difference visible: the chance baseline, which the wrong formula placed at 0.

    python scripts/verify_bedroc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import (  # noqa: E402
    bedroc,
    bedroc_bounds,
    bedroc_chance,
    bedroc_detail,
)


def rdkit_bedroc(y: np.ndarray, s: np.ndarray, alpha: float = 20.0) -> float:
    """RDKit's CalcBEDROC — the independent reference."""
    from rdkit.ML.Scoring import Scoring

    order = np.argsort(-np.asarray(s, dtype=float), kind="stable")
    scores = [(float(s[i]), int(y[i])) for i in order]
    return float(Scoring.CalcBEDROC(scores, 1, alpha))


def legacy_bedroc(y: np.ndarray, s: np.ndarray, alpha: float = 20.0) -> float:
    """The withdrawn formula, kept only to show what it did wrong."""
    n = len(y)
    na = int(y.sum())
    order = np.argsort(-s, kind="stable")
    rank = np.empty(n)
    rank[order] = np.arange(1, n + 1)
    w = np.exp(-alpha * rank / n)
    baseline = na * w.sum() / n
    rie = w[y == 1].sum() / baseline
    rie_max = np.sort(w)[-na:].sum() / baseline
    return float((rie - 1.0) / (rie_max - 1.0))


def main() -> int:
    rng = np.random.default_rng(0)
    n, n_act, alpha = 2000, 200, 20.0

    y = np.zeros(n, dtype=int)
    y[:n_act] = 1
    rng.shuffle(y)
    s = np.where(y == 1, rng.normal(2, 1, n), rng.normal(0, 1, n))

    impl = bedroc(y, s, alpha)
    ref = rdkit_bedroc(y, s, alpha)
    old = legacy_bedroc(y, s, alpha)
    print(f"n={n}  n_active={n_act}  active_fraction={n_act / n:.3f}  alpha={alpha}")
    print(f"  standard (this implementation) : {impl!r}")
    print(f"  RDKit CalcBEDROC (reference)   : {ref!r}")
    print(f"  abs difference                 : {abs(impl - ref):.3e}")
    print(f"  withdrawn formula (for contrast): {old!r}")
    print()

    rie_min, rie_max = bedroc_bounds(n_act, n, alpha)
    chance = bedroc_chance(n_act, n, alpha)
    print(f"  RIE bounds: min={rie_min:.3e}  max={rie_max:.4f}")
    print(f"  chance BEDROC (E[RIE]=1): {chance:.4f}   <- the withdrawn formula put this at 0")
    print()

    print("named rankings:")
    perfect = y.astype(float) * 10.0 + np.arange(n) * 1e-9
    worst = -y.astype(float) * 10.0 + np.arange(n) * 1e-9
    print(f"  perfect  : {bedroc(y, perfect, alpha)!r}")
    print(f"  worst    : {bedroc(y, worst, alpha)!r}")
    print(f"  random   : {bedroc(y, rng.uniform(0, 1, n), alpha)!r}  (chance = {chance:.4f})")
    print(f"  constant : {bedroc(y, np.full(n, 0.5), alpha)!r}  (no ranking exists)")

    detail = bedroc_detail(y, np.full(n, 0.5), alpha)
    print(f"            reason: {detail['undefined_reason']}")
    print()

    # The property the withdrawn formula violated.
    anti = np.where(y == 1, -1.0, 1.0) + rng.normal(0, 0.01, n)
    anti_value = bedroc(y, anti, alpha)
    print(f"anti-correlated ranking: {anti_value!r}")
    print(f"  withdrawn formula on the same ranking: {legacy_bedroc(y, anti, alpha)!r}")
    print("  a negative BEDROC is impossible under the standard definition, because")
    print("  RIE_min is by construction the worst possible ranking.")

    ok = abs(impl - ref) < 1e-9
    print(f"\nAGREES WITH RDKIT: {ok}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
